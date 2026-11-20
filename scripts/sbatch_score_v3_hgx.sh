#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Stage 3: Post-run completeness audit + full rolling analysis cache scoring
# for one Hauksson pre-Ridgecrest v3 horizon on HGX.
#
#   sbatch --job-name=hv3_score_300d --dependency=afterok:${ARRAY_ID} \
#     scripts/sbatch_score_v3_hgx.sh \
#     config/rolling_continuation_hauksson_pre_ridgecrest_v3.json \
#     300 \
#     outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h300d

set -euo pipefail

CONFIG=$1
HORIZON=$2
OUTROOT=${3:-outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h${HORIZON}d}
DH=${4:-0.1}
NUM_SIMS=${5:-200}

case "$HORIZON" in
  300|60|7|4|1|0.5) ;;
  *)
    echo "ERROR: Unsupported v3 horizon '$HORIZON' (expected one of: 300, 60, 7, 4, 1, 0.5)." >&2
    exit 2
    ;;
esac

HORIZON_DIR="${OUTROOT%/}/horizon_${HORIZON}d"

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs

# Slurm allocates the GPU via --gres=gpu:1; never hardcode CUDA_VISIBLE_DEVICES.
GPU_ID="${CUDA_VISIBLE_DEVICES:-}"
if [ -z "$GPU_ID" ]; then
  echo "ERROR: CUDA_VISIBLE_DEVICES was not set by Slurm (--gres=gpu:1 required)." >&2
  exit 1
fi

# Share the v3 per-GPU flock with rolling forecast jobs to prevent VRAM collisions.
LOCK_DIR="/data/neriberman/etas/outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_gpu_locks"
mkdir -p "$LOCK_DIR"
GPU_LOCK_KEY="${GPU_ID//[^A-Za-z0-9_-]/_}"
exec 9>"$LOCK_DIR/gpu_${GPU_LOCK_KEY}.lock"
echo "Acquiring flock on $LOCK_DIR/gpu_${GPU_LOCK_KEY}.lock (Slurm GPU=$GPU_ID)..."
flock 9

# Ensure >=4 GiB free VRAM on the Slurm-assigned GPU for MAGNET scoring.
if [[ "$GPU_ID" =~ ^([0-9]+|GPU-[A-Fa-f0-9-]+)$ ]]; then
  while true; do
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')
    if [ "${free_mib:-0}" -ge 4000 ]; then
      echo "GPU $GPU_ID ready (${free_mib} MiB free)."
      break
    fi
    echo "Waiting for >=4000 MiB free on GPU $GPU_ID (currently ${free_mib:-0} MiB)..." >&2
    sleep 30
  done
fi

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote

# Match launch_rolling_seed_pool.py library search path for pyproj + TF pip CUDA libs.
LD_PARTS="$CONDA_PREFIX/lib"
for nlib in "$CONDA_PREFIX"/lib/python*/site-packages/nvidia/*/lib; do
  if [ -d "$nlib" ]; then
    LD_PARTS="${LD_PARTS}:${nlib}"
  fi
done
export LD_LIBRARY_PATH="${LD_PARTS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

WORKERS="${SLURM_CPUS_PER_TASK:-8}"
export PROJ_DATA="$CONDA_PREFIX/share/proj"
export PROJ_LIB="$PROJ_DATA"
export PYTHONPATH="/data/neriberman/etas:/data/neriberman/eq_mag_prediction/eq_mag_prediction_clean-ifs${PYTHONPATH:+:$PYTHONPATH}"
export ETAS_FINE_AH_GPU=1
export TF_FORCE_GPU_ALLOW_GROWTH=true
export MAGNET_INCREMENTAL_ENCODERS=1
export MAGNET_INCREMENTAL_FEATURE_STATE=1
export MAGNET_INCREMENTAL_SLIDING=1

echo "job_id=${SLURM_JOB_ID:-none} gpu=$GPU_ID workers=$WORKERS horizon=$HORIZON horizon_dir=$HORIZON_DIR config=$CONFIG dh=$DH num_simulations=$NUM_SIMS"
echo "branch=$(git -C /data/neriberman/etas branch --show-current) head=$(git -C /data/neriberman/etas rev-parse --short HEAD)"

export OMP_NUM_THREADS=$WORKERS
export OPENBLAS_NUM_THREADS=$WORKERS
export MKL_NUM_THREADS=$WORKERS
export VECLIB_MAXIMUM_THREADS=$WORKERS
export NUMEXPR_NUM_THREADS=$WORKERS
export TF_NUM_INTRAOP_THREADS=$WORKERS
export TF_NUM_INTEROP_THREADS=$WORKERS

# ----------------------------------------------------------------------
# Step 1: Completeness & RNG-seed uniqueness audit BEFORE scoring
# ----------------------------------------------------------------------
echo "=== [1/3] Completeness & per-step rng_seed audit for ${HORIZON_DIR} ==="
/data/neriberman/envs/etas_remote/bin/python - "$HORIZON" "$HORIZON_DIR" <<'PY'
import json
import sys
from pathlib import Path

import etas.rolling_analysis as ra

horizon_str = sys.argv[1]
horizon_dir = Path(sys.argv[2]).resolve()

EXPECTED_STEPS = {
    "300": 4,
    "60": 19,
    "7": 162,
    "4": 284,
    "1": 1134,
    "0.5": 2267,
}
EXPECTED_SEEDS = list(range(30))
EXPECTED_METHODS = ("etas", "FINE")

expected_n = EXPECTED_STEPS[horizon_str]
if not horizon_dir.is_dir():
    raise SystemExit(f"AUDIT FAILED: horizon_dir does not exist: {horizon_dir}")

steps = ra._discover_steps(horizon_dir)
step_indices = [idx for idx, _ in steps]
if len(steps) != expected_n or step_indices != list(range(expected_n)):
    raise SystemExit(
        f"AUDIT FAILED: expected {expected_n} contiguous steps 0..{expected_n - 1} "
        f"under {horizon_dir}, found {len(steps)} steps "
        f"(first={step_indices[:3]}, last={step_indices[-3:]})"
    )

errors: list[str] = []
rng_seeds: dict[tuple[str, int], set[int]] = {
    (m, s): set() for m in EXPECTED_METHODS for s in EXPECTED_SEEDS
}

for step_idx, step_dir in steps:
    active_id = ra._active_inversion_id(step_dir)
    if not active_id:
        errors.append(f"{step_dir.name}: missing active_inversion.json / inv_id")
        continue
    if ra._active_parameters_file(step_dir) is None:
        errors.append(f"{step_dir.name}: active parameters json missing (inv_id={active_id})")
        continue
    for method in EXPECTED_METHODS:
        inv_dir = step_dir / method / f"inv_{active_id}"
        for seed in EXPECTED_SEEDS:
            seed_dir = inv_dir / f"seed_{seed}"
            cat_path = seed_dir / "forecast_catalog.csv"
            meta_path = seed_dir / "realization_meta.json"
            if not cat_path.is_file():
                errors.append(f"{step_dir.name}/{method}/seed_{seed}: missing forecast_catalog.csv")
                continue
            if not meta_path.is_file():
                errors.append(f"{step_dir.name}/{method}/seed_{seed}: missing realization_meta.json")
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"{step_dir.name}/{method}/seed_{seed}: invalid JSON ({exc})")
                continue
            rng_val = meta.get("rng_seed")
            step_val = meta.get("step_index")
            if rng_val is None or isinstance(rng_val, bool) or not isinstance(rng_val, int):
                errors.append(f"{step_dir.name}/{method}/seed_{seed}: missing/invalid rng_seed={rng_val!r}")
                continue
            if step_val is None or int(step_val) != step_idx:
                errors.append(
                    f"{step_dir.name}/{method}/seed_{seed}: step_index mismatch ({step_val!r} != {step_idx})"
                )
                continue
            if int(meta.get("seed", -1)) != seed:
                errors.append(
                    f"{step_dir.name}/{method}/seed_{seed}: seed mismatch ({meta.get('seed')!r} != {seed})"
                )
                continue
            rng_seeds[(method, seed)].add(int(rng_val))

for method in EXPECTED_METHODS:
    for seed in EXPECTED_SEEDS:
        n_unique = len(rng_seeds[(method, seed)])
        if n_unique != expected_n:
            errors.append(
                f"{method}/seed_{seed}: expected {expected_n} unique rng_seeds across steps, got {n_unique}"
            )

if errors:
    print(f"AUDIT FAILED ({len(errors)} issues; showing up to 25):", file=sys.stderr)
    for msg in errors[:25]:
        print(f"  - {msg}", file=sys.stderr)
    raise SystemExit(1)

sample_seeds = [0, 4, 8, 16, 20, 24, 29]
print(
    f"AUDIT PASSED: {horizon_dir.name} has {expected_n}/{expected_n} steps, "
    f"30/30 seeds x 2 methods (forecast_catalog.csv + realization_meta.json), "
    f"non-null rng_seed & step_index on all {expected_n * 30 * 2} realizations.",
    flush=True,
)
for method in EXPECTED_METHODS:
    sample_summary = ", ".join(
        f"s{s}:{len(rng_seeds[(method, s)])}/{expected_n}" for s in sample_seeds
    )
    print(f"  unique rng_seed check ({method}, incl. seed=16): {sample_summary}", flush=True)

try:
    import numba  # noqa: F401
except ModuleNotFoundError as exc:
    raise SystemExit(
        "ERROR: numba is not installed in /data/neriberman/envs/etas_remote "
        "(required by etas/catalog_loglikelihood.py). Install with:\n"
        '  /data/neriberman/envs/etas_remote/bin/python -m pip install "numba<0.62" "numpy==1.26.4"'
    ) from exc
PY

# ----------------------------------------------------------------------
# Step 2: Run cache_rolling_analysis.py + window_realization_counts
# ----------------------------------------------------------------------
echo "=== [2/3] Running cache_rolling_analysis.py for ${HORIZON_DIR} ==="
/data/neriberman/envs/etas_remote/bin/python runnable_code/cache_rolling_analysis.py \
  --horizon-dir "$HORIZON_DIR" \
  --config "$CONFIG" \
  --dh "$DH" \
  --num-simulations "$NUM_SIMS" \
  --methods etas FINE \
  --ll-threads "$WORKERS"

echo "=== [2b/3] Populating analysis_cache/window_realization_counts.csv ==="
/data/neriberman/envs/etas_remote/bin/python - "$HORIZON_DIR" <<'PY'
import sys
from pathlib import Path
import etas.rolling_analysis as ra

horizon_dir = Path(sys.argv[1]).resolve()
store = ra.load_analysis(horizon_dir)
frame = ra.window_realization_counts(store, force=True, progress=lambda m: print(m, flush=True))
print(f"window_realization_counts.csv ready: {len(frame)} rows", flush=True)
PY

# ----------------------------------------------------------------------
# Step 3: Compact per-horizon summary & cache artifact verification
# ----------------------------------------------------------------------
echo "=== [3/3] Per-horizon scoring summary & cache artifact verification ==="
/data/neriberman/envs/etas_remote/bin/python - "$HORIZON" "$HORIZON_DIR" <<'PY'
import sys
from pathlib import Path

import numpy as np
import pandas as pd

horizon_str = sys.argv[1]
horizon_dir = Path(sys.argv[2]).resolve()
cache_dir = horizon_dir / "analysis_cache"
EPS = 1e-300

# Verify all required analysis cache CSVs exist and are non-empty.
# Note: etas/rolling_analysis.py writes singular `background_probability.csv`.
required_csvs = [
    "magnitude_likelihoods.csv",
    "spacetime_loglikelihood.csv",
    "window_tests.csv",
    "background_probability.csv",
    "window_realization_counts.csv",
]
missing_or_empty: list[str] = []
print(f"Cache files under {cache_dir}:")
for name in required_csvs:
    path = cache_dir / name
    if not path.is_file() or path.stat().st_size == 0:
        missing_or_empty.append(f"{name}: missing or 0 bytes")
        continue
    df_chk = pd.read_csv(path)
    if len(df_chk) == 0:
        missing_or_empty.append(f"{name}: 0 data rows")
        continue
    print(f"  OK  {name:<32s} rows={len(df_chk):>9d}  bytes={path.stat().st_size:>12d}")

if missing_or_empty:
    print("ERROR: Required analysis_cache CSV(s) missing or empty:", file=sys.stderr)
    for item in missing_or_empty:
        print(f"  - {item}", file=sys.stderr)
    raise SystemExit(1)

mag = pd.read_csv(cache_dir / "magnitude_likelihoods.csv")

def nll_arr(series: pd.Series) -> np.ndarray:
    vals = -np.log(np.maximum(np.asarray(series, dtype=float), EPS))
    return vals[np.isfinite(vals)]

print(f"\n=== Hauksson pre-Ridgecrest v3 Summary | horizon={horizon_str}d ===")
obs = mag.loc[(mag["population"] == "test") & (mag["source"] == "observed")]
obs_mag_nll = nll_arr(obs["fine_likelihood"])
obs_gr_nll = nll_arr(obs["etas_likelihood"])
obs_mag_sem = float(obs_mag_nll.std(ddof=1) / np.sqrt(obs_mag_nll.size)) if obs_mag_nll.size > 1 else float("nan")
obs_gr_sem = float(obs_gr_nll.std(ddof=1) / np.sqrt(obs_gr_nll.size)) if obs_gr_nll.size > 1 else float("nan")
print(
    f"  Observed test (n={len(obs)}): "
    f"MAGNET -log p(m) = {obs_mag_nll.mean():.4f} ± {obs_mag_sem:.4f} (event-SEM) | "
    f"GR -log p(m) = {obs_gr_nll.mean():.4f} ± {obs_gr_sem:.4f} (event-SEM)"
)

fc = mag.loc[mag["population"] == "forecast"]
for method, col in (("FINE", "fine_likelihood"), ("etas", "etas_likelihood")):
    sub = fc.loc[fc["source"] == method]
    seed_means = sub.groupby("seed")[col].apply(
        lambda s: float(nll_arr(s).mean()) if len(nll_arr(s)) else float("nan")
    )
    seed_means = seed_means[np.isfinite(seed_means)]
    n_nonempty = int(seed_means.size)
    seed_mean = float(seed_means.mean()) if n_nonempty else float("nan")
    seed_sem = (
        float(seed_means.std(ddof=1) / np.sqrt(n_nonempty))
        if n_nonempty > 1
        else float("nan")
    )
    pooled_vals = nll_arr(sub[col])
    pooled_mean = float(pooled_vals.mean()) if pooled_vals.size else float("nan")
    counts = sub.groupby("seed").size()
    c_min = int(counts.min()) if len(counts) else 0
    c_med = float(counts.median()) if len(counts) else 0.0
    c_max = int(counts.max()) if len(counts) else 0
    s16 = sub.loc[sub["seed"] == 16]
    s16_nll = float(nll_arr(s16[col]).mean()) if len(s16) else float("nan")
    print(
        f"  Forecast {method:<4s}: -log p(m) = {seed_mean:.4f} ± {seed_sem:.4f} (seed-SEM) | "
        f"pooled = {pooled_mean:.4f} | non-empty seeds = {n_nonempty}/30 | "
        f"total events = {len(sub)} (min/med/max per seed = {c_min}/{c_med:.1f}/{c_max}) | "
        f"seed16: n={len(s16)}, -log p={s16_nll:.4f}"
    )

print(f"SCORE_COMPLETE horizon={horizon_str}d", flush=True)
PY
