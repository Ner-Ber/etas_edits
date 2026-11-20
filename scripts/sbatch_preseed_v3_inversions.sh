#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Copy the 12 verified yearly ETAS anchor inversions (0.5d, 1d, 4d) from
# _short_v2 into the isolated v3 per-horizon output roots, rewriting fn_ip,
# fn_src, and active_inversion.json to the new v3 paths, and verifying that
# ETASParameterCalculation.load_calculation(...) succeeds on all 12 anchors.
# Forecast catalogs are NEVER copied.
#
#   sbatch --job-name=hv3_preseed scripts/sbatch_preseed_v3_inversions.sh

set -euo pipefail

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote

WORKERS="${SLURM_CPUS_PER_TASK:-1}"
export PROJ_DATA="$CONDA_PREFIX/share/proj"
export PROJ_LIB="$PROJ_DATA"
export PYTHONPATH="/data/neriberman/etas${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

export OMP_NUM_THREADS=$WORKERS
export OPENBLAS_NUM_THREADS=$WORKERS
export MKL_NUM_THREADS=$WORKERS
export VECLIB_MAXIMUM_THREADS=$WORKERS
export NUMEXPR_NUM_THREADS=$WORKERS

/data/neriberman/envs/etas_remote/bin/python - <<'PY'
import json
import os
import pathlib
import shutil
import sys

repo = pathlib.Path("/data/neriberman/etas")
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "runnable_code"))

import continuation_compare as compare
import rolling_continuation as rc
from etas.inversion import ETASParameterCalculation

cfg = json.loads(
    (repo / "config/rolling_continuation_hauksson_pre_ridgecrest_v3.json").read_text(
        encoding="utf-8"
    )
)
src_root = repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_short_v2"
interval = rc.parse_inversion_interval(cfg["inversion_interval"])

horizons = [
    (0.5, "0.5d", repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h0.5d"),
    (1.0, "1d", repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h1d"),
    (4.0, "4d", repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h4d"),
]

copied = 0
verified = 0
expected_total = 12

for h_days, htag, dst_root in horizons:
    hname = f"horizon_{htag}"
    src_hdir = src_root / hname
    steps = rc.compute_rolling_steps(
        timewindow_start=cfg["timewindow_start"],
        timewindow_end=cfg["timewindow_end"],
        testwindow_end=cfg["testwindow_end"],
        horizon_days=h_days,
        auxiliary_start=cfg["auxiliary_start"],
    )
    anchor_steps = sorted(set(rc.inversion_anchor_indices(steps, interval)))
    if len(anchor_steps) != 4:
        raise RuntimeError(
            f"Expected 4 yearly anchors for {hname}, got {len(anchor_steps)}: {anchor_steps}"
        )

    for anchor_idx in anchor_steps:
        step = steps[anchor_idx]
        step_name = rc.step_dir_name(anchor_idx)
        inv_cfg = {
            "fn_catalog": str(compare._resolve_path(repo, cfg["fn_catalog"])),
            "auxiliary_start": cfg["auxiliary_start"],
            "timewindow_start": str(step.train_start),
            "timewindow_end": str(step.train_end),
            "testwindow_end": str(step.forecast_end),
            "theta_0": cfg["theta_0"],
            "mc": cfg["mc"],
            "delta_m": cfg["delta_m"],
            "coppersmith_multiplier": cfg.get("coppersmith_multiplier", 100),
            "shape_coords": str(compare._resolve_path(repo, cfg["shape_coords"])),
        }
        expected_inv_id = compare.inversion_id_from_config(
            inv_cfg,
            store_pij=bool(cfg.get("store_pij", False)),
            store_distances=bool(cfg.get("store_distances", False)),
        )
        inv_dirname = f"inv_{expected_inv_id}"
        src_inv = src_hdir / step_name / "inversions" / inv_dirname
        if not src_inv.is_dir():
            raise FileNotFoundError(
                f"Expected verified short_v2 anchor not found: {src_inv}"
            )

        src_pjson = src_inv / f"parameters_{expected_inv_id}.json"
        payload = json.loads(src_pjson.read_text(encoding="utf-8"))
        if not (
            payload.get("inversion_done")
            and payload.get("final_parameters") is not None
        ):
            raise RuntimeError(f"Incomplete source inversion: {src_pjson}")

        dst_step = dst_root / hname / step_name
        dst_inv = dst_step / "inversions" / inv_dirname
        dst_inv.mkdir(parents=True, exist_ok=True)
        for fn in (
            f"parameters_{expected_inv_id}.json",
            f"sources_{expected_inv_id}.csv",
            f"trig_and_bg_probs_{expected_inv_id}.csv",
        ):
            src_f = src_inv / fn
            if not src_f.is_file():
                raise FileNotFoundError(src_f)
            shutil.copy2(src_f, dst_inv / fn)

        dst_pjson = (dst_inv / f"parameters_{expected_inv_id}.json").resolve()
        dst_ip = (dst_inv / f"trig_and_bg_probs_{expected_inv_id}.csv").resolve()
        dst_src = (dst_inv / f"sources_{expected_inv_id}.csv").resolve()
        payload["fn_ip"] = str(dst_ip)
        payload["fn_src"] = str(dst_src)
        dst_pjson.write_text(json.dumps(payload), encoding="utf-8")

        active = dst_step / "active_inversion.json"
        active_tmp = dst_step / f".active_inversion.{os.getpid()}.json.tmp"
        active_tmp.write_text(
            json.dumps(
                {
                    "inv_id": expected_inv_id,
                    "parameters_json": str(dst_pjson),
                }
            ),
            encoding="utf-8",
        )
        active_tmp.replace(active)
        copied += 1

        # Verify reloaded active_inversion.json -> parameters_*.json -> ETASParameterCalculation.load_calculation
        active_payload = json.loads(active.read_text(encoding="utf-8"))
        reloaded_pjson = pathlib.Path(active_payload["parameters_json"])
        if not str(reloaded_pjson).startswith(str(dst_root.resolve())):
            raise RuntimeError(f"parameters_json escapes dst_root: {reloaded_pjson}")
        reloaded = json.loads(reloaded_pjson.read_text(encoding="utf-8"))
        for key in ("fn_ip", "fn_src"):
            if not str(reloaded.get(key, "")).startswith(str(dst_root.resolve())):
                raise RuntimeError(f"{key} escapes dst_root: {reloaded.get(key)}")
            if not pathlib.Path(reloaded[key]).is_file():
                raise FileNotFoundError(f"Missing rewritten {key}: {reloaded[key]}")

        calc = ETASParameterCalculation.load_calculation(reloaded)
        if not calc.inversion_done or not calc.theta:
            raise RuntimeError(f"Loaded calculation incomplete: {reloaded_pjson}")
        if calc.source_events is None or len(calc.source_events) == 0:
            raise RuntimeError(f"Loaded calculation has empty source_events: {reloaded_pjson}")
        if calc.target_events is None or len(calc.target_events) == 0:
            raise RuntimeError(f"Loaded calculation has empty target_events: {reloaded_pjson}")
        verified += 1
        print(
            f"Pre-seeded & verified [{verified}/{expected_total}] "
            f"{hname}/{step_name}/inversions/{inv_dirname} "
            f"(n_src={len(calc.source_events)}, n_tgt={len(calc.target_events)}, beta={calc.beta:.4f})",
            flush=True,
        )

if copied != expected_total or verified != expected_total:
    raise RuntimeError(
        f"Pre-seed count mismatch: copied={copied}, verified={verified}, expected={expected_total}"
    )

print(
    f"SUCCESS: Pre-seeded and verified all {verified}/{expected_total} ETAS anchor inversions.",
    flush=True,
)
PY
