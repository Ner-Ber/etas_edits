#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=40G
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Optional time-saver: copy the 12 verified yearly ETAS inversions (0.5d, 1d, 4d)
# from _short_v2 into the isolated v3 per-horizon output roots, rewriting fn_ip,
# fn_src, and active_inversion.json so each v3 horizon root is 100% self-contained.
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

export OMP_NUM_THREADS=$WORKERS
export OPENBLAS_NUM_THREADS=$WORKERS
export MKL_NUM_THREADS=$WORKERS
export VECLIB_MAXIMUM_THREADS=$WORKERS
export NUMEXPR_NUM_THREADS=$WORKERS

/data/neriberman/envs/etas_remote/bin/python - <<'PY'
import json
import pathlib
import shutil

repo = pathlib.Path("/data/neriberman/etas")
src_root = repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_short_v2"

horizons = {
    "0.5d": repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h0.5d",
    "1d": repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h1d",
    "4d": repo / "outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h4d",
}

copied = 0
for htag, dst_root in horizons.items():
    hname = f"horizon_{htag}"
    src_hdir = src_root / hname
    for src_inv in sorted(src_hdir.glob("step_*/inversions/inv_*")):
        step_name = src_inv.parents[1].name
        inv_dirname = src_inv.name
        inv_id = inv_dirname.removeprefix("inv_")
        src_pjson = src_inv / f"parameters_{inv_id}.json"
        payload = json.loads(src_pjson.read_text(encoding="utf-8"))
        if not (payload.get("inversion_done") and payload.get("final_parameters") is not None):
            raise RuntimeError(f"Incomplete source inversion: {src_pjson}")

        dst_step = dst_root / hname / step_name
        dst_inv = dst_step / "inversions" / inv_dirname
        dst_inv.mkdir(parents=True, exist_ok=True)
        for fn in (
            f"parameters_{inv_id}.json",
            f"sources_{inv_id}.csv",
            f"trig_and_bg_probs_{inv_id}.csv",
        ):
            src_f = src_inv / fn
            if not src_f.is_file():
                raise FileNotFoundError(src_f)
            shutil.copy2(src_f, dst_inv / fn)

        dst_pjson = dst_inv / f"parameters_{inv_id}.json"
        payload["fn_ip"] = str((dst_inv / f"trig_and_bg_probs_{inv_id}.csv").resolve())
        payload["fn_src"] = str((dst_inv / f"sources_{inv_id}.csv").resolve())
        dst_pjson.write_text(json.dumps(payload), encoding="utf-8")

        active = dst_step / "active_inversion.json"
        active.write_text(
            json.dumps({"inv_id": inv_id, "parameters_json": str(dst_pjson.resolve())}),
            encoding="utf-8",
        )
        copied += 1
        print(f"Pre-seeded {hname}/{step_name}/inversions/{inv_dirname} -> {dst_root}", flush=True)

print(f"Done. Pre-seeded {copied} verified ETAS inversions.", flush=True)
PY
