#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Paper-figures HTML for the ANSS MAGNET grid cell with the best validation loss.
# CPU only: the notebook pins CUDA_VISIBLE_DEVICES=-1. Do not take a GPU.

set -euo pipefail

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote
export PROJ_DATA="$CONDA_PREFIX/share/proj" PROJ_LIB="$PROJ_DATA"
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=1
export TF_CPP_MIN_LOG_LEVEL=2

/data/neriberman/envs/etas_remote/bin/python - << 'PY'
import json
import pathlib
import sys

sys.path.insert(0, "runnable_code")
import magnet_model_report

repo = pathlib.Path("/data/neriberman/etas")
experiment = (
    repo
    / "outputs/anss_magnet_hparam_grid/lr_1e-04_bs_256/magnet/_repetition_0"
)
cfg_path = repo / "config/rolling_continuation_anss_comcat_bayona.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
cfg.setdefault("magnet", {})
cfg["magnet"]["mode"] = "load"
cfg["magnet"]["model_dir"] = str(experiment.relative_to(repo))
work_gin = (
    repo
    / "outputs/anss_magnet_hparam_grid/lr_1e-04_bs_256/magnet_generated/working_magnet.gin"
)
report_dir = repo / "outputs/anss_magnet_hparam_grid/lr_1e-04_bs_256/reports"
paths = magnet_model_report.run(
    repo_root=repo,
    experiment_dir=experiment,
    continuation_cfg=cfg,
    continuation_config_path=cfg_path,
    working_gin_path=work_gin,
    report_dir=report_dir,
    report_options={
        "formats": ["html"],
        # Benchmarks are already in reports/analysis_cache from the prior run.
        "force_recompute": False,
        "force_benchmark_recompute": False,
        "kernel": "etas_remote",
    },
)
print("REPORT", {key: str(value) if value else None for key, value in paths.items()}, flush=True)
PY
