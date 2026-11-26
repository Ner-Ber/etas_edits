#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:0
#SBATCH --job-name=hfv4_preseed
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Stage 0 for Hauksson full-test-set (Berman et al.) v4 (NumPy sampler) on HGX:
#   Pre-seed and verify all 23 ETAS anchor inversions across all 6 horizons
#   (0.5, 1, 4, 7, 60, 300 d) under outputs/rolling_continuation_hauksson_full_v4_numpy_h<H>d
#   so no GPU worker blocks waiting on inversion_cache_leader_seed.
#   Never touches or overwrites any v3 outputs and never copies TFP realizations.
#
# Usage:
#   sbatch scripts/sbatch_hauksson_full_v4_numpy_preseed.sh [HORIZONS] [CONFIG] [OUT_PREFIX]

set -euo pipefail

HORIZONS=${1:-"0.5,1,4,7,60,300"}
FULL_CFG=${2:-"config/rolling_continuation_hauksson_full_v4_numpy_hgx.json"}
FULL_PREFIX=${3:-"outputs/rolling_continuation_hauksson_full_v4_numpy"}

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote
export PROJ_DATA="$CONDA_PREFIX/share/proj" PROJ_LIB="$PROJ_DATA"
export ETAS_FINE_AH_GPU=0
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

PY=/data/neriberman/envs/etas_remote/bin/python

echo "job_id=${SLURM_JOB_ID:-local} host=$(hostname) branch=$(git rev-parse --abbrev-ref HEAD) head=$(git rev-parse --short HEAD)"
echo "horizons=${HORIZONS} config=${FULL_CFG} out_prefix=${FULL_PREFIX}"

"$PY" scripts/preseed_hauksson_full_v3_inversions.py \
  --config "$FULL_CFG" \
  --full-root-prefix "$FULL_PREFIX" \
  --horizons "$HORIZONS"

echo "PRESEED_COMPLETE horizons=${HORIZONS}"
