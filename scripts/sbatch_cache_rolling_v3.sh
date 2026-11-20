#!/bin/bash
#SBATCH -p debug
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -o /data/neriberman/etas/logs/%x_%j.out

# Post-run rolling analysis & space-time log-likelihood scoring for one horizon.
# Note: cache_rolling_analysis.py imports numba via etas/catalog_loglikelihood.py;
# install numba into /data/neriberman/envs/etas_remote before running on HGX,
# or rsync finished horizon directories to hanamel and score there.
#
#   sbatch --job-name=hv3_score_7d scripts/sbatch_cache_rolling_v3.sh \
#     outputs/rolling_continuation_hauksson_pre_ridgecrest_v3_h7d \
#     config/rolling_continuation_hauksson_pre_ridgecrest_v3.json \
#     7

set -euo pipefail

OUTROOT=$1
CONFIG=$2
HORIZON=$3
DH=${4:-0.1}
NUM_SIMS=${5:-200}

cd /data/neriberman/etas
mkdir -p /data/neriberman/etas/logs

source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /data/neriberman/envs/etas_remote

WORKERS="${SLURM_CPUS_PER_TASK:-4}"
export PROJ_DATA="$CONDA_PREFIX/share/proj"
export PROJ_LIB="$PROJ_DATA"
export PYTHONPATH="/data/neriberman/etas:/data/neriberman/eq_mag_prediction/eq_mag_prediction_clean-ifs${PYTHONPATH:+:$PYTHONPATH}"
export MAGNET_INCREMENTAL_ENCODERS=1
export MAGNET_INCREMENTAL_FEATURE_STATE=1
export MAGNET_INCREMENTAL_SLIDING=1

export OMP_NUM_THREADS=$WORKERS
export OPENBLAS_NUM_THREADS=$WORKERS
export MKL_NUM_THREADS=$WORKERS
export VECLIB_MAXIMUM_THREADS=$WORKERS
export NUMEXPR_NUM_THREADS=$WORKERS
export TF_NUM_INTRAOP_THREADS=$WORKERS
export TF_NUM_INTEROP_THREADS=$WORKERS

/data/neriberman/envs/etas_remote/bin/python runnable_code/cache_rolling_analysis.py \
  --output-root "$OUTROOT" \
  --config "$CONFIG" \
  --horizon-days "$HORIZON" \
  --dh "$DH" \
  --num-simulations "$NUM_SIMS" \
  --ll-threads "$WORKERS"
