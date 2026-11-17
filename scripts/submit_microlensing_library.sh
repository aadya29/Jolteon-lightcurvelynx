#!/bin/bash
# Build the microlensing library on Illinois Campus Cluster GPUs (H100, compute capability 9.0).
# Each array task makes every NTASKS-th cell of config/microlensing_library.toml; finished cells are
# skipped, so resubmitting resumes. Then combine on any node:
#   sbatch scripts/submit_microlensing_library.sh
#   conda run -p $ENV python scripts/make_microlensing_library.py --combine
#
#SBATCH --job-name=ml_library
#SBATCH --partition=secondary
#SBATCH --account=caps
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-39
#SBATCH --output=logs/ml_library_%A_%a.log

NTASKS=40   # = size of --array
ENV=/projects/ncsa/caps/aadyaa2/conda/envs/microlensing

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
"$ENV/bin/python" scripts/make_microlensing_library.py --task "$SLURM_ARRAY_TASK_ID" --ntasks "$NTASKS"
