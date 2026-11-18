#!/bin/bash
# Build the microlensing library on the caps-gpu node (4 H100s, compute capability 9.0; 7-day limit).
# Each array task makes every NTASKS-th cell of config/microlensing_library.toml; finished cells are
# skipped, so resubmitting resumes. Then combine on any node:
#   sbatch scripts/submit_microlensing_library.sh
#   conda run -p $ENV python scripts/make_microlensing_library.py --combine
#
#SBATCH --job-name=ml_library
#SBATCH --partition=caps-gpu
#SBATCH --account=caps
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/ml_library_%A_%a.log

NTASKS=4    # = size of --array (one task per H100)
ENV=/projects/ncsa/caps/aadyaa2/conda/envs/microlensing

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
"$ENV/bin/python" scripts/make_microlensing_library.py --task "$SLURM_ARRAY_TASK_ID" --ntasks "$NTASKS"
