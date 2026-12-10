#!/bin/bash
# Train one forward PINN run and make its plots.
#   sbatch -J pinn_pipe     scripts/run_pinn.sbatch pinn_pipe
#   sbatch -J pinn_cylinder scripts/run_pinn.sbatch pinn_cylinder
#   sbatch -J smoke_pipe --time=00:20:00 scripts/run_pinn.sbatch pinn_pipe --smoke
#SBATCH --partition=l40s-gcondo
#SBATCH --account=gk-l40s-gcondo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_%x_%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"            # submit from the repo root; logs/ must exist
module load miniforge3/25.3.0-3
source "${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh"
conda activate fluid_ml_exp

NAME=$1; shift
SUFFIX=""
[[ " $* " == *" --smoke "* ]] && SUFFIX="_smoke"

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader) start=$(date)"
python scripts/train_pinn.py --config "configs/${NAME}.yaml" "$@"
python scripts/plot_pinn.py --name "${NAME}${SUFFIX}"
echo "end=$(date)"
