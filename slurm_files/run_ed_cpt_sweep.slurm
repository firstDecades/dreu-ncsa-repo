#!/bin/bash
#SBATCH --job-name=ed_kagome_sweep
#SBATCH --account=bhju-dtai-gh
#SBATCH --partition=ghx4   # Use standard 1x batch queue (e.g., ghx4), NOT interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32                 # Adjust to your node's CPU core count
#SBATCH --gpus-per-node=1                  # Not being used
#SBATCH --mem=64G
#SBATCH --time=04:00:00                    # Hard automatic kill-switch failsafe
#SBATCH --output=logs/ed_sweep_%j.out
#SBATCH --error=logs/ed_sweep_%j.err

set -e  # Exit immediately if any command fails

# Prevent BLAS/OpenMP thread oversubscription when running parallel workers
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

# Activate your environment
source ~/.bashrc
conda activate <your_env_name>

# Run the parameter sweep script
python generate_ed_dataset.py

# Explicitly exit with success code; Slurm immediately releases the node here
exit 0