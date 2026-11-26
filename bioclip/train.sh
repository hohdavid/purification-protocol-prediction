#!/bin/bash
#SBATCH --job-name=train_bioclip
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/train_bioclip.log
# Trains the CLIP model (Bio_Clip_Training.py) on the cluster

source ~/miniconda3/etc/profile.d/conda.sh
conda activate prot_env

SCRIPT="Bio_Clip_Training.py"

python $SCRIPT
