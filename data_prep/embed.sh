#!/bin/bash
#SBATCH --job-name=embed_dataset
#SBATCH --gpus=1
#SBATCH --nodelist=gpu2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --output=slurm_logs/embed_dataset.log
# Computes ProtT5 and SapBERT embeddings on the cluster

source ~/miniconda3/etc/profile.d/conda.sh
conda activate prot_env

python embed_dataset.py --verify 5
