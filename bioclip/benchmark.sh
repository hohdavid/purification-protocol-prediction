#!/bin/bash
#SBATCH --job-name=bioclip_benchmark
#SBATCH --gpus=1
#SBATCH --nodelist=gpu2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/benchmark_%j.log
# Runs the CLIP benchmark on the cluster. Submit from bioclip/: sbatch benchmark.sh

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate prot_env
cd "$SLURM_SUBMIT_DIR/.."
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "== preflight"
for f in records_trusted.csv sequence_space.h5 text_space_records.pkl mmseqs/allvsall.m8; do
    test -s "data/processed/$f" || { echo "missing data/processed/$f"; exit 1; }
done
python -u -c "import numpy, pandas, h5py, torch, sklearn, matplotlib; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| sklearn', sklearn.__version__, '| matplotlib', matplotlib.__version__)" \
    || { echo "prot_env is missing a package: pip install scikit-learn matplotlib pandas h5py"; exit 1; }

echo "== paper split (learning curve)"
python -u bioclip/benchmark.py --split paper --seeds 5 --fractions 0.25 0.5 0.75 1.0 \
    --outdir results/benchmark/paper

echo "== homology split"
python -u bioclip/benchmark.py --split homology --seeds 5 --outdir results/benchmark/homology
echo "done"
