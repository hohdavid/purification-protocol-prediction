#!/bin/bash
#SBATCH --job-name=bioclip_ablation
#SBATCH --gpus=1
#SBATCH --nodelist=gpu3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/ablation_%j.log
# Runs the ablation on the cluster for both splits. Submit from the repo root: sbatch bioclip/ablation.sh

set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate prot_env
if [ -f "$SLURM_SUBMIT_DIR/bioclip/ablation.py" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$SLURM_SUBMIT_DIR/.."; fi
ROOT=$(pwd)
NJOBS=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "repo root $ROOT | node $(hostname) | job ${SLURM_JOB_ID:-local} | $NJOBS workers | $(date)"

echo "== preflight"
for f in records_trusted.csv sequence_space.h5 text_space_records.pkl mmseqs/allvsall.m8; do
    test -s "data/processed/$f" || { echo "missing data/processed/$f"; exit 1; }
done
python -u - <<'EOF'
import importlib.util, sys
need = {"numpy": "numpy", "pandas": "pandas", "h5py": "h5py", "torch": "torch", "sklearn": "scikit-learn",
        "scipy": "scipy", "matplotlib": "matplotlib", "joblib": "joblib"}
missing = [pip for mod, pip in need.items() if importlib.util.find_spec(mod) is None]
if missing:
    sys.exit("prot_env is missing packages: pip install " + " ".join(missing))
import os, sklearn, torch, matplotlib
from sklearn.ensemble import HistGradientBoostingClassifier
if not hasattr(HistGradientBoostingClassifier, "staged_predict_proba"):
    sys.exit(f"scikit-learn {sklearn.__version__} is too old: pip install -U 'scikit-learn>=1.0'")
cache = "data/processed/biophys_features.csv"
if not os.path.exists(cache) and importlib.util.find_spec("Bio") is None:
    sys.exit(f"{cache} is missing and Biopython is not installed: pip install biopython")
print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | sklearn {sklearn.__version__} | "
      f"matplotlib {matplotlib.__version__} | biophys cache {'present' if os.path.exists(cache) else 'will be computed'}")
EOF

if [ "${RUN_DEEPTMHMM:-0}" = 1 ]; then
    echo "== DeepTMHMM on data/processed/mmseqs/proteins.fasta"
    mkdir -p data/processed/deeptmhmm
    cd data/processed/deeptmhmm
    biolib run ${DEEPTMHMM_LOCAL:+--local} DTU/DeepTMHMM --fasta ../mmseqs/proteins.fasta
    cp biolib_results/predicted_topologies.3line .
    cd "$ROOT"
    EXTRA_BIOPHYS=1
fi

ARGS=(--seeds "${SEEDS:-5}" --n-jobs "$NJOBS")
if [ "${EXTRA_BIOPHYS:-0}" = 1 ]; then ARGS+=(--extra-biophys); fi
if [ "${NO_CLIP:-0}" = 1 ]; then ARGS+=(--no-clip); fi
for split in ${SPLITS:-paper homology}; do
    echo "== $split split | $(date)"
    python -u bioclip/ablation.py --split "$split" --outdir "results/ablation/$split" "${ARGS[@]}"
done
echo "== done | $(date)"
