[README.md](https://github.com/user-attachments/files/35455363/README.md)
# Purification protocol prediction

Predicting protein purification protocols (elution, lysis buffer, desalting, salt, pH, reducing agent, detergent) from a protein's sequence, expression tag and host. Includes the data pipeline, a benchmark of a CLIP-style retrieval model against simple baselines, and an ablation of which inputs help.

## Repository layout

```
data_prep/
  build_dataset.py       proteins.json -> one row per protocol record, paired with a UniProt sequence
  embed_dataset.py       ProtT5 sequence embeddings + SapBERT protocol-text embeddings
  embed.sh               SLURM job for embed_dataset.py
  tag_labels.py          summary of affinity tags in the records
bioclip/
  Bio_Clip_Training.py   CLIP model, training loop, retrieval evaluation (Recall@k)
  train.sh               SLURM job: train CLIP and print Recall@1/5/10
  benchmark.py           CLIP vs ProtT5 / MMseqs2 nearest neighbour, supervised and majority baselines
  benchmark.sh           SLURM job for benchmark.py
  ablation.py            ablation ladder: which inputs beat the baseline on accuracy and macro-F1
  ablation.sh            SLURM job for ablation.py (both splits)
data/
  raw/proteins.json      protocol records extracted from papers, with each paper's UniProt IDs
  processed/             records, embeddings, biophysical features, MMseqs2 all-vs-all hits
results/
  benchmark/{paper,homology}/   benchmark tables and plots
  ablation/{paper,homology}/    ablation tables, CSVs and plots
```

## Running the pipeline

Run from the repo root unless noted.

1. `python data_prep/build_dataset.py` - builds `records.csv`, `records_trusted.csv` and `records_unresolved.csv`
2. `cd data_prep && sbatch embed.sh` - writes `sequence_space.h5` and `text_space_records.pkl` (GPU)
3. MMseqs2 all-vs-all search on the protein sequences -> `data/processed/mmseqs/allvsall.m8`
4. `cd bioclip && sbatch benchmark.sh`, or `python bioclip/benchmark.py --split {paper,homology}`
5. `sbatch bioclip/ablation.sh`, or `python bioclip/ablation.py --split {paper,homology} --outdir results/ablation/<split>`
6. `cd bioclip && sbatch train.sh` - trains CLIP and prints Recall@1/5/10

## Where things are in the code

| What | Where |
|---|---|
| Record -> UniProt pairing | `pair_record`, `score_candidates` in `build_dataset.py` |
| Labels from protocol text | `elution_class`, `lysis_class`, `desalting_class`, `nacl_bin`, `reducing_agent` in `benchmark.py`; `iex_label`, `ph_bin`, `detergent_label` in `ablation.py` |
| Tag from construct name / plasmid | `assign_tag`, `plasmid_tags` in `build_dataset.py`; `tag_input` in `ablation.py` |
| Expression host | `host_input` in `ablation.py` |
| Biophysical features | `biophys_row` in `ablation.py` |
| Homology split | `homology_components`, `homology_split` in `benchmark.py` |
| CLIP train/test split (by protein and paper) | `split_groups` in `Bio_Clip_Training.py` |
| Ablation models and selection rule | `lr_logp`, `hgb_logps`, `knn_logps`, `select` in `ablation.py` |
| Bootstrap and "beats both" | `boot_acc_f1`, `analyze` in `ablation.py` |
