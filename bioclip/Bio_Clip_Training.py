# CLIP model that aligns ProtT5 sequence embeddings with protocol-text embeddings.

import h5py
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# Two projection heads that map sequence and text embeddings into a shared space
class BioCLIP(nn.Module):
    def __init__(self, seq_dim=1024, text_dim=768, shared_dim=512):
        super().__init__()
        self.seq_projector = nn.Sequential(
            nn.Linear(seq_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(shared_dim, shared_dim)
        )
        self.text_projector = nn.Sequential(
            nn.Linear(text_dim, shared_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(shared_dim, shared_dim)
        )
        self.temperature = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, seq_emb, text_emb):
        z_seq = F.normalize(self.seq_projector(seq_emb), p=2, dim=-1)
        z_text = F.normalize(self.text_projector(text_emb), p=2, dim=-1)
        return z_seq, z_text

def positive_mask(seq_group, text_group):
    return (seq_group[:, None] == seq_group[None, :]) | (text_group[:, None] == text_group[None, :])

# Contrastive loss where every protocol of the same protein counts as a positive
def multi_positive_loss(z_seq, z_text, pos_mask, temperature):
    t = torch.clamp(temperature.exp(), max=100.0)
    logits = (z_seq @ z_text.T) * t
    targets = pos_mask.float()
    loss_seq_to_text = F.cross_entropy(logits, targets / targets.sum(dim=1, keepdim=True))
    loss_text_to_seq = F.cross_entropy(logits.T, targets.T / targets.T.sum(dim=1, keepdim=True))
    return (loss_seq_to_text + loss_text_to_seq) / 2

# Records + sequence/text embeddings for one step (lysis, elution or desalting)
def load_step_data(step_name, records_path, h5_path, pkl_path, max_len):
    df = pd.read_csv(records_path, dtype={"record_id": str, "uniprot_id": str, "pmid": str})
    df = df[df["seq_len"] <= max_len]

    with open(pkl_path, "rb") as f:
        text_data = pickle.load(f)
    text_index = {rid: i for i, rid in enumerate(text_data["record_ids"][step_name])}
    df = df[df["record_id"].isin(text_index)]

    with h5py.File(h5_path, "r") as f:
        missing = sorted(set(df["uniprot_id"]) - set(f.keys()))
        if missing:
            print(f"WARNING: {len(missing)} UniProt IDs have no sequence embedding (run embed_dataset.py); "
                  f"dropping their records")
        df = df[~df["uniprot_id"].isin(missing)].reset_index(drop=True)
        seq_vectors = {uid: np.array(f[uid]) for uid in df["uniprot_id"].unique()}

    seq_emb = np.stack([seq_vectors[uid] for uid in df["uniprot_id"]])
    text_emb = text_data["embeddings"][step_name][[text_index[rid] for rid in df["record_id"]]]

    df["text"] = df[step_name].astype(str).str.strip()
    df["seq_group"] = df.groupby("sequence").ngroup()
    df["text_group"] = df.groupby("text").ngroup()
    return df, seq_emb, text_emb

# Train/test split by protein group so a protein never appears on both sides
def split_groups(df):
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for seq_group, pmid in zip(df["seq_group"], df["pmid"]):
        parent[find(("seq", seq_group))] = find(("pmid", pmid))
    roots = [find(("seq", g)) for g in df["seq_group"]]
    return pd.factorize(pd.Series(roots, dtype=object))[0]

def train_model(seq_emb, text_emb, seq_group, text_group, device, epochs=150, batch_size=512, seed=42,
                multi_positive=True, log=False, on_epoch=None):
    torch.manual_seed(seed)
    train_dataset = TensorDataset(
        torch.tensor(seq_emb).float(), 
        torch.tensor(text_emb).float(),
        torch.tensor(seq_group),
        torch.tensor(text_group)
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = BioCLIP(seq_dim=seq_emb.shape[1], text_dim=text_emb.shape[1]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for seq_batch, text_batch, seq_batch_group, text_batch_group in train_loader:
            seq_batch, text_batch = seq_batch.to(device), text_batch.to(device)
            if multi_positive:
                pos_mask = positive_mask(seq_batch_group, text_batch_group).to(device)
            else:
                pos_mask = torch.eye(len(seq_batch), dtype=torch.bool, device=device)
            optimizer.zero_grad()
            
            z_seq, z_text = model(seq_batch, text_batch)
            loss = multi_positive_loss(z_seq, z_text, pos_mask, model.temperature)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if log and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(f"Epoch [{epoch+1}/{epochs}] | Training Loss: {total_loss/len(train_loader):.4f}")
        if on_epoch is not None:
            on_epoch(epoch + 1, model)
    return model

# Hit@k: is a protocol of the right class among the top-k retrieved?
def evaluate_hits(model, seq_emb, text_emb, df, device, k_list=[1, 5, 10]):
    model.eval()
    with torch.no_grad():
        z_seq, z_text = model(torch.tensor(seq_emb).float().to(device), torch.tensor(text_emb).float().to(device))

    seq_group = df["seq_group"].to_numpy()
    rows_pos = positive_mask(seq_group, df["text_group"].to_numpy())
    queries = df.drop_duplicates("seq_group").index.to_numpy()
    similarities = (z_seq[queries] @ z_text.T).cpu().numpy()
    n = similarities.shape[1]

    hits = {k: 0.0 for k in k_list}
    chance = {k: 0.0 for k in k_list}
    for q, row in zip(queries, similarities):
        pos = rows_pos[seq_group == seq_group[q]].any(axis=0)
        ranked = np.argsort(-row)
        m = int(pos.sum())
        for k in k_list:
            hits[k] += pos[ranked[:k]].any()
            chance[k] += 1.0 if k > n - m else 1 - np.prod([(n - m - i) / (n - i) for i in range(k)])

    return ({k: 100.0 * hits[k] / len(queries) for k in k_list},
            {k: 100.0 * chance[k] / len(queries) for k in k_list}, len(queries))

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}\n")

    records_file = PROCESSED_DIR / "records_trusted.csv"
    h5_file = PROCESSED_DIR / "sequence_space.h5"
    pkl_file = PROCESSED_DIR / "text_space_records.pkl"

    ARTIFACTS_DIR.mkdir(exist_ok=True)

    steps = ['lysis', 'elution', 'desalting']
    max_len = 1000
    epochs = 150
    batch_size = 512
    seed = 42

    for step in steps:
        print("="*60)
        print(f" TRAINING EXPERT MODEL: SEQUENCE <-> {step.upper()}")
        print("="*60)

        df, seq_emb, text_emb = load_step_data(step, records_file, h5_file, pkl_file, max_len)

        if len(df) < batch_size:
            print(f"Not enough data to train contrastive model for {step}. Skipping...\n")
            continue

        groups = split_groups(df)
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_idx, test_idx = next(splitter.split(df, groups=groups))
        train_df, test_df = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

        print(f"Data Split: {len(train_idx)} Training Records ({train_df['seq_group'].nunique()} sequences) | "
              f"{len(test_idx)} Testing Records ({test_df['seq_group'].nunique()} sequences)")

        model = train_model(seq_emb[train_idx], text_emb[train_idx], train_df["seq_group"].to_numpy(),
                            train_df["text_group"].to_numpy(), device, epochs, batch_size, seed, log=True)

        print(f"\nEvaluating {step.upper()} on Unseen Test Set (new sequences and papers)...")
        hits, chance, n_queries = evaluate_hits(model, seq_emb[test_idx], text_emb[test_idx], test_df, device)
        print(f"{n_queries} test sequences ranked against {len(test_idx)} test protocols")
        for k in hits:
            print(f"Hit@{k:<2d}: {hits[k]:5.1f}%  (random ranking: {chance[k]:5.1f}%)  "
                  f"- one of the sequence's own protocols in the top {k}")

        weights_file = ARTIFACTS_DIR / f"bioclip_weights_{step}.pth"
        torch.save(model.state_dict(), weights_file)

        model.eval()
        with torch.no_grad():
            full_seq_tensor = torch.tensor(seq_emb).float().to(device)
            full_text_tensor = torch.tensor(text_emb).float().to(device)
            aligned_seq, aligned_text = model(full_seq_tensor, full_text_tensor)

            aligned_seq = aligned_seq.cpu().numpy()
            aligned_text = aligned_text.cpu().numpy()

        db_file = ARTIFACTS_DIR / f"aligned_spaces_{step}.pkl"
        with open(db_file, "wb") as f:
            pickle.dump({
                "record_ids": df["record_id"].tolist(),
                "uniprot_ids": df["uniprot_id"].tolist(),
                "pmids": df["pmid"].tolist(),
                "tags": df["tag"].tolist(),
                "raw_texts": df["text"].tolist(),
                "aligned_seq": aligned_seq,
                "aligned_text": aligned_text
            }, f)

        print(f"\nSuccess! Exported {weights_file} and {db_file}\n")
