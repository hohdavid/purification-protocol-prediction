# Embeds protein sequences with ProtT5 (sequence_space.h5) and protocol texts with SapBERT (text_space_records.pkl).

import argparse
import gc
import pickle
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
if not (PROCESSED_DIR / "records.csv").exists():
    PROCESSED_DIR = Path(__file__).resolve().parent

SEQ_MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
TEXT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
STEPS = ["lysis", "elution", "desalting"]

if torch.cuda.is_available():
    device = torch.device("cuda:0")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


def prep_sequence(seq):
    seq = seq.replace("U", "X").replace("Z", "X").replace("O", "X")
    return " ".join(seq)


def load_prot_t5(model_name):
    from transformers import T5EncoderModel, T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_name, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_name, torch_dtype=torch.float32).to(device).eval()
    return model, tokenizer


# Mean-pooled ProtT5 embedding for one sequence
@torch.no_grad()
def embed_sequence(model, tokenizer, seq):
    inputs = tokenizer(prep_sequence(seq), return_tensors="pt").to(device)
    return model(**inputs).last_hidden_state[0].mean(dim=0).float().cpu().numpy()


# Embed every unique UniProt sequence into an h5 file (skips ones already done)
def embed_sequences(df, h5_path, model_name, overwrite=False, verify=0):
    proteins = df.drop_duplicates("uniprot_id").set_index("uniprot_id")["sequence"]
    n_seq = df.groupby("uniprot_id")["sequence"].nunique()
    assert (n_seq == 1).all(), f"UniProt IDs with conflicting sequences: {n_seq[n_seq > 1].index.tolist()}"

    with h5py.File(h5_path, "a") as h5:
        existing = set(h5.keys())
        todo = proteins if overwrite else proteins[~proteins.index.isin(existing)]
        check = [uid for uid in proteins.index if uid in existing][:verify]
        print(f"Sequences: {len(proteins)} UniProt IDs in records, {len(existing)} keys already in {h5_path.name}, "
              f"{len(todo)} to embed" + (" (--overwrite)" if overwrite else ""))
        if len(todo) == 0 and not check:
            return

        print(f"Loading {model_name} on {device} ...")
        model, tokenizer = load_prot_t5(model_name)

        if check:
            print(f"Verifying {len(check)} stored vectors against a fresh embedding:")
            for uid in check:
                old = np.asarray(h5[uid])
                new = embed_sequence(model, tokenizer, proteins[uid])
                cos = float(old @ new / (np.linalg.norm(old) * np.linalg.norm(new)))
                print(f"  {uid:12s} len {len(proteins[uid]):5d}  cosine {cos:.6f}")

        todo = todo.loc[todo.str.len().sort_values(ascending=False).index]
        failed = []
        start = time.time()
        for i, (uid, seq) in enumerate(todo.items(), 1):
            try:
                emb = embed_sequence(model, tokenizer, seq)
            except torch.cuda.OutOfMemoryError:
                failed.append((uid, len(seq)))
                torch.cuda.empty_cache()
                continue
            if uid in h5:
                del h5[uid]
            h5.create_dataset(uid, data=emb, compression="lzf")
            if i % 100 == 0 or i == len(todo):
                h5.flush()
                print(f"  {i}/{len(todo)} embedded ({time.time() - start:.0f}s)")

        h5.attrs["model"] = model_name
        h5.attrs["pooling"] = "mean over all tokens incl. </s>; U/Z/O -> X"
        print(f"Sequence embeddings: {len(todo) - len(failed)} written, {len(h5.keys())} keys in {h5_path}")
        if failed:
            print(f"  FAILED (out of memory), not written: {failed}")

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# SapBERT embeddings of the lysis / elution / desalting text of every record
def embed_texts(df, pkl_path, model_name, batch_size=64):
    from sentence_transformers import SentenceTransformer
    print(f"Loading {model_name} on {device} ...")
    model = SentenceTransformer(model_name, device=str(device))

    record_ids, embeddings = {}, {}
    for step in STEPS:
        texts = df[step].fillna("").astype(str).str.strip()
        rows = df[texts != ""]
        texts = texts[texts != ""]
        unique = texts.unique().tolist()
        print(f"Texts {step:9s}: {len(texts)} records, {len(unique)} distinct texts")
        emb = model.encode(unique, batch_size=batch_size, show_progress_bar=True,
                           convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        index = {text: i for i, text in enumerate(unique)}
        record_ids[step] = rows["record_id"].tolist()
        embeddings[step] = emb[[index[t] for t in texts]]

    with open(pkl_path, "wb") as f:
        pickle.dump({"model": model_name, "record_ids": record_ids, "embeddings": embeddings}, f)
    print(f"Text embeddings written to {pkl_path} "
          f"({', '.join(f'{s}: {embeddings[s].shape}' for s in STEPS)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, default=PROCESSED_DIR / "records.csv")
    parser.add_argument("--outdir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--only", choices=["seq", "text"], help="embed only sequences or only texts")
    parser.add_argument("--overwrite", action="store_true", help="re-embed sequences already in the h5 file")
    parser.add_argument("--verify", type=int, default=0, metavar="N",
                        help="re-embed N stored sequences and print cosine to the stored vector")
    parser.add_argument("--limit", type=int, help="only the first N records (smoke test)")
    parser.add_argument("--seq-model", default=SEQ_MODEL)
    parser.add_argument("--text-model", default=TEXT_MODEL)
    args = parser.parse_args()

    df = pd.read_csv(args.records, dtype={"record_id": str, "uniprot_id": str, "pmid": str})
    if args.limit:
        df = df.head(args.limit)
    assert df["record_id"].is_unique, "record_id must be unique"
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | {len(df)} records, {df['uniprot_id'].nunique()} proteins from {args.records}")

    if args.only != "text":
        embed_sequences(df, args.outdir / "sequence_space.h5", args.seq_model, args.overwrite, args.verify)
    if args.only != "seq":
        embed_texts(df, args.outdir / "text_space_records.pkl", args.text_model)


if __name__ == "__main__":
    main()
