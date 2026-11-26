# Benchmark: CLIP retrieval vs ProtT5 / MMseqs2 nearest neighbour, supervised models and majority.
# Usage: python bioclip/benchmark.py --split {paper,homology}

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "data_prep"))
from build_dataset import text_tags  # noqa: E402
from Bio_Clip_Training import PROCESSED_DIR, load_step_data, split_groups, train_model  # noqa: E402

RESULTS_DIR = ROOT_DIR / "results" / "benchmark"
STEPS = ["lysis", "elution", "desalting"]
K_LIST = [1, 5, 10]

BANDS = ["<30%", "30–50%", ">50%"]
METHOD_ORDER = ["clip_multi", "clip_single", "nearest_seq", "mmseqs_nn", "supervised",
                "supervised_unbalanced"]
REFERENCE = ["majority", "random"]
LABELS = {"clip_multi": "CLIP (multi-positive)", "clip_single": "CLIP (single-positive)",
          "nearest_seq": "ProtT5 cosine NN", "mmseqs_nn": "MMseqs2 NN",
          "supervised": "Supervised, balanced (ProtT5 → class)",
          "supervised_unbalanced": "Supervised, unbalanced (ProtT5 → class)", "majority": "Majority class", "random": "Random"}
COLORS = {"clip_multi": "#2a78d6", "clip_single": "#eb6834", "nearest_seq": "#1baf7a",
          "mmseqs_nn": "#eda100", "supervised": "#e87ba4", "supervised_unbalanced": "#a3366e"}

SEC_RE = re.compile(r"superdex|superose|sephacryl|gel[\s\-]?filtration|size[\s\-]?exclusion|\bsec\b|"
                    r"sephadex\s*g[\s\-]?(75|100|150|200)|bio[\s\-]?gel\s*a|toyopearl\s*hw|\btsk\b.*\bsw", re.I)
IEX_RE = re.compile(r"anion|cation|ion[\s\-]?exchange|\biex\b|\b(q|sp|cm)[\s\-]?(sepharose|ff|hp|xl)\b|"
                    r"mono[\s\-]?[qs]\b|resource[\s\-]?[qs]\b|source[\s\-]?\d*[qs]\b|hitrap[\s\-]?(q|sp|cm)\b|"
                    r"hiprep.{0,12}\b(q|sp)\b|\bdeae|\bqae|uno[\s\-]?q|\bpoly\s?bu|\bmacro[\s\-]?prep", re.I)
HEPARIN_RE = re.compile(r"heparin", re.I)
HIC_RE = re.compile(r"phenyl|butyl|octyl|hydrophobic[\s\-]interaction|\bhic\b", re.I)
HAP_RE = re.compile(r"hydroxy[l]?apatite|\bcht\b", re.I)
DYE_RE = re.compile(r"blue[\s\-]?sepharose|cibacron|reactive[\s\-](red|blue|green)|\bdye\b|hitrap blue", re.I)
DESALT_RE = re.compile(r"desalt|pd[\s\-]?10|nap[\s\-]?(5|10|25)|sephadex\s*g[\s\-]?(10|15|25|50)|zeba|"
                       r"spin[\s\-]column|bio[\s\-]?gel\s*p[\s\-]?(2|4|6)|10\s?dg", re.I)
DIALYSIS_RE = re.compile(r"dialy", re.I)
ULTRAFILTRATION_RE = re.compile(r"amicon|centricon|centriprep|concentrat|ultrafiltr|vivaspin|centrifugal[\s\-]filter|"
                                r"microcon|spin[\s\-]?x|buffer[\s\-]exchange", re.I)
BUFFER_RES = [("Tris", re.compile(r"\btris\b|tris[\s\-]?(hcl|base|cl)", re.I)),
              ("HEPES", re.compile(r"hepes", re.I)),
              ("phosphate", re.compile(r"phosphate|\bpbs\b|nah2po4|na2hpo4|k2hpo4|kh2po4", re.I)),
              ("MOPS", re.compile(r"\bmops\b", re.I)),
              ("MES", re.compile(r"\bmes\b", re.I))]
PH_RE = re.compile(r"\bph\s*[:=~]?\s*(\d{1,2}(?:\.\d+)?)", re.I)
NACL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(m|mm)\s*nacl", re.I)
REDUCING_RES = [("DTT", re.compile(r"\bdtt\b|dithiothreitol", re.I)),
                ("BME", re.compile(r"mercaptoethanol|\bβ[\s\-]?me\b|\bb[\s\-]?me\b|\b2[\s\-]?me\b", re.I)),
                ("TCEP", re.compile(r"tcep", re.I))]


# Label extraction from protocol text, one function per target (regex based)
def elution_class(text):
    tags = text_tags(text)
    if tags:
        names = {"His": "IMAC"}
        return "+".join(sorted(names.get(t, t) for t in tags))
    for name, rx in [("heparin", HEPARIN_RE), ("ion exchange", IEX_RE), ("HIC", HIC_RE),
                     ("hydroxyapatite", HAP_RE), ("dye", DYE_RE), ("SEC", SEC_RE)]:
        if rx.search(text):
            return name
    return "other"


def desalting_class(text):
    for name, rx in [("SEC", SEC_RE), ("ion exchange", IEX_RE), ("desalting column", DESALT_RE),
                     ("dialysis", DIALYSIS_RE), ("ultrafiltration", ULTRAFILTRATION_RE)]:
        if rx.search(text):
            return name
    return "other"


def lysis_class(text):
    found = [(m.start(), name) for name, rx in BUFFER_RES for m in [rx.search(text)] if m]
    return min(found)[1] if found else "other"


def ph_value(text):
    values = [float(v) for v in PH_RE.findall(text) if 2 <= float(v) <= 12]
    return values[0] if values else None


def nacl_bin(text):
    m = NACL_RE.search(text)
    if not m:
        return "none"
    mm = float(m.group(1)) * (1000 if m.group(2).lower() == "m" else 1)
    return "<100" if mm < 100 else "100-299" if mm < 300 else ">=300"


def reducing_agent(text):
    found = [name for name, rx in REDUCING_RES if rx.search(text)]
    return "+".join(found) if found else "none"


CLASSIFIERS = {"lysis": lysis_class, "elution": elution_class, "desalting": desalting_class}
FIELDS = {"pH": ph_value, "NaCl": nacl_bin, "reducing": reducing_agent}


def add_labels(df, step):
    df = df.copy()
    df["cls"] = df["text"].map(CLASSIFIERS[step])
    for name, fn in FIELDS.items():
        df[name] = df["text"].map(fn)
    return df


def field_match(field, a, b):
    return abs(a - b) <= 0.5 if field == "pH" else a == b

def query_truth(test_df):
    queries = []
    for _, rows in test_df.groupby("seq_group", sort=False):
        truth = {"cls": set(rows["cls"]) - {"other"}}
        for field in FIELDS:
            truth[field] = [v for v in rows[field] if pd.notna(v)]
        queries.append((rows.index[0], truth))
    return queries


# Hit@k and predicted class for a retrieval method's ranking of training records
def score_ranking(scores, queries, train_df):
    train_cls = train_df["cls"].to_numpy()
    train_fields = {f: train_df[f].to_numpy() for f in FIELDS}
    out = []
    for row, (_, truth) in zip(scores, queries):
        ranked = np.argsort(-row, kind="stable")
        rec = {}
        if truth["cls"]:
            top = train_cls[ranked[:max(K_LIST)]]
            for k in K_LIST:
                rec[f"class Hit@{k}"] = float(np.isin(top[:k], list(truth["cls"])).any())
            rec["pred_cls"] = train_cls[ranked[0]]
        for field in FIELDS:
            if not truth[field]:
                continue
            first = next((v for v in train_fields[field][ranked] if pd.notna(v)), None)
            rec[f"{field}@1"] = float(first is not None and any(field_match(field, first, t) for t in truth[field]))
        out.append(rec)
    return out


# Baseline: always predict the most common class
def score_majority(queries, train_df):
    top_cls = train_df.loc[train_df["cls"] != "other", "cls"].mode()[0]
    top = {f: train_df[f].dropna().mode()[0] for f in FIELDS}
    out = []
    for _, truth in queries:
        rec = {}
        if truth["cls"]:
            for k in K_LIST:
                rec[f"class Hit@{k}"] = float(top_cls in truth["cls"])
            rec["pred_cls"] = top_cls
        for field in FIELDS:
            if truth[field]:
                rec[f"{field}@1"] = float(any(field_match(field, top[field], v) for v in truth[field]))
        out.append(rec)
    return out


def score_random(rng, shape, queries, train_df, n_runs=10):
    runs = [score_ranking(rng.random(shape), queries, train_df) for _ in range(n_runs)]
    return [{k: (runs[0][i][k] if k == "pred_cls" else float(np.mean([r[i][k] for r in runs])))
             for k in runs[0][i]} for i in range(len(queries))]


def clip_scores(model, seq_emb_queries, text_emb_train, device):
    model.eval()
    with torch.no_grad():
        z_seq, z_text = model(torch.tensor(seq_emb_queries).float().to(device),
                              torch.tensor(text_emb_train).float().to(device))
        return (z_seq @ z_text.T).cpu().numpy()


def cosine(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T

def load_hits(path):
    cols = ["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue", "bits"]
    hits = pd.read_csv(path, sep="\t", names=cols, dtype={"query": str, "target": str})
    return hits[hits["query"] != hits["target"]]


# Cluster proteins connected by >=30% identity MMseqs2 hits
def homology_components(hits, min_ident=0.3, min_qcov=0.5):
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edges = hits[(hits["fident"] >= min_ident) & (hits["qcov"] >= min_qcov)]
    for a, b in zip(edges["query"], edges["target"]):
        parent[find(a)] = find(b)
    return {u: find(u) for u in list(parent)}


# Highest identity of each test protein to any training protein
def max_identity(hits, query_uids, train_uids, min_qcov=0.5):
    sub = hits[hits["query"].isin(set(query_uids)) & hits["target"].isin(set(train_uids))
               & (hits["qcov"] >= min_qcov)]
    best = sub.groupby("query")["fident"].max() * 100
    return np.array([best.get(u, 0.0) for u in query_uids])


def identity_band(pid):
    return BANDS[0] if pid < 30 else BANDS[1] if pid < 50 else BANDS[2]


# Hold out whole clusters, so every test protein is <30% identical to training
def homology_split(df, components, seed, test_size=0.2):
    groups = pd.factorize(df["uniprot_id"].map(components).fillna(df["uniprot_id"]))[0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(splitter.split(df, groups=groups))
    te = te[~df["pmid"].iloc[te].isin(set(df["pmid"].iloc[tr])).to_numpy()]
    return tr, te, groups


def subsample_groups(idx, groups, frac, rng):
    if frac >= 1:
        return idx
    g = np.unique(groups[idx])
    keep = rng.choice(g, size=max(1, int(round(frac * len(g)))), replace=False)
    return idx[np.isin(groups[idx], keep)]


def mmseqs_scores(hits, query_uids, train_df, fallback):
    scores = 1e-3 * fallback
    cols = train_df.groupby("uniprot_id").indices
    rows = pd.Series(range(len(query_uids))).groupby(np.asarray(query_uids)).indices
    sub = hits[hits["query"].isin(list(rows)) & hits["target"].isin(list(cols))]
    for (q, t), b in sub.groupby(["query", "target"])["bits"].max().items():
        scores[np.ix_(rows[q], cols[t])] += b
    n_no_hit = len(set(query_uids) - set(sub["query"]))
    return scores, n_no_hit


# Logistic regression on ProtT5 embeddings -> class
def supervised_scores(train_seq, train_cls, q_seq, fallback, balanced=True):
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    keep = train_cls != "other"
    clf = LogisticRegression(max_iter=3000, class_weight="balanced" if balanced else None)
    clf.fit(unit(train_seq[keep]), train_cls[keep])
    proba = clf.predict_proba(unit(q_seq))
    col = np.array([list(clf.classes_).index(c) if c in clf.classes_ else -1 for c in train_cls])
    proto_p = np.where(col >= 0, proba[:, np.maximum(col, 0)], 0.0)
    return proto_p + 1e-3 * fallback

# Accuracy / macro-F1 per method, step and identity band
def summarize(q):
    q = q.copy()
    q["true_cls"] = q["true_cls"].fillna("")
    q = pd.concat([q, q.assign(band="all")], ignore_index=True)
    metrics = [c for c in q.columns if "@" in c]
    keys = ["step", "split", "fraction", "method", "band", "seed"]
    rows = []
    for key, g in q.groupby(keys):
        rec = dict(zip(keys, key))
        for m in metrics:
            v = g[m].dropna()
            if len(v):
                rows.append({**rec, "metric": m, "value": 100 * v.mean(), "n": len(v)})
        c = g[g["true_cls"] != ""]
        if len(c):
            truth = c["true_cls"].str.split("|")
            y_pred = c["pred_cls"].astype(str).to_numpy()
            y_true = [p if p in t else t[0] for p, t in zip(y_pred, truth)]
            f1 = f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)
            rows.append({**rec, "metric": "macro-F1", "value": 100 * f1, "n": len(c)})
    runs = pd.DataFrame(rows)
    summary = (runs.groupby(["step", "split", "fraction", "method", "band", "metric"])
               .agg(mean=("value", "mean"), std=("value", "std"), n=("n", "mean")).reset_index())
    return runs, summary


def write_table(summary, path, fraction=1.0):
    s = summary[(summary["fraction"] == fraction)]
    methods = [m for m in REFERENCE + METHOD_ORDER if m in set(s["method"])]
    lines = []
    for metric in ["class Hit@1", "macro-F1", "class Hit@5"]:
        lines += [f"\n### {metric} (% , mean ± sd over seeds)\n",
                  "| stage | band | n | " + " | ".join(LABELS[m] for m in methods) + " |",
                  "|---|---|---|" + "---|" * len(methods)]
        for step in STEPS:
            for band in BANDS + ["all"]:
                d = s[(s["step"] == step) & (s["band"] == band) & (s["metric"] == metric)].set_index("method")
                if d.empty:
                    continue
                cells = [f"{d.at[m, 'mean']:.1f} ± {d.at[m, 'std']:.1f}" if m in d.index else "–" for m in methods]
                lines.append(f"| {step} | {band} | {d['n'].iloc[0]:.0f} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def make_figures(outdir, fraction=1.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    s = pd.read_csv(outdir / "benchmark_summary.csv")
    ink, ink2, grid = "#0b0b0b", "#52514e", "#e6e5e0"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.titlecolor": ink, "figure.facecolor": "white"})
    methods = [m for m in METHOD_ORDER if m in set(s["method"])]
    bands = BANDS + ["all"]
    ref_style = {"majority": "--", "random": ":"}
    split = s["split"].iloc[0]

    def legend(fig, ncol):
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in methods]
        handles += [Line2D([], [], color=ink2, ls=ref_style[r], lw=1.2) for r in REFERENCE]
        fig.legend(handles, [LABELS[m] for m in methods + REFERENCE], loc="lower center", ncol=ncol, frameon=False)

    for metric, fname in [("class Hit@1", "hit1_by_band.png"), ("macro-F1", "macroF1_by_band.png"),
                          ("class Hit@5", "hit5_by_band.png")]:
        fig, axes = plt.subplots(1, len(STEPS), figsize=(4.4 * len(STEPS), 4.2), sharey=True)
        for ax, step in zip(axes, STEPS):
            d = s[(s["step"] == step) & (s["fraction"] == fraction) & (s["metric"] == metric)]
            x = np.arange(len(bands))
            w = 0.82 / len(methods)
            for i, m in enumerate(methods):
                dm = d[d["method"] == m].set_index("band").reindex(bands)
                ax.bar(x - 0.41 + w * (i + 0.5), dm["mean"], w * 0.88, color=COLORS[m],
                       yerr=dm["std"], error_kw={"elinewidth": 1, "ecolor": ink2, "capsize": 0})
            for ref in REFERENCE:
                dr = d[d["method"] == ref].set_index("band").reindex(bands)
                for xi, v in zip(x, dr["mean"]):
                    if pd.notna(v):
                        ax.hlines(v, xi - 0.43, xi + 0.43, colors=ink2, linestyles=ref_style[ref], lw=1.2)
            n = d[d["method"] == methods[0]].set_index("band").reindex(bands)["n"].fillna(0)
            ax.set_xticks(x, [f"{b}\nn={v:.0f}" for b, v in zip(bands, n)])
            ax.axvline(len(BANDS) - 0.5, color=grid, lw=1)
            ax.set_title(step.capitalize(), loc="left", fontweight="bold")
            ax.yaxis.grid(True, color=grid, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_ylim(0, 100)
        axes[0].set_ylabel(f"{metric} (%)")
        axes[0].set_xlabel("max identity of test protein to training set", loc="left")
        fig.suptitle(f"{metric} by sequence identity to training ({split} split, mean ± sd over seeds)",
                     x=0.01, ha="left", fontsize=11)
        legend(fig, ncol=4)
        fig.tight_layout(rect=[0, 0.12, 1, 0.95])
        fig.savefig(outdir / fname, dpi=200)
        plt.close(fig)

    if s["fraction"].nunique() < 2:
        return
    for metric, fname in [("macro-F1", "learning_curve_macroF1.png"), ("class Hit@1", "learning_curve_hit1.png")]:
        fig, axes = plt.subplots(2, len(STEPS), figsize=(4.4 * len(STEPS), 7), sharex=True, sharey=True)
        for r, band in enumerate([BANDS[0], "all"]):
            for c, step in enumerate(STEPS):
                ax = axes[r, c]
                d = s[(s["step"] == step) & (s["band"] == band) & (s["metric"] == metric)]
                for m in methods + REFERENCE:
                    dm = d[d["method"] == m].sort_values("fraction")
                    xs = dm["fraction"] * 100
                    if m in REFERENCE:
                        ax.plot(xs, dm["mean"], color=ink2, ls=ref_style[m], lw=1.2)
                        continue
                    ax.plot(xs, dm["mean"], color=COLORS[m], lw=2, marker="o", ms=5)
                    ax.fill_between(xs, dm["mean"] - dm["std"], dm["mean"] + dm["std"], color=COLORS[m], alpha=0.12, lw=0)
                ax.set_title(f"{step.capitalize()} · {'identity <30%' if band != 'all' else 'all test proteins'}",
                             loc="left", fontweight="bold", fontsize=10)
                ax.yaxis.grid(True, color=grid, lw=0.8)
                ax.set_axisbelow(True)
                ax.set_xticks([25, 50, 75, 100])
            axes[r, 0].set_ylabel(f"{metric} (%)")
        for ax in axes[-1]:
            ax.set_xlabel("% of training data")
        fig.suptitle(f"Learning curve, {metric}: flat = method limit, still rising at 100% = more data would help",
                     x=0.01, ha="left", fontsize=11)
        legend(fig, ncol=4)
        fig.tight_layout(rect=[0, 0.08, 1, 0.95])
        fig.savefig(outdir / fname, dpi=200)
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--mmseqs-dir", type=Path, default=PROCESSED_DIR / "mmseqs")
    parser.add_argument("--outdir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--split", choices=["paper", "homology"], default="paper")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--fractions", type=float, nargs="+", default=[1.0],
                        help="training-set fractions for the learning curve, e.g. 0.25 0.5 0.75 1.0")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=1000)
    parser.add_argument("--plot-only", action="store_true", help="only redraw figures from benchmark_queries.csv")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        make_figures(args.outdir)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hits = load_hits(args.mmseqs_dir / "allvsall.m8")
    components = homology_components(hits)
    out = []

    for step in STEPS:
        df, seq_emb, text_emb = load_step_data(step, args.processed_dir / "records_trusted.csv",
                                               args.processed_dir / "sequence_space.h5",
                                               args.processed_dir / "text_space_records.pkl", args.max_len)
        df = add_labels(df, step)
        paper_groups = split_groups(df)
        print(f"\n{'=' * 70}\n{step.upper()}: {len(df)} records | classes {df['cls'].value_counts().head(8).to_dict()}")

        for seed in range(args.seeds):
            if args.split == "paper":
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                tr, te = next(splitter.split(df, groups=paper_groups))
                groups = paper_groups
            else:
                tr, te, groups = homology_split(df, components, seed)

            test_df = df.iloc[te].reset_index(drop=True)
            queries = query_truth(test_df)
            q_rows = [r for r, _ in queries]
            q_seq = seq_emb[te][q_rows]
            q_uids = test_df["uniprot_id"].to_numpy()[q_rows]

            max_id = max_identity(hits, q_uids, set(df["uniprot_id"].iloc[tr]))
            bands = [identity_band(x) for x in max_id]
            print(f"  seed {seed}: {len(tr)} train / {len(queries)} test proteins | bands "
                  f"{pd.Series(bands).value_counts().reindex(BANDS).fillna(0).astype(int).to_dict()}")

            rng = np.random.default_rng(seed)
            for frac in args.fractions:
                tr_f = subsample_groups(tr, groups, frac, rng)
                train_df = df.iloc[tr_f].reset_index(drop=True)
                cos = cosine(q_seq, seq_emb[tr_f])

                results = {"majority": score_majority(queries, train_df),
                           "random": score_random(rng, cos.shape, queries, train_df),
                           "nearest_seq": score_ranking(cos, queries, train_df)}
                mm, n_no_hit = mmseqs_scores(hits, q_uids, train_df, cos)
                results["mmseqs_nn"] = score_ranking(mm, queries, train_df)
                for name, balanced in [("supervised", True), ("supervised_unbalanced", False)]:
                    results[name] = score_ranking(supervised_scores(seq_emb[tr_f], train_df["cls"].to_numpy(),
                                                                    q_seq, cos, balanced), queries, train_df)

                epochs = int(round(args.epochs / frac))
                for name, multi in [("clip_single", False), ("clip_multi", True)]:
                    model = train_model(seq_emb[tr_f], text_emb[tr_f], train_df["seq_group"].to_numpy(),
                                        train_df["text_group"].to_numpy(), device, epochs, args.batch_size,
                                        seed, multi_positive=multi)
                    results[name] = score_ranking(clip_scores(model, q_seq, text_emb[tr_f], device),
                                                  queries, train_df)

                for method, recs in results.items():
                    for i, rec in enumerate(recs):
                        out.append({"step": step, "split": args.split, "seed": seed, "fraction": frac,
                                    "method": method, "query_uid": q_uids[i], "max_identity": max_id[i],
                                    "band": bands[i], "true_cls": "|".join(sorted(queries[i][1]["cls"])), **rec})
                hit1 = {m: 100 * np.nanmean([r.get("class Hit@1", np.nan) for r in v]) for m, v in results.items()}
                print(f"    frac {frac:.2f}: " + " | ".join(f"{m} {v:.1f}" for m, v in hit1.items())
                      + f"  (class Hit@1; {n_no_hit} queries had no MMseqs2 hit)")

    q = pd.DataFrame(out)
    q.to_csv(args.outdir / "benchmark_queries.csv", index=False)
    runs, summary = summarize(q)
    runs.to_csv(args.outdir / "benchmark_runs.csv", index=False)
    summary.to_csv(args.outdir / "benchmark_summary.csv", index=False)
    write_table(summary, args.outdir / "benchmark_table.md")
    make_figures(args.outdir)
    print(f"\nWrote {args.outdir}/benchmark_queries.csv, benchmark_runs.csv, benchmark_summary.csv, "
          f"benchmark_table.md and figures")


if __name__ == "__main__":
    main()
