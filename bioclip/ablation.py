# Ablation: which inputs (tag, host, ProtT5, biophysical features) beat the baseline on both
# accuracy and macro-F1. See docs/ABLATION_PLAN.md.
# Usage: python bioclip/ablation.py --split {paper,homology} --outdir results/ablation/<split>

import argparse
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401,E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as bm  # noqa: E402
from benchmark import (BANDS, desalting_class, elution_class, homology_components, homology_split,  # noqa: E402
                       identity_band, load_hits, lysis_class, max_identity, mmseqs_scores, nacl_bin, ph_value,
                       reducing_agent)
from build_dataset import assign_tag, plasmid_tags  # noqa: E402
from Bio_Clip_Training import PROCESSED_DIR, load_step_data, split_groups  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results" / "ablation"
REPORT_BANDS = [BANDS[0], "all"]

ANION_RE = re.compile(
    r"\banion|\b(q|qae|deae)[\s\-]?(sepharose|ff|hp|xl|cellulose|sephacel|sephadex|trisacryl|toyopearl|650|column)\b"
    r"|mono[\s\-]?q\b|resource[\s\-]?q\b|source[\s\-]?\d*\s?q\b|hi[\s\-]?trap[\s\-]?(q|deae)\b|\bq[\s\-]?hi[\s\-]?trap"
    r"|hi[\s\-]?prep.{0,12}\b(q|deae)\b|\bdeae|\bqae\b|\bde[\s\-]?5[23]\b|uno[\s\-]?q\b|capto[\s\-]?(q|deae)\b"
    r"|poros[\s\-]?(\d+[\s\-]?)?(hq|xq|qe|pi|q)\b|\b\d+[\s\-]?hq\b|super[\s\-]?q\b|high[\s\-]?q\b|\btmae\b"
    r"|trimethylaminoethyl", re.I)
CATION_RE = re.compile(
    r"\bcation|\b(sp|cm)[\s\-]?(sepharose|ff|hp|xl|cellulose|sephadex|trisacryl|toyopearl|650|column|52)\b"
    r"|\bs[\s\-]sepharose|mono[\s\-]?s\b|resource[\s\-]?s\b|source[\s\-]?\d*\s?s\b|hi[\s\-]?trap[\s\-]?(sp|cm|s)\b"
    r"|\b(sp|cm)[\s\-]?hi[\s\-]?trap|hi[\s\-]?prep.{0,12}\b(sp|cm)\b|uno[\s\-]?s\b|capto[\s\-]?(s|sp)\b"
    r"|poros[\s\-]?(\d+[\s\-]?)?(hs|xs|s)\b|\b\d+[\s\-]?hs\b|high[\s\-]?s\b"
    r"|\bso3|phosphocellulose", re.I)
DETERGENT_RES = [
    ("Triton", re.compile(r"triton", re.I)),
    ("DDM", re.compile(r"\bddm\b|dodecyl[\s\-]?(β|beta|b|α|alpha)?[\s\-]?d?[\s\-]?maltosid|lauryl[\s\-]?maltosid", re.I)),
    ("Tween", re.compile(r"tween", re.I)),
    ("NP-40", re.compile(r"\bnp[\s\-]?40\b|nonidet|igepal", re.I)),
    ("CHAPS", re.compile(r"\bchaps(o)?\b", re.I)),
    ("LMNG", re.compile(r"\blmng\b|lauryl[\s\-]?maltose[\s\-]?neopentyl", re.I)),
    ("SDS", re.compile(r"\bsds\b(?![\s\-]?page)|sodium[\s\-]dodecyl[\s\-]sulfate|sodium[\s\-]lauryl[\s\-]sulfate", re.I)),
    ("deoxycholate", re.compile(r"deoxychol", re.I)),
    ("octylglucoside", re.compile(r"octyl[\s\-]?(β|beta|b)?[\s\-]?d?[\s\-]?gluco|\b(β|beta|b)[\s\-]?og\b", re.I)),
    ("other detergent", re.compile(r"digitonin|\bldao\b|lauryldimethylamine|fos[\s\-]?choline|\bcymal|\budm\b"
                                   r"|decyl[\s\-]?(β|beta|b)?[\s\-]?d?[\s\-]?maltosid|\bbrij|(?<!deoxy)cholate"
                                   r"|\bc12e[89]\b|zwittergent|sarkosyl|sarcosyl|lauroyl[\s\-]?sarcosin", re.I)),
]


def _txt(x):
    return "" if pd.isna(x) else str(x)


def _one(cls):
    return "" if cls == "other" else cls


# Target labels that aren't already in benchmark.py
def iex_label(elution, desalting):
    text = f"{_txt(elution)} ; {_txt(desalting)}"
    return "|".join(name for name, rx in [("anion", ANION_RE), ("cation", CATION_RE)] if rx.search(text))


def ph_bin(text):
    v = ph_value(text)
    return "" if v is None else "<7" if v < 7 else "7-7.9" if v < 8 else ">=8"


def detergent_label(text):
    found = sorted({name for name, rx in DETERGENT_RES if rx.search(text)})
    return "|".join(found) if found else "none"


TARGETS = {
    "elution_class": ("elution", lambda r: _one(elution_class(r["text"]))),
    "lysis_buffer": ("lysis", lambda r: _one(lysis_class(r["text"]))),
    "desalting_method": ("desalting", lambda r: _one(desalting_class(r["text"]))),
    "iex_type": ("elution", lambda r: iex_label(r["elution"], r["desalting"])),
    "reducing_agent": ("lysis", lambda r: "|".join(sorted(reducing_agent(r["text"]).split("+")))),
    "nacl_bin": ("lysis", lambda r: nacl_bin(r["text"])),
    "ph_bin": ("lysis", lambda r: ph_bin(r["text"])),
    "lysis_detergent": ("lysis", lambda r: detergent_label(r["text"])),
}

HOSTS = ["E. coli", "insect", "yeast", "mammalian", "cell-free", "other", "unknown"]
HOST_RES = [
    ("E. coli", re.compile(r"escherichia|e\.\s?coli|\bbl[\s\-]?21|de3|rosetta|\bdh5|origami|shuffle|\bc4[13]\b|c4[13]\s?\("
                           r"|jm10[19]|bw25113|xl[\s\-]?1|top[\s\-]?10|\bm15\b|b834|lemo21|arctic|mc1061|t7[\s\-]express"
                           r"|\bk[\s\-]?12\b|hms174|tuner|w3110|mg1655|codonplus", re.I)),
    ("insect", re.compile(r"spodoptera|\bsf[\s\-]?(9|21)\b|high[\s\-]?five|trichoplusia|\bhi5\b|drosophila|insect|baculo",
                          re.I)),
    ("yeast", re.compile(r"saccharomyces|pichia|komagataella|schizosaccharomyces|kluyveromyces|yarrowia|yeast|cerevisiae"
                         r"|pastoris", re.I)),
    ("mammalian", re.compile(r"homo sapiens|\bhek|\b293|\bcho\b|cricetulus|\bcos[\s\-]?\d|hela|mus musculus|chlorocebus"
                             r"|cercopithecus|\bbhk|mdck|canis|expi|freestyle|jurkat|hamster|mammalian|rattus|3t3|c2c12"
                             r"|sk[\s\-]?mel", re.I)),
    ("cell-free", re.compile(r"cell[\s\-]?free|in vitro (transcription|translation)|wheat germ|reticulocyte", re.I)),
]


# Tag a user knows before purifying: construct name and plasmid only, never the protocol text
def tag_input(enzyme_name, plasmid):
    name, plasmid = _txt(enzyme_name), _txt(plasmid)
    tag = assign_tag("", "", "", name, plasmid)["tag"]
    if tag == "unknown" and "His?" in plasmid_tags(plasmid):
        tag = "His?"
    return tag


# Normalise the expression host to E. coli / insect / yeast / mammalian / cell-free / other
def host_input(host):
    host = _txt(host).strip()
    if not host:
        return "unknown"
    return next((name for name, rx in HOST_RES if rx.search(host)), "other")


BIOPHYS = ["pI", "mw_kda", "gravy", "instability", "aromaticity", "cys_count", "cys_frac", "his_frac", "charge_pH7_5",
           "length", "tm_segments"]
BIOPHYS_EXTRA = ["disorder_frac", "tmhmm_helices"]
LOG_FEATURES = {"mw_kda", "length", "cys_count", "tm_segments", "tmhmm_helices"}


# Biophysical features from the sequence (Biopython ProtParam + Kyte-Doolittle TM segments)
def biophys_row(seq):
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    from Bio.SeqUtils.ProtParamData import kd
    s = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq.upper().replace("U", "C").replace("O", "K"))
    pa = ProteinAnalysis(s)
    hyd = np.array([kd[a] for a in s])
    win = np.convolve(hyd, np.ones(19) / 19, mode="valid") if len(s) >= 19 else np.zeros(0)
    above = win > 1.6
    return {"pI": pa.isoelectric_point(), "mw_kda": pa.molecular_weight() / 1000, "gravy": pa.gravy(),
            "instability": pa.instability_index(), "aromaticity": pa.aromaticity(), "cys_count": s.count("C"),
            "cys_frac": s.count("C") / len(s), "his_frac": s.count("H") / len(s), "charge_pH7_5": pa.charge_at_pH(7.5),
            "length": len(seq), "tm_windows": int(above.sum()),
            "tm_segments": int(above[:1].sum() + (above[1:] & ~above[:-1]).sum())}


def load_biophys(processed_dir, extra=False):
    path = processed_dir / "biophys_features.csv"
    rec = pd.read_csv(processed_dir / "records_trusted.csv", usecols=["uniprot_id", "sequence"], dtype=str)
    rec = rec.drop_duplicates("uniprot_id")
    cache = pd.read_csv(path, dtype={"uniprot_id": str}) if path.exists() else pd.DataFrame(columns=["uniprot_id"])
    todo = rec[~rec["uniprot_id"].isin(set(cache["uniprot_id"]))]
    if len(todo):
        try:
            import Bio  # noqa: F401
        except ImportError:
            sys.exit(f"{len(todo)} proteins have no biophysical features in {path} and Biopython is missing: "
                     f"pip install biopython (or copy biophys_features.csv over)")
        print(f"computing biophysical features for {len(todo)} proteins -> {path}")
        new = pd.DataFrame([{"uniprot_id": u, "sequence": s, **biophys_row(s)}
                            for u, s in zip(todo["uniprot_id"], todo["sequence"])])
        cache = pd.concat([cache, new], ignore_index=True)
        cache.to_csv(path, index=False)
    if extra:
        cache = add_extra_biophys(cache, path, processed_dir)
    cols = BIOPHYS + ([c for c in BIOPHYS_EXTRA if c in cache.columns] if extra else [])
    return cache.set_index("uniprot_id"), cols


def add_extra_biophys(cache, path, processed_dir):
    changed = False
    if "disorder_frac" not in cache.columns or cache["disorder_frac"].isna().any():
        try:
            import metapredict as meta
            todo = cache["disorder_frac"].isna() if "disorder_frac" in cache.columns else pd.Series(True, cache.index)
            print(f"metapredict disorder for {int(todo.sum())} proteins")
            vals = cache.get("disorder_frac", pd.Series(np.nan, cache.index)).copy()
            for i in cache.index[todo]:
                vals[i] = float((np.asarray(meta.predict_disorder(cache.at[i, "sequence"])) > 0.5).mean())
            cache["disorder_frac"] = vals
            changed = True
        except ImportError:
            print("metapredict not installed (pip install metapredict); disorder fraction skipped")
    topo = processed_dir / "deeptmhmm" / "predicted_topologies.3line"
    if topo.exists():
        lines = topo.read_text().splitlines()
        helices = {}
        for head, _, top in zip(lines[0::3], lines[1::3], lines[2::3]):
            uid = head.lstrip(">").split("|")[0].strip()
            helices[uid] = len(re.findall(r"M+", top))
        cache["tmhmm_helices"] = cache["uniprot_id"].map(helices)
        print(f"DeepTMHMM helices for {cache['tmhmm_helices'].notna().sum()} proteins from {topo}")
        changed = True
    else:
        print(f"no DeepTMHMM output at {topo}; TM helices from DeepTMHMM skipped")
    if changed:
        cache.to_csv(path, index=False)
    return cache


def bio_matrix(cache, cols, uids):
    b = cache.reindex(uids)[cols].astype(float)
    b = b.fillna(b.median())
    for c in cols:
        if c in LOG_FEATURES:
            b[c] = np.log1p(b[c])
    return b.to_numpy()

LEVELS = {"L3": ("tag", "prott5"), "L4": ("tag", "biophys"), "L5": ("tag", "prott5", "biophys")}
FAMILIES = {"L3": ["lr", "hgb", "knn"], "L4": ["lr", "hgb"], "L5": ["lr", "hgb", "knn"]}
FULL_GRID = {
    "tau": [round(t, 1) for t in np.arange(0, 1.01, 0.1)],
    "C": [0.01, 0.1, 1, 10],
    "hgb": [{"max_depth": d, "learning_rate": lr, "l2_regularization": l2}
            for d in (3, 5) for lr in (0.05, 0.1) for l2 in (1e-3, 1.0)],
    "hgb_iters": [200, 400],
    "knn_k": [5, 10, 25, 50], "knn_alpha": [0.5, 1, 2, 5], "knn_weights": ["uniform", "similarity"],
    "knn_nb": ["prott5", "mmseqs"],
    "margin": [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0],
    "pI_cut": [round(c, 1) for c in np.arange(4.0, 11.01, 0.1)],
    "pca": 64, "inner_folds": 3,
}
SMOKE_GRID = {**FULL_GRID, "tau": [0.0, 0.5], "C": [0.1, 1],
              "hgb": [{"max_depth": 3, "learning_rate": 0.1, "l2_regularization": 1e-3}], "hgb_iters": [100, 200],
              "knn_k": [10, 25], "knn_alpha": [1, 2], "knn_weights": ["uniform", "similarity"],
              "margin": [0, 0.2]}


def acc_f1(pred, T, first):
    n, K = T.shape
    correct = T[np.arange(n), pred]
    yt = np.where(correct, pred, first)
    tp = np.bincount(pred[correct], minlength=K)
    true_c, pred_c = np.bincount(yt, minlength=K), np.bincount(pred, minlength=K)
    present = true_c > 0
    return correct.mean(), (2 * tp[present] / (true_c[present] + pred_c[present])).mean()


# Paired bootstrap of accuracy and macro-F1 over test proteins
def boot_acc_f1(pred, T, first, W):
    n, K = T.shape
    correct = T[np.arange(n), pred].astype(float)
    yt = np.where(correct > 0, pred, first)
    Oy, Op = np.eye(K)[yt], np.eye(K)[pred]
    with np.errstate(all="ignore"):
        tot = W.sum(1)
        acc = W @ correct / tot
        tp, true_c, pred_c = W @ (Op * correct[:, None]), W @ Oy, W @ Op
    present = true_c > 0
    f1 = np.where(present, 2 * tp / np.maximum(true_c + pred_c, 1e-12), 0).sum(1) / present.sum(1)
    assert np.isfinite(acc).all() and np.isfinite(f1).all()
    return acc, f1


# Best macro-F1 among settings that keep accuracy >= the baseline's
def select(cands, base_acc):
    ok = [c for c in cands if c["acc"] >= base_acc - 1e-9]
    return (max(ok, key=lambda c: (c["f1"], c["acc"])) if ok
            else max(cands, key=lambda c: (c["acc"], c["f1"])))


def softmax(a):
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


# Keep the baseline's prediction unless the model beats it by margin m
def override(adj, base, m):
    top = adj.argmax(1)
    if m <= 0:
        return top
    p = softmax(adj)
    r = np.arange(len(top))
    return np.where(p[r, top] - p[r, base] > m, top, base)


def _full(K, n, classes, P):
    out = np.full((n, K), -np.inf)
    out[:, classes] = np.log(np.clip(P, 1e-300, None))
    return out


# Candidate models: logistic regression, gradient boosting, kNN vote
def lr_logp(Xf, yf, Xe, C, K):
    from sklearn.linear_model import LogisticRegression
    cls = np.unique(yf)
    if len(cls) == 1:
        return _full(K, len(Xe), cls, np.ones((len(Xe), 1)))
    clf = LogisticRegression(C=C, max_iter=3000).fit(Xf, yf)
    return _full(K, len(Xe), clf.classes_, clf.predict_proba(Xe))


def hgb_logps(Xf, yf, Xe, params, iters, K, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    cls = np.unique(yf)
    if len(cls) == 1:
        return {it: _full(K, len(Xe), cls, np.ones((len(Xe), 1))) for it in iters}
    clf = HistGradientBoostingClassifier(max_iter=max(iters), early_stopping=False, random_state=seed, **params)
    clf.fit(Xf, yf)
    return {it: _full(K, len(Xe), clf.classes_, P) for it, P in enumerate(clf.staged_predict_proba(Xe), 1)
            if it in iters}


def knn_logps(S, yf, prior_q, K, ks, alphas, weightings):
    ne, nf = S.shape
    kmax = min(max(ks), nf)
    part = np.argpartition(-S, kmax - 1, axis=1)[:, :kmax]
    o = np.argsort(-np.take_along_axis(S, part, 1), axis=1, kind="stable")
    idx = np.take_along_axis(part, o, 1)
    s = np.take_along_axis(S, idx, 1)
    valid = np.isfinite(s)
    smax = np.where(valid[:, :1], s[:, :1], 1.0)
    labs = yf[idx]
    rows = np.repeat(np.arange(ne)[:, None], kmax, 1)
    out = {}
    for k in ks:
        kk = min(k, kmax)
        for wname in weightings:
            w = valid[:, :kk].astype(float)
            if wname == "similarity":
                w = w * np.clip(np.where(valid[:, :kk], s[:, :kk], 0) / np.maximum(smax, 1e-12), 0, 1)
            votes = np.zeros((ne, K))
            np.add.at(votes, (rows[:, :kk], labs[:, :kk]), w)
            for a in alphas:
                p = votes + a * prior_q
                p = p / p.sum(1, keepdims=True)
                with np.errstate(divide="ignore"):
                    out[(k, wname, a)] = np.log(p)
    return out


# Inputs and labels for one target, indexed by query protein
class Data:

    def __init__(self, ctx, target, tr, te):
        self.ctx = ctx
        self.uid, self.sg, self.tag, self.host = ctx["uid"], ctx["seq_group"], ctx["tag"], ctx["host"]
        self.emb, self.bio, self.cat, self.hits = ctx["emb"], ctx["bio"], ctx["cat"], ctx["hits"]
        lab = ctx["labels"][target]
        self.sets = [frozenset(s.split("|")) if s else frozenset() for s in lab]
        self.has = np.array([len(s) > 0 for s in self.sets])
        single = np.array([len(s) == 1 for s in self.sets])
        self.classes = sorted(set().union(*(self.sets[i] for i in np.concatenate([tr, te]))))
        self.code = {c: i for i, c in enumerate(self.classes)}
        self.K = len(self.classes)
        self.y = np.array([self.code.get(next(iter(s)), -1) if len(s) == 1 else -1 for s in self.sets])
        self.fit_ok = single & (self.y >= 0)

    def queries(self, idx):
        idx = np.asarray(idx)[self.has[idx]]
        key = pd.Series([f"{g}\t{t}\t{h}" for g, t, h in zip(self.sg[idx], self.tag[idx], self.host[idx])])
        q, uniq = pd.factorize(key)
        T = np.zeros((len(uniq), self.K), bool)
        for qi, i in zip(q, idx):
            for c in self.sets[i]:
                T[qi, self.code[c]] = True
        rep = idx[np.unique(q, return_index=True)[1]]
        return {"rep": rep, "T": T, "first": T.argmax(1), "n": len(rep)}

    def baselines(self, fit, rep):
        yf = self.y[fit]
        glob = np.bincount(yf, minlength=self.K).astype(float)
        by_tag, by_cell = {}, {}
        for i, c in zip(fit, yf):
            by_tag.setdefault(self.tag[i], np.zeros(self.K))[c] += 1
            by_cell.setdefault((self.tag[i], self.host[i]), np.zeros(self.K))[c] += 1
        g = int(glob.argmax())
        tags, hosts = self.tag[rep], self.host[rep]
        tag_known = np.array([t != "unknown" and t in by_tag for t in tags])
        L1 = np.array([int(by_tag[t].argmax()) if k else g for t, k in zip(tags, tag_known)])
        L1b = np.array([int(by_cell[(t, h)].argmax()) if (t, h) in by_cell and not (t == "unknown" and h == "unknown")
                        else l1 for t, h, l1 in zip(tags, hosts, L1)])
        prior = glob / glob.sum()
        prior_q = np.array([by_tag[t] / by_tag[t].sum() if k else prior for t, k in zip(tags, tag_known)])
        with np.errstate(divide="ignore"):
            log_prior = np.where(glob > 0, np.log(prior), 0.0)
        return {"L0": np.full(len(rep), g), "L1": L1, "L1b": L1b, "prior_q": prior_q, "log_prior": log_prior}

    def design(self, inputs, fit, rows_list, n_pca):
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        allrows = [fit] + list(rows_list)
        mats = [[] for _ in allrows]
        if "tag" in inputs:
            for m, r in zip(mats, allrows):
                m.append(self.cat[r])
        if "prott5" in inputs:
            pca = PCA(n_components=min(n_pca, len(fit) - 1), random_state=0).fit(self.emb[fit])
            sc = StandardScaler().fit(pca.transform(self.emb[fit]))
            for m, r in zip(mats, allrows):
                m.append(sc.transform(pca.transform(self.emb[r])))
        if "biophys" in inputs:
            sc = StandardScaler().fit(self.bio[fit])
            for m, r in zip(mats, allrows):
                m.append(sc.transform(self.bio[r]))
        return [np.hstack(m) for m in mats]

    def tag_mask(self, rep, fit):
        qt, ft = self.tag[rep], self.tag[fit]
        M = qt[:, None] == ft[None, :]
        M[(qt == "unknown") | ~np.isin(qt, np.unique(ft))] = True
        return M

    def neighbour_scores(self, fit, rep, nbs, restrict=True):
        cos = (self.emb[rep] @ self.emb[fit].T).astype(float)
        out = {}
        for nb in nbs:
            S = cos if nb == "prott5" else mmseqs_scores(self.hits, self.uid[rep],
                                                         pd.DataFrame({"uniprot_id": self.uid[fit]}), cos)[0]
            out[nb] = np.where(self.tag_mask(rep, fit), S, -np.inf) if restrict else S
        return out

    def family_logps(self, family, level, fit, rep, base, grid, seed, only=None):
        res = {}
        if family == "knn":
            S = self.neighbour_scores(fit, rep, grid["knn_nb"] if only is None else sorted({dict(k)["nb"] for k in only}))
            for nb, Snb in S.items():
                for (k, w, a), lp in knn_logps(Snb, self.y[fit], base["prior_q"], self.K, grid["knn_k"],
                                               grid["knn_alpha"], grid["knn_weights"]).items():
                    key = (("alpha", a), ("k", k), ("nb", nb), ("weights", w))
                    if only is None or key in only:
                        res[key] = lp
            return res
        Xf, Xe = self.design(LEVELS[level], fit, [rep], grid["pca"])
        if family == "lr":
            for C in grid["C"]:
                key = (("C", C),)
                if only is None or key in only:
                    res[key] = lr_logp(Xf, self.y[fit], Xe, C, self.K)
        else:
            for p in grid["hgb"]:
                keys = {it: tuple(sorted({**p, "max_iter": it}.items())) for it in grid["hgb_iters"]}
                iters = [it for it, key in keys.items() if only is None or key in only]
                if iters:
                    for it, lp in hgb_logps(Xf, self.y[fit], Xe, p, iters, self.K, seed).items():
                        res[keys[it]] = lp
        return res

def run_task(*args):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _run_task(*args)


# One (split, seed, target): fit every ladder level + references and predict the test set
def _run_task(ctx, split, seed, target, tr, te, groups, clip, grid):
    warnings.filterwarnings("ignore")
    from sklearn.model_selection import GroupKFold
    t0 = time.time()
    D = Data(ctx, target, tr, te)
    tr_fit = tr[D.fit_ok[tr]]
    Q = D.queries(te)
    if Q["n"] == 0 or len(tr_fit) == 0:
        return None
    max_id = max_identity(D.hits, D.uid[Q["rep"]], set(D.uid[tr]))
    band = np.array([identity_band(x) for x in max_id])
    test_base = D.baselines(tr_fit, Q["rep"])
    preds = {"L0": test_base["L0"], "L1": test_base["L1"], "L1b": test_base["L1b"]}
    selected, sweeps = [], []

    preds["L2"] = lr_logp(D.emb[tr_fit], D.y[tr_fit], D.emb[Q["rep"]], 1.0, D.K).argmax(1)

    tr_lab = tr[D.has[tr]]
    n_folds = min(grid["inner_folds"], len(np.unique(groups[tr_lab])))
    folds = []
    for a, b in GroupKFold(n_splits=n_folds).split(tr_lab, groups=groups[tr_lab]):
        fit = tr_lab[a][D.fit_ok[tr_lab[a]]]
        Qv = D.queries(tr_lab[b])
        if Qv["n"] and len(fit):
            folds.append((fit, Qv, D.baselines(fit, Qv["rep"])))
    Tv = np.vstack([f[1]["T"] for f in folds])
    firstv = np.concatenate([f[1]["first"] for f in folds])
    logprior_v = np.vstack([np.repeat(f[2]["log_prior"][None], f[1]["n"], 0) for f in folds])
    inner_acc = {b: acc_f1(np.concatenate([f[2][b] for f in folds]), Tv, firstv)[0] for b in ["L0", "L1"]}
    inner_base = "L1" if inner_acc["L1"] > inner_acc["L0"] else "L0"
    base_acc = inner_acc[inner_base]
    base_v = np.concatenate([f[2][inner_base] for f in folds])

    for level, families in FAMILIES.items():
        cands = []
        for family in families:
            per_fold = [D.family_logps(family, level, fit, Qv["rep"], bp, grid, seed) for fit, Qv, bp in folds]
            for key in per_fold[0]:
                LP = np.vstack([pf[key] for pf in per_fold])
                for tau in (grid["tau"] if family != "knn" else [0.0]):
                    adj = LP - tau * logprior_v
                    for m in grid["margin"]:
                        acc, f1 = acc_f1(override(adj, base_v, m), Tv, firstv)
                        cands.append({"family": family, "key": key, "tau": tau, "margin": m, "acc": acc, "f1": f1})
        picks = {"joint": select(cands, base_acc)}
        for family in families:
            picks[family] = select([c for c in cands if c["family"] == family and c["margin"] == 0], base_acc)

        logp_test = {}
        for family in families:
            keys = {c["key"] for c in picks.values() if c["family"] == family}
            if keys:
                for key, lp in D.family_logps(family, level, tr_fit, Q["rep"], test_base, grid, seed, keys).items():
                    logp_test[(family, key)] = lp
        tlp = test_base["log_prior"][None]
        for kind, c in picks.items():
            adj = logp_test[(c["family"], c["key"])] - c["tau"] * tlp
            name = level if kind == "joint" else f"{level}_{kind}"
            preds[name] = override(adj, test_base[inner_base], c["margin"])
            selected.append({"split": split, "seed": seed, "target": target, "method": name, "family": c["family"],
                             "params": json.dumps(dict(c["key"])), "tau": c["tau"], "margin": c["margin"],
                             "inner_acc": 100 * c["acc"], "inner_f1": 100 * c["f1"], "inner_base": inner_base,
                             "inner_base_acc": 100 * base_acc, "meets_constraint": c["acc"] >= base_acc - 1e-9})
        c = picks["joint"]
        LPt = logp_test[(c["family"], c["key"])]
        paths = [("tau", t, LPt - t * tlp, 0.0) for t in grid["tau"]]
        paths += [("margin", m, LPt - c["tau"] * tlp, m) for m in grid["margin"]]
        for sweep, value, adj, m in paths:
            pred = override(adj, test_base[inner_base], m)
            for b in REPORT_BANDS:
                sel = np.ones(Q["n"], bool) if b == "all" else band == b
                if sel.any():
                    acc, f1 = acc_f1(pred[sel], Q["T"][sel], Q["first"][sel])
                    sweeps.append({"split": split, "seed": seed, "target": target, "level": level, "sweep": sweep,
                                   "value": value, "band": b, "acc": 100 * acc, "f1": 100 * f1,
                                   "picked": (sweep == "tau" and value == c["tau"] and c["margin"] == 0)
                                   or (sweep == "margin" and value == c["margin"])})

    if target == "iex_type" and {"anion", "cation"} <= set(D.classes):
        Qtr = D.queries(tr)
        btr = D.baselines(tr_fit, Qtr["rep"])
        tr_base = max(acc_f1(btr[b], Qtr["T"], Qtr["first"])[0] for b in ["L0", "L1"])
        an, ca = D.code["anion"], D.code["cation"]
        pI_tr, pI_te = ctx["pI"][Qtr["rep"]], ctx["pI"][Q["rep"]]
        cands = []
        for cut in grid["pI_cut"]:
            acc, f1 = acc_f1(np.where(pI_tr > cut, ca, an), Qtr["T"], Qtr["first"])
            cands.append({"cut": cut, "acc": acc, "f1": f1})
        c = select(cands, tr_base)
        preds["rule_pI"] = np.where(pI_te > c["cut"], ca, an)
        selected.append({"split": split, "seed": seed, "target": target, "method": "rule_pI", "family": "rule",
                         "params": json.dumps({"cutoff": c["cut"]}), "tau": np.nan, "margin": np.nan,
                         "inner_acc": 100 * c["acc"], "inner_f1": 100 * c["f1"], "inner_base": "train",
                         "inner_base_acc": 100 * tr_base, "meets_constraint": c["acc"] >= tr_base - 1e-9})

    S = D.neighbour_scores(tr_fit, Q["rep"], ["prott5"], restrict=False)["prott5"]
    M = D.tag_mask(Q["rep"], tr_fit)
    preds["nearest_seq"] = D.y[tr_fit][S.argmax(1)]
    preds["nearest_seq_tag"] = D.y[tr_fit][np.where(M, S, -np.inf).argmax(1)]
    if clip is not None:
        row = {p: i for i, p in enumerate(te)}
        col = {p: i for i, p in enumerate(tr)}
        C = clip[np.ix_([row[p] for p in Q["rep"]], [col[p] for p in tr_fit])].astype(float)
        preds["clip_multi"] = D.y[tr_fit][C.argmax(1)]
        preds["clip_multi_tag"] = D.y[tr_fit][np.where(M, C, -np.inf).argmax(1)]

    truth = ["|".join(D.classes[k] for k in np.flatnonzero(t)) for t in Q["T"]]
    common = pd.DataFrame({"split": split, "seed": seed, "target": target, "query": np.arange(Q["n"]),
                           "uniprot_id": D.uid[Q["rep"]], "seq_group": D.sg[Q["rep"]],
                           "tag_input": D.tag[Q["rep"]], "host_input": D.host[Q["rep"]],
                           "max_identity": max_id, "band": band, "truth": truth})
    cls = np.array(D.classes, dtype=object)
    rows = [common.assign(method=m, pred=cls[p], correct=Q["T"][np.arange(Q["n"]), p]) for m, p in preds.items()]
    a = {m: 100 * acc_f1(p, Q["T"], Q["first"])[0] for m, p in preds.items()}
    f = {m: 100 * acc_f1(p, Q["T"], Q["first"])[1] for m, p in preds.items()}
    show = [m for m in ["L0", "L1", "L2", "L3", "L4", "L5", "rule_pI", "clip_multi_tag"] if m in preds]
    print(f"  [{split} seed {seed}] {target:16s} {Q['n']:4d} test queries | acc/F1 "
          + " | ".join(f"{m} {a[m]:.1f}/{f[m]:.1f}" for m in show) + f"  ({time.time() - t0:.0f}s)", flush=True)
    info = {"split": split, "seed": seed, "target": target, "step": ctx["step"], "n_train_records": len(tr_fit),
            "n_test_queries": Q["n"], "n_test_proteins": len(np.unique(D.sg[Q["rep"]])), "n_classes": D.K,
            "classes": "|".join(D.classes), "train_tag_coverage": float(np.mean(D.tag[tr_fit] != "unknown")),
            "test_tag_coverage": float(np.mean(D.tag[Q["rep"]] != "unknown")),
            "test_host_coverage": float(np.mean(D.host[Q["rep"]] != "unknown")),
            "inner_L0_acc": 100 * inner_acc["L0"], "inner_L1_acc": 100 * inner_acc["L1"],
            "seconds": round(time.time() - t0, 1)}
    return {"queries": pd.concat(rows, ignore_index=True), "selected": selected, "sweeps": sweeps, "info": info}

LADDER = ["L0", "L1", "L1b", "L2", "L3", "L4", "L5", "rule_pI", "nearest_seq_tag", "clip_multi_tag"]
CANDIDATES = ["L1b", "L2", "L3", "L4", "L5", "L3_lr", "L3_hgb", "L3_knn", "L4_lr", "L4_hgb", "L5_lr", "L5_hgb",
              "L5_knn", "rule_pI"]
METHOD_ORDER = ["L0", "L1", "L1b", "L2", "L3", "L3_lr", "L3_hgb", "L3_knn", "L4", "L4_lr", "L4_hgb", "L5", "L5_lr",
                "L5_hgb", "L5_knn", "rule_pI", "nearest_seq", "nearest_seq_tag", "clip_multi", "clip_multi_tag"]
LABELS = {"L0": "L0 majority", "L1": "L1 tag majority", "L1b": "L1b tag+host majority", "L2": "L2 ProtT5 LR",
          "L3": "L3 tag+host+ProtT5", "L4": "L4 tag+host+biophys", "L5": "L5 tag+host+ProtT5+biophys",
          "rule_pI": "pI rule", "nearest_seq": "ProtT5 NN", "nearest_seq_tag": "ProtT5 NN, same tag",
          "clip_multi": "CLIP", "clip_multi_tag": "CLIP, same tag"}
for _lvl in ["L3", "L4", "L5"]:
    LABELS.update({f"{_lvl}_lr": f"{_lvl} LR", f"{_lvl}_hgb": f"{_lvl} HGB", f"{_lvl}_knn": f"{_lvl} kNN"})
SHORT = {"L0": "L0", "L1": "L1", "L1b": "L1b", "L2": "L2", "L3": "L3", "L4": "L4", "L5": "L5", "rule_pI": "pI rule",
         "nearest_seq_tag": "NN·tag", "clip_multi_tag": "CLIP·tag"}
GRAY = {"L0": "#8a8984", "L1": "#52514e", "L1b": "#b3b2ac"}
COLORS = {"L2": bm.COLORS["supervised_unbalanced"], "L3": "#6250d6", "L4": "#008300", "L5": "#e34948",
          "rule_pI": "#eda100", "nearest_seq": bm.COLORS["nearest_seq"], "nearest_seq_tag": bm.COLORS["nearest_seq"],
          "clip_multi": bm.COLORS["clip_multi"], "clip_multi_tag": bm.COLORS["clip_multi"], **GRAY}
for _lvl in ["L3", "L4", "L5"]:
    for _f in ["lr", "hgb", "knn"]:
        COLORS[f"{_lvl}_{_f}"] = COLORS[_lvl]
MARKERS = {"L0": "s", "L1": "D", "L1b": "^", "L2": "o", "L3": "o", "L4": "o", "L5": "o", "rule_pI": "P",
           "nearest_seq_tag": "v", "clip_multi_tag": "X"}


def _band_rows(q, band):
    return q if band == "all" else q[q["band"] == band]


def _matrices(sub, classes):
    code = {c: i for i, c in enumerate(classes)}
    T = np.zeros((len(sub), len(classes)), bool)
    for i, t in enumerate(sub["truth"]):
        for c in t.split("|"):
            T[i, code[c]] = True
    return T, T.argmax(1), code


# Deltas vs the baseline with bootstrap CIs, seeds won, and the 'beats both' flag
def analyze(outdir, n_boot=1000, boot_seed=0):
    q = pd.read_csv(outdir / "ablation_queries.csv.gz", keep_default_na=False,
                    dtype={"pred": str, "truth": str, "tag_input": str, "host_input": str, "uniprot_id": str})
    split = q["split"].iloc[0]
    rng = np.random.default_rng(boot_seed)
    runs, summary, support = [], [], []
    for target, qt in q.groupby("target", sort=False):
        classes = sorted(set("|".join(qt["truth"]).split("|")) | set(qt["pred"]))
        seeds = sorted(qt["seed"].unique())
        methods = [m for m in METHOD_ORDER if m in set(qt["method"])]
        for band in REPORT_BANDS:
            per_seed = {}
            for seed in seeds:
                s = _band_rows(qt[qt["seed"] == seed], band)
                base = s[s["method"] == "L0"].sort_values("query")
                if base.empty:
                    continue
                T, first, code = _matrices(base, classes)
                prot = pd.factorize(base["seq_group"])[0]
                W = rng.multinomial(prot.max() + 1, np.full(prot.max() + 1, 1 / (prot.max() + 1)), size=n_boot)[:, prot]
                pm = {m: g.sort_values("query")["pred"].map(code).to_numpy() for m, g in s.groupby("method")}
                point = {m: acc_f1(p, T, first) for m, p in pm.items()}
                boot = {m: boot_acc_f1(p, T, first, W.astype(float)) for m, p in pm.items()}
                per_seed[seed] = (point, boot)
                for m, (acc, f1) in point.items():
                    runs.append({"split": split, "target": target, "band": band, "seed": seed, "method": m,
                                 "acc": 100 * acc, "f1": 100 * f1, "n_queries": len(base), "n_proteins": prot.max() + 1})
                for c in classes:
                    has = T[:, code[c]]
                    support.append({"split": split, "target": target, "band": band, "seed": seed, "class": c,
                                    "n_queries": int(has.sum()), "n_proteins": base.loc[has, "seq_group"].nunique()})
            if not per_seed:
                continue
            mean_acc = {m: np.mean([per_seed[s][0][m][0] for s in per_seed if m in per_seed[s][0]]) for m in methods}
            baseline = "L1" if mean_acc.get("L1", -1) > mean_acc["L0"] else "L0"
            n_prot = np.mean([r["n_proteins"] for r in runs if r["target"] == target and r["band"] == band
                              and r["method"] == "L0"])
            for m in methods:
                ss = [s for s in per_seed if m in per_seed[s][0]]
                acc = np.array([per_seed[s][0][m][0] for s in ss]) * 100
                f1 = np.array([per_seed[s][0][m][1] for s in ss]) * 100
                bacc = np.mean([per_seed[s][1][m][0] for s in ss], 0) * 100
                bf1 = np.mean([per_seed[s][1][m][1] for s in ss], 0) * 100
                dacc_s = acc - np.array([per_seed[s][0][baseline][0] for s in ss]) * 100
                df1_s = f1 - np.array([per_seed[s][0][baseline][1] for s in ss]) * 100
                dacc_b = bacc - np.mean([per_seed[s][1][baseline][0] for s in ss], 0) * 100
                df1_b = bf1 - np.mean([per_seed[s][1][baseline][1] for s in ss], 0) * 100
                lo, hi = (lambda v: np.percentile(v, 2.5)), (lambda v: np.percentile(v, 97.5))
                rec = {"split": split, "target": target, "band": band, "method": m, "baseline": baseline,
                       "n_seeds": len(ss), "n_proteins": n_prot, "exploratory": n_prot < 50,
                       "acc": acc.mean(), "acc_sd": acc.std(ddof=1) if len(ss) > 1 else np.nan,
                       "acc_lo": lo(bacc), "acc_hi": hi(bacc),
                       "f1": f1.mean(), "f1_sd": f1.std(ddof=1) if len(ss) > 1 else np.nan,
                       "f1_lo": lo(bf1), "f1_hi": hi(bf1),
                       "d_acc": dacc_s.mean(), "d_acc_lo": lo(dacc_b), "d_acc_hi": hi(dacc_b),
                       "d_f1": df1_s.mean(), "d_f1_lo": lo(df1_b), "d_f1_hi": hi(df1_b),
                       "seeds_won": int(((dacc_s > 0) & (df1_s > 0)).sum())}
                rec["beats_both"] = m != baseline and rec["d_acc_lo"] > 0 and rec["d_f1_lo"] > 0
                summary.append(rec)
    runs, summary = pd.DataFrame(runs), pd.DataFrame(summary)
    support = (pd.DataFrame(support).groupby(["split", "target", "band", "class"])[["n_queries", "n_proteins"]]
               .mean().reset_index())
    runs.to_csv(outdir / "ablation_runs.csv", index=False)
    summary.to_csv(outdir / "ablation_summary.csv", index=False)
    support.to_csv(outdir / "ablation_support.csv", index=False)
    per_class(q, summary).to_csv(outdir / "ablation_per_class.csv", index=False)
    write_table(outdir, summary, support)
    return summary


def best_candidate(sub):
    sub = sub[sub["method"].isin(CANDIDATES)]
    if sub.empty:
        return None
    for pool, key in [(sub[sub["beats_both"]], "d_f1"), (sub[sub["d_acc"] >= 0], "d_f1"), (sub, "d_acc")]:
        if len(pool):
            return pool.sort_values(key).iloc[-1]


def per_class(q, summary):
    out = []
    for target, qt in q.groupby("target", sort=False):
        s = summary[(summary["target"] == target) & (summary["band"] == "all")]
        best = best_candidate(s)
        methods = ["L0", "L1"] + ([best["method"]] if best is not None else [])
        classes = sorted(set("|".join(qt["truth"]).split("|")) | set(qt["pred"]))
        n_seeds = qt["seed"].nunique()
        for m in methods:
            g = qt[qt["method"] == m]
            T, first, code = _matrices(g, classes)
            pred = g["pred"].map(code).to_numpy()
            correct = T[np.arange(len(g)), pred]
            yt = np.where(correct, pred, first)
            for c, k in code.items():
                tp = int(((yt == k) & (pred == k)).sum())
                n_true, n_pred = int((yt == k).sum()), int((pred == k).sum())
                if T[:, k].any():
                    out.append({"target": target, "method": m, "role": "best" if m not in ("L0", "L1") else m,
                                "class": c, "f1": 100 * 2 * tp / max(n_true + n_pred, 1),
                                "support_per_seed": g.loc[T[:, k], ["seed", "seq_group"]].drop_duplicates().shape[0]
                                / n_seeds})
    return pd.DataFrame(out)


def _ci(v, lo, hi, signed=False):
    return f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]" if signed else f"{v:.1f} [{lo:.1f}, {hi:.1f}]"


# Writes ablation_table.md (deltas, CIs, per-method accuracy and F1, support)
def write_table(outdir, summary, support):
    split = summary["split"].iloc[0]
    tasks = pd.read_csv(outdir / "ablation_tasks.csv") if (outdir / "ablation_tasks.csv").exists() else None
    sel = pd.read_csv(outdir / "ablation_selected.csv") if (outdir / "ablation_selected.csv").exists() else None
    n_seeds = int(summary["n_seeds"].max())
    L = [f"# Ablation: {split} split ({n_seeds} seeds)\n",
         "Deltas are vs the stronger of L0 / L1 on mean test accuracy, in points (%), mean over seeds with the paired "
         "bootstrap 95% CI (1,000 resamples of test proteins within each seed). ✓ = both CIs exclude 0. "
         "*Exploratory* = fewer than 50 test proteins per seed.\n",
         "## Does anything beat the baseline on both metrics?\n",
         "| target | band | test proteins | baseline (acc / F1) | L5 Δacc [CI] | L5 ΔF1 [CI] | L5 seeds won | L5 ✓ "
         "| best candidate | best Δacc [CI] | best ΔF1 [CI] | best seeds won | best ✓ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for target in summary["target"].unique():
        for band in REPORT_BANDS:
            s = summary[(summary["target"] == target) & (summary["band"] == band)].set_index("method", drop=False)
            if s.empty:
                continue
            b = s.loc[s["baseline"].iloc[0]]
            n = f"{b['n_proteins']:.0f}" + (" *exploratory*" if b["exploratory"] else "")

            def four(r):
                return ["–"] * 4 if r is None else [
                    _ci(r["d_acc"], r["d_acc_lo"], r["d_acc_hi"], True), _ci(r["d_f1"], r["d_f1_lo"], r["d_f1_hi"], True),
                    f"{r['seeds_won']}/{r['n_seeds']}", "✓" if r["beats_both"] else "✗"]
            best = best_candidate(s)
            cells = ([target, band, n, f"{b['method']} ({b['acc']:.1f} / {b['f1']:.1f})"]
                     + four(s.loc["L5"] if "L5" in s.index else None)
                     + [LABELS.get(best["method"], best["method"]) if best is not None else "–"] + four(best))
            L.append("| " + " | ".join(cells) + " |")

    for metric, col in [("Accuracy", "acc"), ("Macro-F1", "f1")]:
        methods = [m for m in METHOD_ORDER if m in set(summary["method"])]
        L += [f"\n## {metric} (%, mean ± sd over seeds; ✓ = beats the baseline on both)\n",
              "| target | band | baseline | " + " | ".join(LABELS.get(m, m) for m in methods) + " |",
              "|---|---|---|" + "---|" * len(methods)]
        for target in summary["target"].unique():
            for band in REPORT_BANDS:
                s = summary[(summary["target"] == target) & (summary["band"] == band)].set_index("method")
                if s.empty:
                    continue
                cells = [(f"{s.at[m, col]:.1f} ± {s.at[m, col + '_sd']:.1f}" if pd.notna(s.at[m, col + "_sd"])
                          else f"{s.at[m, col]:.1f}") + (" ✓" if s.at[m, "beats_both"] else "")
                         if m in s.index else "–" for m in methods]
                L.append(f"| {target} | {band} | {s['baseline'].iloc[0]} | " + " | ".join(cells) + " |")

    L += ["\n## Support and tag coverage\n",
          "| target | band | test proteins / seed | classes (test proteins with that class / seed) |",
          "|---|---|---|---|"]
    for target in summary["target"].unique():
        for band in REPORT_BANDS:
            s = summary[(summary["target"] == target) & (summary["band"] == band) & (summary["method"] == "L0")]
            sp = support[(support["target"] == target) & (support["band"] == band) & (support["n_proteins"] > 0)]
            sp = sp.sort_values("n_proteins", ascending=False)
            if s.empty:
                continue
            cls = ", ".join(f"{c} {n:.0f}" for c, n in zip(sp["class"], sp["n_proteins"]))
            L.append(f"| {target} | {band} | {s['n_proteins'].iloc[0]:.0f} | {cls} |")
    if tasks is not None:
        t = tasks.groupby("target")[["n_train_records", "n_test_queries", "n_test_proteins", "train_tag_coverage",
                                     "test_tag_coverage", "test_host_coverage", "inner_L0_acc", "inner_L1_acc"]].mean()
        L += ["\n| target | train records | tag_input known (train) | tag_input known (test) | host known (test) "
              "| inner-CV acc L0 | inner-CV acc L1 |", "|---|---|---|---|---|---|---|"]
        for target, r in t.iterrows():
            L.append(f"| {target} | {r['n_train_records']:.0f} | {100 * r['train_tag_coverage']:.0f}% "
                     f"| {100 * r['test_tag_coverage']:.0f}% | {100 * r['test_host_coverage']:.0f}% "
                     f"| {r['inner_L0_acc']:.1f} | {r['inner_L1_acc']:.1f} |")
    if sel is not None:
        L += ["\n## Inner-CV picks (how often each family / setting was chosen over seeds)\n",
              "| target | level | family picked | tau picked | margin m picked | met the accuracy constraint |",
              "|---|---|---|---|---|---|"]
        for (target, method), g in sel[sel["method"].isin(["L3", "L4", "L5", "rule_pI"])].groupby(
                ["target", "method"], sort=False):
            fam = ", ".join(f"{k} ×{v}" for k, v in g["family"].value_counts().items())
            if method == "rule_pI":
                cuts = [json.loads(p)["cutoff"] for p in g["params"]]
                L.append(f"| {target} | pI rule | cut-off {np.mean(cuts):.1f} (range {min(cuts):.1f}–{max(cuts):.1f})"
                         f" | – | – | {int(g['meets_constraint'].sum())}/{len(g)} |")
                continue
            L.append(f"| {target} | {method} | {fam} | {', '.join(f'{v:g}' for v in g['tau'])} "
                     f"| {', '.join(f'{v:g}' for v in g['margin'])} | {int(g['meets_constraint'].sum())}/{len(g)} |")
    (outdir / "ablation_table.md").write_text("\n".join(L) + "\n")

INK, INK2, GRID, SHADE = "#0b0b0b", "#52514e", "#e6e5e0", "#f1f0ec"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": "white",
                         "axes.facecolor": "white"})
    return plt


def _err(v, lo, hi):
    return [[max(0.0, v - lo)], [max(0.0, hi - v)]]


def _repel(ax, xs, ys, texts):
    to_ax = ax.transAxes.inverted()
    pts = [to_ax.transform(ax.transData.transform((x, y))) for x, y in zip(xs, ys)]
    pos = [[px + (0.025 if px < 0.78 else -0.025), py] for px, py in pts]
    for _ in range(300):
        moved = False
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                if abs(pos[i][0] - pos[j][0]) < 0.24 and abs(pos[i][1] - pos[j][1]) < 0.05:
                    d = (0.05 - abs(pos[i][1] - pos[j][1])) / 2 + 1e-3
                    sgn = 1 if pos[i][1] >= pos[j][1] else -1
                    pos[i][1] += sgn * d
                    pos[j][1] -= sgn * d
                    moved = True
        if not moved:
            break
    for (px, py), (lx, ly), t in zip(pts, pos, texts):
        far = abs(ly - py) > 0.03
        ax.annotate(t, xy=(px, py), xycoords="axes fraction", xytext=(lx, ly), textcoords="axes fraction",
                    fontsize=8, color=INK, va="center", ha="left" if lx > px else "right",
                    arrowprops={"arrowstyle": "-", "color": "#b3b2ac", "lw": 0.6} if far else None)


# Frontier, ladder, trade-off, per-class and pI plots
def make_figures(outdir):
    plt = _style()
    s = pd.read_csv(outdir / "ablation_summary.csv")
    split = s["split"].iloc[0]
    n_seeds = int(s["n_seeds"].max())
    targets = list(s["target"].unique())
    frontier(plt, s, outdir, split, n_seeds, targets)
    for band, fname in [(BANDS[0], "ablation_ladder.png"), ("all", "ablation_ladder_all.png")]:
        ladder(plt, s, outdir / fname, split, n_seeds, targets, band)
    if (outdir / "ablation_sweep.csv").exists():
        tradeoff(plt, s, pd.read_csv(outdir / "ablation_sweep.csv"), outdir, split, n_seeds, targets)
    if (outdir / "ablation_per_class.csv").exists():
        per_class_heatmaps(plt, pd.read_csv(outdir / "ablation_per_class.csv", keep_default_na=False,
                                            dtype={"class": str}), outdir, split, n_seeds)
    if (outdir / "iex_pI.csv").exists():
        pi_vs_iex(plt, outdir, split)
    print(f"figures written to {outdir}")


def frontier(plt, s, outdir, split, n_seeds, targets):
    for target in targets:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
        for ax, band in zip(axes, REPORT_BANDS):
            d = s[(s["target"] == target) & (s["band"] == band)].set_index("method")
            if d.empty:
                ax.set_visible(False)
                continue
            b = d.loc[d["baseline"].iloc[0]]
            methods = [m for m in LADDER if m in d.index]
            xs = [d.at[m, "acc"] for m in methods]
            ys = [d.at[m, "f1"] for m in methods]
            xlo = min(d.loc[methods, "acc_lo"].min(), b["acc"]) - 3
            xhi = max(d.loc[methods, "acc_hi"].max(), b["acc"]) + 3
            ylo = max(0, min(d.loc[methods, "f1_lo"].min(), b["f1"]) - 3)
            yhi = max(d.loc[methods, "f1_hi"].max(), b["f1"]) + 3
            ax.fill_between([b["acc"], xhi], b["f1"], yhi, color=SHADE, lw=0, zorder=0)
            ax.text(xhi - 0.4, yhi - 0.4, "beats baseline\non both", ha="right", va="top", fontsize=8, color=INK2)
            ax.axvline(b["acc"], color="#8a8984", ls="--", lw=1, zorder=1)
            ax.axhline(b["f1"], color="#8a8984", ls="--", lw=1, zorder=1)
            for m in methods:
                r = d.loc[m]
                ax.errorbar(r["acc"], r["f1"], xerr=_err(r["acc"], r["acc_lo"], r["acc_hi"]),
                            yerr=_err(r["f1"], r["f1_lo"], r["f1_hi"]), fmt=MARKERS.get(m, "o"),
                            ms=8 if m in ("L5", "L1", "L0") else 7, color=COLORS[m], ecolor=COLORS[m], elinewidth=1,
                            capsize=0, mec="white", mew=1.2, zorder=3 if m != "L5" else 4, alpha=0.95)
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            _repel(ax, xs, ys, [SHORT.get(m, m) + (" ✓" if d.at[m, "beats_both"] else "") for m in methods])
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_xlabel("accuracy (%)")
            ax.set_ylabel("macro-F1 (%)")
            tag = "identity <30% to training" if band != "all" else "all test proteins"
            ax.set_title(f"{tag} · n = {b['n_proteins']:.0f} proteins/seed"
                         + (" (exploratory)" if b["exploratory"] else ""), loc="left", fontsize=10, fontweight="bold")
        fig.suptitle(f"{target}: accuracy vs macro-F1, {split} split (mean over {n_seeds} seeds, 95% bootstrap CI)\n"
                     f"dashed = baseline (stronger of L0 / L1 on accuracy); ✓ = 95% CIs of Δaccuracy and ΔF1 both "
                     f"exclude 0", x=0.01, ha="left", fontsize=10.5)
        key = [f"{SHORT[m]} = {LABELS[m]}" for m in LADDER if m in SHORT]
        fig.text(0.01, 0.012, "   ".join(key[:5]) + "\n" + "   ".join(key[5:]), fontsize=7.5, color=INK2, ha="left")
        fig.tight_layout(rect=[0, 0.06, 1, 0.91])
        fig.savefig(outdir / f"frontier_{target}.png", dpi=200)
        plt.close(fig)


def ladder(plt, s, path, split, n_seeds, targets, band):
    fig, axes = plt.subplots(len(targets), 2, figsize=(10, 2.3 * len(targets) + 0.8), squeeze=False)
    for r, target in enumerate(targets):
        d = s[(s["target"] == target) & (s["band"] == band)].set_index("method")
        methods = [m for m in LADDER if m in d.index]
        for c, (col, name) in enumerate([("acc", "accuracy (%)"), ("f1", "macro-F1 (%)")]):
            ax = axes[r, c]
            if d.empty:
                ax.set_visible(False)
                continue
            y = np.arange(len(methods))[::-1]
            for yi, m in zip(y, methods):
                row = d.loc[m]
                ax.errorbar(row[col], yi, xerr=_err(row[col], row[col + "_lo"], row[col + "_hi"]),
                            fmt=MARKERS.get(m, "o"), ms=6, color=COLORS[m], ecolor=COLORS[m], elinewidth=1.2,
                            capsize=0, mec="white", mew=0.8)
                if c == 1 and row["beats_both"]:
                    ax.text(1.01, yi, "✓ both", transform=ax.get_yaxis_transform(), fontsize=8, color=INK,
                            va="center")
            ax.axvline(d.at[d["baseline"].iloc[0], col], color="#8a8984", ls="--", lw=1)
            ax.set_yticks(y, [LABELS[m] for m in methods] if c == 0 else [""] * len(methods), fontsize=8)
            ax.set_ylim(-0.7, len(methods) - 0.3)
            ax.xaxis.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            if r == len(targets) - 1:
                ax.set_xlabel(name)
            if c == 0:
                ax.set_title(f"{target} · n = {d['n_proteins'].iloc[0]:.0f} proteins/seed"
                             + (" (exploratory)" if d["exploratory"].iloc[0] else ""),
                             loc="left", fontsize=9.5, fontweight="bold")
            else:
                ax.set_title(name, loc="left", fontsize=9, color=INK2)
    tag = "identity <30% to training" if band != "all" else "all test proteins"
    fig.suptitle(f"Ablation ladder, {split} split, {tag} (mean over {n_seeds} seeds, 95% bootstrap CI; "
                 f"dashed = baseline, stronger of L0/L1)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 0.96, 0.985])
    fig.savefig(path, dpi=200)
    plt.close(fig)


def tradeoff(plt, s, sw, outdir, split, n_seeds, targets, level="L5"):
    from matplotlib.lines import Line2D
    for target in targets:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
        for ax, band in zip(axes, REPORT_BANDS):
            d = sw[(sw["target"] == target) & (sw["level"] == level) & (sw["band"] == band)]
            sm = s[(s["target"] == target) & (s["band"] == band)].set_index("method")
            if d.empty or sm.empty:
                ax.set_visible(False)
                continue
            b = sm.loc[sm["baseline"].iloc[0]]
            ax.axvline(b["acc"], color="#8a8984", ls=":", lw=1)
            ax.axhline(b["f1"], color="#8a8984", ls=":", lw=1)
            ax.plot(b["acc"], b["f1"], "s", color=GRAY["L1"], ms=8, mec="white", zorder=4)
            for sweep, ls, mk, off, ha in [("tau", "-", "o", (-6, 6), "right"), ("margin", "--", "s", (6, -11), "left")]:
                p = d[d["sweep"] == sweep].groupby("value")[["acc", "f1"]].mean().sort_index()
                if len(p) < 2:
                    continue
                ax.plot(p["acc"], p["f1"], ls=ls, color=COLORS[level], lw=2, marker=mk, ms=5, mec="white", zorder=3)
                for v in [p.index[0], p.index[-1]]:
                    ax.annotate(f"{'τ' if sweep == 'tau' else 'm'}={v:g}", (p.at[v, "acc"], p.at[v, "f1"]), xytext=off,
                                textcoords="offset points", fontsize=7.5, color=INK2, ha=ha)
            if level in sm.index:
                ax.plot(sm.at[level, "acc"], sm.at[level, "f1"], "o", ms=15, mfc="none", mec=INK, mew=1.5, zorder=5)
            ax.margins(0.12)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.set_xlabel("accuracy (%)")
            ax.set_ylabel("macro-F1 (%)")
            tag = "identity <30% to training" if band != "all" else "all test proteins"
            ax.set_title(f"{tag} · n = {b['n_proteins']:.0f} proteins/seed · baseline {b.name}", loc="left",
                         fontsize=10, fontweight="bold")
        handles = [Line2D([], [], color=COLORS[level], lw=2, marker="o", ms=5, mec="white"),
                   Line2D([], [], color=COLORS[level], lw=2, ls="--", marker="s", ms=5, mec="white"),
                   Line2D([], [], ls="", marker="s", color=GRAY["L1"], ms=8, mec="white"),
                   Line2D([], [], ls="", marker="o", ms=12, mfc="none", mec=INK, mew=1.5)]
        fig.legend(handles, ["τ sweep (logit adjustment, m = 0)", "margin m sweep (override, at the picked τ)",
                             "baseline (stronger of L0 / L1)", f"{level} as picked by inner CV (mean of seeds)"],
                   loc="lower center", ncol=4, frameon=False, fontsize=8.5)
        fig.suptitle(f"{target}: {level} test-set path as τ and m sweep ({split} split, mean over {n_seeds} seeds)\n"
                     f"each seed sweeps its own inner-CV-picked model; τ = 0 and m = 0 is the plain model, "
                     f"m = 1 is the baseline", x=0.01, ha="left", fontsize=10.5)
        fig.tight_layout(rect=[0, 0.07, 1, 0.9])
        fig.savefig(outdir / f"override_tradeoff_{target}.png", dpi=200)
        plt.close(fig)


def per_class_heatmaps(plt, pc, outdir, split, n_seeds):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
    for target, g in pc.groupby("target", sort=False):
        piv = g.pivot_table(index="class", columns="role", values="f1")
        sup = g.groupby("class")["support_per_seed"].max()
        cols = [c for c in ["L0", "L1", "best"] if c in piv.columns]
        piv = piv.reindex(sup.sort_values(ascending=False).index)[cols]
        best = g.loc[g["role"] == "best", "method"]
        names = {"L0": "L0 majority", "L1": "L1 tag majority",
                 "best": f"best: {LABELS.get(best.iloc[0], best.iloc[0])}" if len(best) else "best"}
        fig, ax = plt.subplots(figsize=(1.9 * len(cols) + 2.6, 0.42 * len(piv) + 1.5))
        ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.iat[i, j]
                if pd.notna(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5,
                            color="white" if v > 55 else INK)
        ax.set_xticks(range(len(cols)), [names[c] for c in cols], fontsize=8.5)
        ax.set_yticks(range(len(piv)), [f"{c}  (n={sup[c]:.0f})" for c in piv.index], fontsize=8.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.xaxis.tick_top()
        ax.set_title(f"{target}: per-class F1 (%), all test proteins, {split} split\n"
                     f"pooled over {n_seeds} seeds; n = test proteins with that class per seed",
                     loc="left", fontsize=9.5, pad=28)
        fig.tight_layout()
        fig.savefig(outdir / f"per_class_f1_{target}.png", dpi=200)
        plt.close(fig)


# pI distribution for anion vs cation exchange proteins, with the tuned cut-off
def pi_vs_iex(plt, outdir, split):
    d = pd.read_csv(outdir / "iex_pI.csv")
    sel = pd.read_csv(outdir / "ablation_selected.csv") if (outdir / "ablation_selected.csv").exists() else None
    groups = [g for g in ["anion", "cation", "both"] if g in set(d["label"])]
    colors = {"anion": "#2a78d6", "cation": "#eb6834", "both": "#8a8984"}
    rng = np.random.default_rng(0)
    cut_text = ""
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    for i, g in enumerate(groups):
        v = d.loc[d["label"] == g, "pI"].to_numpy()
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "white", "edgecolor": INK2}, medianprops={"color": INK, "lw": 1.5},
                   whiskerprops={"color": INK2}, capprops={"color": INK2})
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color=colors[g], alpha=0.55, lw=0, zorder=3)
    if sel is not None and (sel["method"] == "rule_pI").any():
        cuts = np.array([json.loads(p)["cutoff"] for p in sel.loc[sel["method"] == "rule_pI", "params"]])
        ax.axhspan(cuts.min(), cuts.max(), color=SHADE, zorder=0)
        ax.axhline(cuts.mean(), color=INK, ls="--", lw=1.2)
        cut_text = (f"dashed: cut-off tuned on training, {cuts.mean():.1f} (seeds {cuts.min():.1f}–{cuts.max():.1f})")
    ax.set_xticks(range(len(groups)), [f"{g}\nn={int((d['label'] == g).sum())} proteins" for g in groups])
    ax.set_ylabel("pI (ProtParam, UniProt sequence)")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Does pI predict anion vs cation exchange? ({split} split)\nrule: cation if pI > cut-off. {cut_text}"
                 + "\n'both' = the protein's records use both", loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(outdir / "pI_vs_iex.png", dpi=200)
    plt.close(fig)

def print_summary(summary):
    print("\n" + "=" * 100)
    for target in summary["target"].unique():
        for band in REPORT_BANDS:
            s = summary[(summary["target"] == target) & (summary["band"] == band)].set_index("method", drop=False)
            if s.empty:
                continue
            b = s.loc[s["baseline"].iloc[0]]
            parts = []
            for m in ["L2", "L5"]:
                if m in s.index:
                    r = s.loc[m]
                    parts.append(f"{m} Δacc {_ci(r['d_acc'], r['d_acc_lo'], r['d_acc_hi'], True)} "
                                 f"ΔF1 {_ci(r['d_f1'], r['d_f1_lo'], r['d_f1_hi'], True)} "
                                 f"{'✓' if r['beats_both'] else '✗'}")
            best = best_candidate(s)
            print(f"{target:16s} {band:5s} n={b['n_proteins']:5.0f}  baseline {b['method']} "
                  f"{b['acc']:.1f}/{b['f1']:.1f} | " + " | ".join(parts)
                  + (f" | best {best['method']} {'✓' if best['beats_both'] else '✗'}" if best is not None else ""))


# Load records for one step and build tag / host / biophysical inputs
def build_context(step, args, biophys, bio_cols, hits, targets):
    df, seq_emb, text_emb = load_step_data(step, args.processed_dir / "records_trusted.csv",
                                           args.processed_dir / "sequence_space.h5",
                                           args.processed_dir / "text_space_records.pkl", args.max_len)
    df["tag_input"] = [tag_input(n, p) for n, p in zip(df["enzyme_name"], df["plasmid"])]
    df["host_input"] = df["expression_host"].map(host_input)
    labels = {t: df.apply(TARGETS[t][1], axis=1).to_numpy(dtype=object) for t in targets}
    tag_vocab = sorted({c for t in df["tag_input"] for c in t.split("+")})
    cat = np.zeros((len(df), len(tag_vocab) + len(HOSTS)), np.float32)
    for i, (t, h) in enumerate(zip(df["tag_input"], df["host_input"])):
        for c in t.split("+"):
            cat[i, tag_vocab.index(c)] = 1
        cat[i, len(tag_vocab) + HOSTS.index(h)] = 1
    uids = df["uniprot_id"].to_numpy(dtype=str)
    emb = seq_emb / np.linalg.norm(seq_emb, axis=1, keepdims=True)
    us = set(uids)
    ctx = {"step": step, "uid": uids, "seq_group": df["seq_group"].to_numpy(), "tag": df["tag_input"].to_numpy(dtype=str),
           "host": df["host_input"].to_numpy(dtype=str), "labels": labels, "emb": emb.astype(np.float32),
           "bio": bio_matrix(biophys, bio_cols, uids), "pI": biophys.reindex(uids)["pI"].to_numpy(float),
           "cat": cat, "hits": hits[hits["query"].isin(us) & hits["target"].isin(us)].reset_index(drop=True)}
    print(f"\n{step.upper()}: {len(df)} records | tag_input known {np.mean(ctx['tag'] != 'unknown'):.0%} "
          f"{pd.Series(ctx['tag']).value_counts().head(6).to_dict()} | host {pd.Series(ctx['host']).value_counts().to_dict()}")
    for t in targets:
        lab = pd.Series(labels[t])
        print(f"  {t}: {int((lab != '').sum())} labelled records | {lab[lab != ''].value_counts().head(10).to_dict()}")
    return df, seq_emb, text_emb, ctx


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--mmseqs-dir", type=Path, default=PROCESSED_DIR / "mmseqs")
    parser.add_argument("--outdir", type=Path, default=None, help="default results/ablation/<split>")
    parser.add_argument("--split", choices=["paper", "homology"], default="paper")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    parser.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true", help="2-value grid (local smoke test)")
    parser.add_argument("--no-clip", action="store_true", help="skip the CLIP reference (no training)")
    parser.add_argument("--extra-biophys", action="store_true", help="add metapredict disorder / DeepTMHMM helices")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=1000)
    parser.add_argument("--analyze-only", action="store_true", help="re-run bootstrap, table, figures from CSVs")
    parser.add_argument("--plot-only", action="store_true", help="only redraw figures from the CSVs")
    args = parser.parse_args()
    args.outdir = args.outdir or RESULTS_DIR / args.split
    args.outdir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        make_figures(args.outdir)
        return
    if args.analyze_only:
        print_summary(analyze(args.outdir, args.n_boot))
        make_figures(args.outdir)
        return

    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupShuffleSplit
    t_start = time.time()
    grid = SMOKE_GRID if args.smoke else FULL_GRID
    hits = load_hits(args.mmseqs_dir / "allvsall.m8")
    components = homology_components(hits) if args.split == "homology" else None
    biophys, bio_cols = load_biophys(args.processed_dir, args.extra_biophys)
    print(f"biophysical features: {bio_cols}")
    use_clip = not args.no_clip
    if use_clip:
        import torch
        from benchmark import clip_scores
        from Bio_Clip_Training import train_model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"CLIP reference on {device}")

    tasks, iex_rows = [], []
    for step in sorted({TARGETS[t][0] for t in args.targets}):
        step_targets = [t for t in args.targets if TARGETS[t][0] == step]
        df, seq_emb, text_emb, ctx = build_context(step, args, biophys, bio_cols, hits, step_targets)
        if "iex_type" in step_targets:
            lab = pd.Series(ctx["labels"]["iex_type"])
            per_prot = (pd.DataFrame({"uniprot_id": ctx["uid"], "label": lab})[lab != ""]
                        .groupby("uniprot_id")["label"].agg(lambda v: "|".join(sorted(set("|".join(v).split("|"))))))
            iex_rows = [{"uniprot_id": u, "label": "both" if "|" in v else v, "pI": biophys.at[u, "pI"]}
                        for u, v in per_prot.items()]
        paper_groups = split_groups(df)
        for seed in range(args.seeds):
            if args.split == "paper":
                tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                              .split(df, groups=paper_groups))
                groups = paper_groups
            else:
                tr, te, groups = homology_split(df, components, seed)
            clip = None
            if use_clip:
                t0 = time.time()
                model = train_model(seq_emb[tr], text_emb[tr], df["seq_group"].to_numpy()[tr],
                                    df["text_group"].to_numpy()[tr], device, args.epochs, args.batch_size, seed,
                                    multi_positive=True)
                clip = clip_scores(model, seq_emb[te], text_emb[tr], device).astype(np.float32)
                print(f"  CLIP {step} seed {seed}: trained in {time.time() - t0:.0f}s", flush=True)
            tasks += [(ctx, args.split, seed, t, tr, te, groups, clip, grid) for t in step_targets]

    tasks.sort(key=lambda a: -len(a[4]) * (a[3] != "iex_type"))
    print(f"\n{len(tasks)} tasks on {args.n_jobs} workers", flush=True)
    results = Parallel(n_jobs=args.n_jobs, verbose=0)(delayed(run_task)(*a) for a in tasks)
    results = [r for r in results if r is not None]

    pd.concat([r["queries"] for r in results], ignore_index=True).to_csv(args.outdir / "ablation_queries.csv.gz",
                                                                         index=False)
    pd.DataFrame([x for r in results for x in r["selected"]]).to_csv(args.outdir / "ablation_selected.csv", index=False)
    pd.DataFrame([x for r in results for x in r["sweeps"]]).to_csv(args.outdir / "ablation_sweep.csv", index=False)
    pd.DataFrame([r["info"] for r in results]).to_csv(args.outdir / "ablation_tasks.csv", index=False)
    if iex_rows:
        pd.DataFrame(iex_rows).to_csv(args.outdir / "iex_pI.csv", index=False)
    summary = analyze(args.outdir, args.n_boot)
    print_summary(summary)
    try:
        make_figures(args.outdir)
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"figures failed; redraw with: python bioclip/ablation.py --plot-only --outdir {args.outdir}")
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Wrote {args.outdir}/ablation_*.csv, ablation_table.md "
          f"and figures")


if __name__ == "__main__":
    import ablation
    ablation.main()
