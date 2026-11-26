# Builds data/processed/records*.csv from data/raw/proteins.json:
# one row per protocol record, each paired with a UniProt ID and sequence.

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

STEP_FIELDS = {"lysis": "lysis_buffer", "elution": "elution_buffer", "desalting": "desalting_process"}
META_FIELDS = ["organism_source", "strain", "expression_strain", "plasmid", "medium_name", "inducer",
               "induction_temperature", "molecular_weight"]

MIN_MARGIN = 0.5

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta",
         "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi",
         "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
         "Δ": " "}

STOPWORDS = {"protein", "proteins", "the", "of", "and", "in", "from", "with", "to", "for", "by", "or", "an",
             "recombinant", "mutant", "mutants", "wild", "type", "wt", "domain", "fragment", "full", "length",
             "enzyme", "complex", "purified", "tag", "tagged", "native", "form", "putative", "probable",
             "uncharacterized", "fusion", "truncated", "variant", "variants", "isoform", "his", "his6", "ec"}

COMPLEX_RE = re.compile(r"\bcomplex(es)?\b|[·•]|\bhetero(di|tri|tetra)mer", re.IGNORECASE)
GROUP_RE = re.compile(r"\bproteins\b|\be\.g\.", re.IGNORECASE)
VARIANTS_RE = re.compile(r"mutant|variant|domain", re.IGNORECASE)
CONSTRUCT_RE = re.compile(r"\b[A-Z]\d{1,4}[A-Z]\b|mutant|truncat|fragment|domain|Δ|\d+\s*[-–]\s*\d+",
                          re.IGNORECASE)
EC_RE = re.compile(r"^EC\s*[\d.\-n]+$", re.IGNORECASE)
IDENT_RE = re.compile(r"^([A-Za-z]{2,}?)(\d+[A-Za-z]?|(?<=[a-z])[A-Z])$")
MULTI_SEP_RE = re.compile(r"\s+and\s+|\s*\+\s*|;")

TAG_TEXT_PATTERNS = {
    "His": r"imidazole|ni[\s\-]?nta|ni[\s\-]?ida|ni\s?2\+|ni\(ii\)|ni2\+|nickel|ni[\s\-]sepharose|ni[\s\-]affinity"
           r"|his[\s\-]?trap|talon|cobalt|co2\+|co\(ii\)|\bimac\b|his[\s\-]?tag|\bhis\s?\d+\b|\(his\)\s?\d"
           r"|\d\s?[x×]\s?his|hexa-?histidine|his[\s\-]?(bind|select|pur)",
    "GST": r"glutathione|\bgst\b|gstrap|gst[\s\-]?(bind|tag)",
    "MBP": r"maltose|amylose|\bmbp\b|mbptrap",
    "Strep": r"desthiobiotin|strep[\s\-]?tactin|strep[\s\-]?tag|streptrap|strep[\s\-]?ii",
    "FLAG": r"\bflag\b|anti[\s\-]?flag",
    "Intein": r"chitin|intein|\bimpact\b",
    "CBP": r"calmodulin",
    "HA": r"\bha[\s\-]peptide|anti[\s\-]?ha\b",
    "Myc": r"anti[\s\-]?c?[\s\-]?myc|\bmyc[\s\-]peptide",
}
TAG_TEXT_RES = {tag: re.compile(pat, re.IGNORECASE) for tag, pat in TAG_TEXT_PATTERNS.items()}
PROTEASE_CLAUSE_RE = re.compile(
    r"[^;.]*(?:(?:tev|protease|precission|ulp1?|thrombin|3c)\b[^;.]*\b(?:remov|subtract)"
    r"|\b(?:remov|subtract)\w*[^;.]*\b(?:tev|protease|precission|ulp1?|3c)\b"
    r"|\breverse\b[^;.]*(?:ni|imac|affinity)|\bsecond\s+(?:ni|imac|nickel))[^;.]*", re.IGNORECASE)
HIS_PROTEASE_RE = re.compile(r"his\w*[\s\-]*(?:tagged)?[\s\-]*(?:r?tev|ulp1?|sumo protease|precission|3c)",
                             re.IGNORECASE)
TAG_NAME_RES = {
    "His": re.compile(r"\bhis\d*\b|his[\s\-]?tag|\(his\)\s?\d|\d\s?[x×]\s?his|hexa-?his|\bh6\b|\bsumo\b", re.IGNORECASE),
    "GST": re.compile(r"\bgst\b", re.IGNORECASE),
    "MBP": re.compile(r"\bmbp\b", re.IGNORECASE),
    "Strep": re.compile(r"\bstrep[\s\-]?(tag|ii)?\b|twin[\s\-]?strep", re.IGNORECASE),
    "FLAG": re.compile(r"\bflag\b", re.IGNORECASE),
}
PLASMID_TAG_RES = [
    ("GST", re.compile(r"pgex|pet[\s\-–]?4[12]|pyex4t|pdest15|\bgst\b", re.IGNORECASE)),
    ("MBP", re.compile(r"pmal|\bmbp\b|phmbp|pmbp", re.IGNORECASE)),
    ("Strep", re.compile(r"pask[\s\-]?iba|pprsa[\s\-]?iba|strep", re.IGNORECASE)),
    ("Intein", re.compile(r"ptyb|ptxb|impact|intein", re.IGNORECASE)),
    ("FLAG", re.compile(r"\bflag\b", re.IGNORECASE)),
    ("His", re.compile(r"pet[\s\-–]?(14|15|16|19|28|30|32|41|42)|pqe|ptrchis|pdest17|pprox?ex[\s\-]?ht|\bphis|pnic28"
                       r"|pmcsg|pca24n|pet[\s\-]?sumo|psumo|pcold|prset|his[\s\-]?tag|\bhis\s?\d+|hexa-?his"
                       r"|\d\s?[x×]\s?his|\(his\)", re.IGNORECASE)),
    ("His?", re.compile(r"pet[\s\-–]?(20|21|22|23|24|29)", re.IGNORECASE)),
]
SEQUENCE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWYUOXBZJ]+")

BROKEN_CHARS = [("\x00b0", "°"), ("\x03b1", "α"), ("\x03bc", "μ"), ("\x181", "µ"), ("\x176", "°"),
                ("\x141", "-1"), ("\x12", "β"), ("\x11", "α")]
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def is_valid(text):
    if not text:
        return False
    return str(text).strip().lower() not in ["", "none", "not mentioned", "null"]


def clean_text(text):
    if not is_valid(text):
        return ""
    text = str(text)
    for broken, fixed in BROKEN_CHARS:
        text = text.replace(broken, fixed)
    return CONTROL_RE.sub("", text).strip()


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    for k, v in GREEK.items():
        text = text.replace(k, v)
    return text.replace("–", "-").replace("—", "-")


def split_aliases(name):
    aliases, depth, buf = [], 0, ""
    for ch in name:
        if ch == "(":
            if depth == 0:
                aliases.append(buf); buf = ""
            else:
                buf += ch
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
            if depth == 0:
                aliases.append(buf); buf = ""
            else:
                buf += ch
        else:
            buf += ch
    aliases.append(buf)
    return [a.strip() for a in aliases if a.strip() and not EC_RE.match(a.strip())]


def compact(text):
    return re.sub(r"[^a-z0-9]", "", normalize(text).lower())


def strip_recombinant(chunk):
    return chunk[1:] if re.match(r"^r[A-Z]", chunk) else chunk


def strip_species_prefix(chunk):
    m = re.match(r"^(?:[A-Z][a-z]|[a-z])([A-Z][A-Za-z0-9]{2,})$", chunk)
    return m.group(1) if m else chunk


def tokenize(name):
    tokens = set()
    for chunk in normalize(name).split():
        base = strip_recombinant(chunk)
        for c in {chunk, base, strip_species_prefix(base)}:
            words = [w for w in re.split(r"[^A-Za-z0-9]+", c) if w]
            whole = compact(c)
            if len(whole) > 1 and all(len(w) <= 5 for w in words):
                tokens.add(whole)
            for word in words:
                tokens.add(word.lower())
                bare = re.sub(r"(?:[A-Z]\d+[A-Z])+$", "", word)
                if bare != word and len(bare) >= 2 and bare.isalpha():
                    tokens.add(bare.lower())
                tokens.update(p.lower() for p in re.findall(r"[A-Za-z]+|\d+", word))
    return {t for t in tokens if t not in STOPWORDS}


def is_weak(token):
    return len(token) <= 1 or token.isdigit()


def identifiers(name):
    out = set()
    for chunk in normalize(name).split():
        chunk = strip_recombinant(chunk)
        for piece in [re.sub(r"[^A-Za-z0-9]", "", chunk)] + re.split(r"[^A-Za-z0-9]+", chunk):
            m = IDENT_RE.match(piece)
            if m:
                suffix = re.sub(r"(?<=\d)p$", "", m.group(2).lower())
                out.add((m.group(1).lower(), suffix))
    return out


def compatible(suffix_a, suffix_b):
    short, long_ = sorted([suffix_a, suffix_b], key=len)
    return short == long_ or (long_[:-1] == short and short[-1:].isdigit() and long_[-1].isalpha())


def contradicts(rec_ids, cand_ids):
    for stem, suffix in rec_ids:
        cand_suffixes = {suf for st, suf in cand_ids if st == stem}
        if cand_suffixes and not any(compatible(suffix, suf) for suf in cand_suffixes):
            return True
    return False


def species(organism):
    words = re.findall(r"[A-Za-z]+", str(organism or ""))
    return " ".join(words[:2]).lower() if len(words) >= 2 else ""


# Score each UniProt candidate by how well its name/organism matches the record
def score_candidates(enzyme_name, record_org, names, orgs):
    n = len(names)
    cand_tokens = [tokenize(nm) for nm in names]
    cand_aliases = [{compact(a) for a in split_aliases(nm)} for nm in names]
    df = Counter(t for toks in cand_tokens for t in toks)
    rec_tokens = tokenize(enzyme_name)
    rec_aliases = {compact(strip_recombinant(a)) for a in split_aliases(normalize(enzyme_name))}
    rec_aliases |= {compact(a) for a in split_aliases(normalize(enzyme_name))}
    rec_aliases.discard("")

    rec_ids = identifiers(enzyme_name)
    cand_ids = [identifiers(nm) for nm in names]
    rec_species = species(record_org)
    cand_species = [species(o) for o in orgs]
    species_df = Counter(cand_species)

    results = []
    for ci, toks, aliases, sp in zip(cand_ids, cand_tokens, cand_aliases, cand_species):
        if contradicts(rec_ids, ci):
            results.append((0.0, False))
            continue
        score, strong = 0.0, False
        for t in rec_tokens & toks:
            w = (n - df[t]) / (n - 1)
            if w <= 0:
                continue
            score += w * (0.5 if is_weak(t) else 1.0)
            strong |= not is_weak(t)
        if any(sum(a in ca for ca in cand_aliases) < n for a in rec_aliases & aliases):
            score += 2.0
            strong = True
        if rec_species and rec_species == sp and species_df[sp] < n:
            score += (n - species_df[sp]) / (n - 1)
            strong |= any(not is_weak(t) for t in rec_tokens & toks)
        results.append((score, strong))
    return results


# Pick the UniProt ID for a record; returns None (unresolved) if no candidate clearly wins
def pair_record(enzyme_name, record_org, ids, names, orgs, seqs, family_numbers=None):
    if len(ids) == 0:
        return None, "no_uniprot_ids", 0.0, 0.0
    if len(ids) == 1:
        return 0, "single_id", 0.0, 0.0
    if not is_valid(enzyme_name):
        return None, "no_enzyme_name", 0.0, 0.0
    if COMPLEX_RE.search(enzyme_name):
        return None, "complex", 0.0, 0.0

    parts = [p for p in MULTI_SEP_RE.split(enzyme_name) if p.strip()]
    if len(parts) > 1:
        hits = {best_candidate(p, record_org, names, orgs, seqs)[0] for p in parts} - {None}
        if len(hits) > 1:
            return None, "multiple_proteins", 0.0, 0.0

    j, method, score, margin = best_candidate(enzyme_name, record_org, names, orgs, seqs)
    if j is None:
        k = paralog_number_match(enzyme_name, names, family_numbers or {})
        if k is not None:
            return k, "paralog_number", score, margin
    return j, method, score, margin


def main_name(name):
    prev = None
    while prev != name:
        prev, name = name, re.sub(r"\s+(\([^()]*(\([^()]*\)[^()]*)*\)|\[[^\[\]]*\])\s*$", "", name.strip())
    return name


def numbered_identifiers(enzyme_name):
    return {(stem, suf) for stem, suf in identifiers(enzyme_name) if suf.isdigit()}


# Numbered paralogs (e.g. AzoR1/2/3) are matched by their number, not list order
def paralog_number_match(enzyme_name, names, family_numbers):
    mains = [main_name(n) for n in names]
    nums = [re.search(r"(\d+)\s*$", m) for m in mains]
    if not all(nums) or len({m.group(1) for m in nums}) < len(nums):
        return None
    bases = [tokenize(re.sub(r"\d+\s*$", "", m)) for m in mains]
    if any(not b or len(b & bases[0]) / min(len(b), len(bases[0])) < 0.75 for b in bases):
        return None
    cand_numbers = {m.group(1) for m in nums}
    family_stems = {stem for stem, used in family_numbers.items() if len(used) >= 2 and used <= cand_numbers}
    if len(family_stems) != 1:
        return None
    rec_numbers = {suf for stem, suf in numbered_identifiers(enzyme_name) if stem in family_stems}
    hits = [j for j, m in enumerate(nums) if m.group(1) in rec_numbers]
    return hits[0] if len(hits) == 1 else None


def best_candidate(enzyme_name, record_org, names, orgs, seqs):

    scored = score_candidates(enzyme_name, record_org, names, orgs)
    order = sorted(range(len(names)), key=lambda j: scored[j][0], reverse=True)
    best, second = order[0], order[1]
    best_score, second_score = scored[best][0], scored[second][0]
    margin = best_score - second_score

    if best_score <= 0:
        return None, "no_name_match", best_score, margin
    if margin < MIN_MARGIN:
        tied = [j for j in order if best_score - scored[j][0] < MIN_MARGIN]
        if len({seqs[j] for j in tied}) == 1:
            return best, "identical_sequence", best_score, margin
        return None, "ambiguous", best_score, margin
    if not scored[best][1]:
        return None, "weak_evidence", best_score, margin
    return best, "name_match", best_score, margin


# For single-ID papers: does the record name actually match the UniProt name?
def name_evidence(enzyme_name, uniprot_name):
    if contradicts(identifiers(enzyme_name), identifiers(uniprot_name)):
        return "contradicts"
    shared = tokenize(enzyme_name) & tokenize(uniprot_name)
    if any(not is_weak(t) for t in shared):
        return "strong"
    return "weak" if shared else "none"


# Affinity tags implied by protocol text (imidazole -> His, glutathione -> GST, ...)
def text_tags(text, tags=None):
    text = HIS_PROTEASE_RE.sub(" ", PROTEASE_CLAUSE_RE.sub(" ", text or ""))
    return {tag for tag, rx in TAG_TEXT_RES.items() if (tags is None or tag in tags) and rx.search(text)}


# Tags implied by the vector (pET-28 -> His, pGEX -> GST, pMAL -> MBP, ...)
def plasmid_tags(plasmid):
    tags = {tag for tag, rx in PLASMID_TAG_RES if rx.search(plasmid or "")}
    return tags - {"His?"} if "His" in tags else tags


# Combine text, name and plasmid evidence into one tag (elution text has priority)
def assign_tag(elution, lysis, desalting, enzyme_name, plasmid):
    sources = {
        "elution": text_tags(elution),
        "lysis_desalting": text_tags(lysis, {"His"}) | text_tags(desalting, {"His", "GST", "MBP", "Strep"}),
        "name": {tag for tag, rx in TAG_NAME_RES.items() if rx.search(enzyme_name or "")},
        "plasmid": plasmid_tags(plasmid),
    }
    tag = "unknown"
    for src in ["elution", "lysis_desalting", "name", "plasmid"]:
        found = sources[src] - {"His?"}
        if found:
            tag = "+".join(sorted(found))
            break
    chosen = set(tag.split("+"))
    agree = [src for src, found in sources.items()
             if found and (chosen <= {t.rstrip("?") for t in found})]
    conflict = any(found and not ({t.rstrip("?") for t in found} & chosen)
                   for src, found in sources.items()) if tag != "unknown" else False
    return {
        "tag": tag,
        "tag_source": ",".join(agree) if tag != "unknown" else "",
        "tag_conflict": conflict,
        "tag_elution": "+".join(sorted(sources["elution"])),
        "tag_lysis_desalting": "+".join(sorted(sources["lysis_desalting"])),
        "tag_name": "+".join(sorted(sources["name"])),
        "tag_plasmid": "+".join(sorted(sources["plasmid"])),
    }


# Flatten proteins.json into protocol records and pair each with a sequence
def parse_proteins_json(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    records, unresolved = [], []
    n_no_protocol = 0

    for pmid, content in data.items():
        if not isinstance(content, dict):
            continue
        ids = content.get("Uniprot_IDS", [])
        names = content.get("Protein_names", [])
        orgs = content.get("Organisms", [])
        seqs = content.get("Sequences", [])
        groups = ";".join(content.get("groups", []) or [])
        family_numbers = {}
        for protein in content.get("proteins", []):
            for stem, suf in numbered_identifiers(clean_text(protein.get("enzyme_name"))):
                family_numbers.setdefault(stem, set()).add(suf)

        for i, protein in enumerate(content.get("proteins", [])):
            steps = {step: clean_text(protein.get(field)) for step, field in STEP_FIELDS.items()}
            if not any(steps.values()):
                n_no_protocol += 1
                continue

            enzyme_name = clean_text(protein.get("enzyme_name"))
            row = {
                "record_id": f"{pmid}_{i}",
                "pmid": str(pmid),
                "protein_index": i,
                "enzyme_name": clean_text(enzyme_name),
                **{field: clean_text(protein.get(field)) for field in META_FIELDS},
                **steps,
                "paper_groups": groups,
                "paper_n_uniprot_ids": len(ids),
                "positional_uniprot_id": ids[i] if i < len(ids) else (ids[0] if len(ids) == 1 else ""),
                "is_complex": bool(COMPLEX_RE.search(str(enzyme_name or ""))),
                "construct_hint": bool(CONSTRUCT_RE.search(str(enzyme_name or ""))),
            }

            if GROUP_RE.search(enzyme_name) and not VARIANTS_RE.search(enzyme_name):
                j, method, score, margin = None, "group_of_proteins", 0.0, 0.0
            else:
                j, method, score, margin = pair_record(enzyme_name, protein.get("organism_source"),
                                                       ids, names, orgs, seqs, family_numbers)
            if j is not None and not seqs[j]:
                j, method = None, "empty_sequence"
            if j is None:
                candidates = " | ".join(f"{u}: {n}" for u, n in zip(ids, names))
                unresolved.append({**row, "reason": method, "match_score": round(score, 3),
                                   "match_margin": round(margin, 3), "candidates": candidates})
                continue

            seq = seqs[j]
            assert SEQUENCE_RE.fullmatch(seq), f"{row['record_id']}: non amino-acid characters in sequence"
            evidence = name_evidence(enzyme_name, names[j])
            row.update({
                "uniprot_id": ids[j],
                "sequence": seq,
                "seq_len": len(seq),
                "uniprot_protein_name": names[j],
                "organism": orgs[j],
                "expression_host": row.pop("expression_strain"),
                "match_method": method,
                "match_score": round(score, 3),
                "match_margin": round(margin, 3),
                "name_evidence": evidence,
                "flag_single_id_name_mismatch": method == "single_id" and evidence != "strong",
                "organism_match": bool(species(protein.get("organism_source")))
                                  and species(protein.get("organism_source")) == species(orgs[j]),
                **assign_tag(row["elution"], row["lysis"], row["desalting"], enzyme_name, row["plasmid"]),
            })
            records.append(row)

    front = ["record_id", "pmid", "uniprot_id", "sequence", "seq_len", "lysis", "elution", "desalting",
             "tag", "tag_source", "plasmid", "expression_host", "organism",
             "match_method", "match_score", "match_margin", "name_evidence", "flag_single_id_name_mismatch",
             "enzyme_name", "uniprot_protein_name", "organism_source", "organism_match",
             "tag_conflict", "tag_elution", "tag_lysis_desalting", "tag_name", "tag_plasmid",
             "is_complex", "construct_hint", "positional_uniprot_id", "protein_index"]
    df = pd.DataFrame(records)
    df = df[front + [c for c in df.columns if c not in front]]
    df_unresolved = pd.DataFrame(unresolved)
    return df, df_unresolved, n_no_protocol


def name_key(enzyme_name):
    text = re.sub(r"\(.*?\)", " ", normalize(enzyme_name).lower())
    text = re.sub(r"\b(wild[- ]?type|wt|mutant|mutants|variant|variants|full[- ]?length|truncated|"
                  r"his\d*|\d*x?his|gst|mbp|flag|strep|sumo|tagged|tag|fusion|recombinant|protein|"
                  r"selenomethionine|semet|labeled|labelled)\b", " ", text)
    return re.sub(r"[^a-z0-9]", "", text)


def mass_kda(text):
    match = re.search(r"(\d+(?:\.\d+)?)\s*kda", str(text).lower())
    return float(match.group(1)) if match else None


# Flag records whose UniProt pairing is reliable enough to train on (records_trusted.csv)
def add_trust_columns(df):
    df = df.copy()
    df["name_key"] = df["enzyme_name"].map(name_key)

    seen = {}
    for row in df.itertuples():
        if len(row.name_key) >= 3:
            seen.setdefault(row.name_key, {}).setdefault(row.uniprot_id, set()).add(row.pmid)
    corroborated = {
        key for key, by_acc in seen.items()
        if len(by_acc) == 1 and len(next(iter(by_acc.values()))) >= 2
    }

    stated = df["molecular_weight"].map(mass_kda)
    mass_contradicts = stated.notna() & (stated / (df["seq_len"] * 0.110) < 0.6)

    name_ok = ~df["flag_single_id_name_mismatch"]
    rescued = df["name_key"].isin(corroborated) & ~name_ok

    df["trusted"] = (name_ok | rescued) & ~mass_contradicts
    df["trust_basis"] = trust_basis_labels(name_ok, rescued, mass_contradicts)
    return df


def trust_basis_labels(name_ok, rescued, mass_contradicts):
    basis = []
    for ok, resc, bad in zip(name_ok, rescued, mass_contradicts):
        if bad:
            basis.append("excluded:mass_mismatch")
        elif ok:
            basis.append("name_agrees")
        elif resc:
            basis.append("corroborated_across_papers")
        else:
            basis.append("excluded:name_unverified")
    return basis


def print_report(df, df_unresolved, n_no_protocol):
    total = len(df) + len(df_unresolved)
    print("=" * 70)
    print(f"Protocol records (≥1 of lysis/elution/desalting): {total}   (skipped {n_no_protocol} with none)")
    print(f"  paired:     {len(df):5d}  ({len(df) / total:.1%})")
    print(f"  unresolved: {len(df_unresolved):5d}  ({len(df_unresolved) / total:.1%})")
    print("\nPaired by method:")
    print(df["match_method"].value_counts().to_string())
    print("\nUnresolved by reason:")
    print(df_unresolved["reason"].value_counts().to_string())

    single = df[df["match_method"] == "single_id"]
    print("\nSingle-ID papers, name evidence (record name vs UniProt name):")
    print(single["name_evidence"].value_counts().to_string())

    multi = df[df["match_method"] != "single_id"]
    changed = multi[(multi["positional_uniprot_id"] != "") & (multi["positional_uniprot_id"] != multi["uniprot_id"])]
    print(f"\nMulti-ID papers: {len(multi)} paired; old positional mapping disagrees on {len(changed)} "
          f"({len(changed) / max(len(multi), 1):.1%}); {int((multi['positional_uniprot_id'] == '').sum())} "
          f"had no positional ID at all (dropped by v2)")

    print(f"\nUnique UniProt IDs: {df['uniprot_id'].nunique()}  |  "
          f"records per ID: mean {len(df) / df['uniprot_id'].nunique():.2f}, max {df['uniprot_id'].value_counts().max()}")
    for step in STEP_FIELDS:
        print(f"  records with {step:9s}: {int((df[step] != '').sum())}")
    short = df[df["seq_len"] <= 1000]
    clean = short[~short["flag_single_id_name_mismatch"]]
    print(f"  seq_len <= 1000: {len(short)} records ({len(short) / total:.1%} of protocol records), "
          f"{short['uniprot_id'].nunique()} unique IDs")
    print(f"  ... excluding flagged single-ID records: {len(clean)} records ({len(clean) / total:.1%}), "
          f"{clean['uniprot_id'].nunique()} unique IDs")

    print("\nTag (chosen):")
    print(df["tag"].value_counts().to_string())
    print("\nTag source (sources agreeing with the chosen tag):")
    print(df.loc[df["tag"] != "unknown", "tag_source"].value_counts().head(10).to_string())
    print(f"tag_conflict: {int(df['tag_conflict'].sum())} records")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build one-row-per-protocol dataset from proteins.json")
    parser.add_argument("--input", type=Path, default=RAW_DIR / "proteins.json")
    parser.add_argument("--outdir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    df, df_unresolved, n_no_protocol = parse_proteins_json(args.input)
    df = add_trust_columns(df)
    print_report(df, df_unresolved, n_no_protocol)

    trusted = df[df["trusted"]].drop(columns=["trusted"])
    print("\n" + "=" * 70)
    print("TRUSTED SET (records_trusted.csv — what training should read)")
    print(f"  rows:     {len(trusted)}  of {len(df)} paired  ({len(trusted) / len(df):.1%})")
    print(f"  proteins: {trusted['uniprot_id'].nunique()}")
    print(f"  basis:\n{trusted['trust_basis'].value_counts().to_string()}")
    excluded = df.loc[~df["trusted"], "trust_basis"].value_counts()
    print(f"  excluded:\n{excluded.to_string()}")
    counts = trusted["uniprot_id"].value_counts()
    print(f"  proteins with >1 protocol (multi-positive groups): {int((counts > 1).sum())}"
          f"  |  mean {len(trusted) / len(counts):.2f}, max {counts.max()}")
    for step in STEP_FIELDS:
        print(f"    non-empty {step:9s}: {int((trusted[step] != '').sum())}")
    short = trusted[trusted["seq_len"] <= 1000]
    print(f"  seq_len <= 1000: {len(short)} rows, {short['uniprot_id'].nunique()} proteins")
    print("=" * 70)

    args.outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.outdir / "records.csv", index=False)
    df_unresolved.to_csv(args.outdir / "records_unresolved.csv", index=False)
    trusted.to_csv(args.outdir / "records_trusted.csv", index=False)
    print(f"Wrote records.csv (all paired, with trusted/trust_basis), records_trusted.csv "
          f"and records_unresolved.csv to {args.outdir}")
