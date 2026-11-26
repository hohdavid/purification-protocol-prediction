# Standalone summary of affinity tags (His, GST, MBP, ...) found in records.csv.

import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

TAG_WORDS = {
    "His": ["imidazole", "ni-nta", "ninta", "ni2+", "ni(ii)", "nickel", "talon", "cobalt", "co2+", "imac",
            "histrap", "his-trap", "his tag", "his-tag", "histidine", "hexahistidine", "his6", "his8", "his10",
            "6xhis", "8xhis", "10xhis", "his-select", "chelating sepharose", "ni-sepharose", "ni-ida"],
    "GST": ["glutathione", "gst", "gstrap", "gs-trap", "gsh"],
    "MBP": ["maltose", "amylose", "mbp"],
    "Strep": ["desthiobiotin", "strep-tactin", "streptactin", "strep-tag", "strep tag", "strepii", "strep-ii",
              "twin-strep"],
    "FLAG": ["flag", "dykddddk", "anti-flag"],
    "SUMO": ["sumo", "ulp1", "smt3"],
    "Other": ["ha-tag", "anti-ha", "myc-tag", "anti-myc", "chitin", "intein", "calmodulin", "tap-tag",
              "igg sepharose", "s-tag", "protein a"],
}
LYSIS_WORDS = {"His": ["imidazole", "ni-nta", "ninta", "ni2+", "talon", "histrap", "nickel"]}

PLASMID_FAMILIES = [
    ("SUMO", r"p\w*sumo|psmt3"),
    ("GST", r"pgex|pet-?4[12]|pdest-?(?:15|24)"),
    ("MBP", r"pmal|petm-?41|phmgwa|pdest-?566"),
    ("Strep", r"pask-?iba|pstrep"),
    ("FLAG", r"p3?x?flag"),
    ("His", r"pet-?(?:14|15|16|19|28|30|32|46)|petm-?11|pqe|pproex|ptrchis|pnic|pcold|prsf|pheta|pdest-?17"),
    ("none", r"pet-?(?:3|11)\b|puc\d|pbluescript"),
]
TAG_PRIORITY = ["His", "GST", "MBP", "Strep", "FLAG", "SUMO", "Other"]


def normalize(text):
    text = str(text or "").lower()
    text = text.replace("‑", "-").replace("–", "-").replace("×", "x")
    return re.sub(r"\s+", " ", text)


def _find(text, words):
    hits = []
    for word in words:
        if re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text):
            hits.append(word)
    return hits


def tags_in_text(text, word_map=TAG_WORDS):
    text = normalize(text)
    found = {}
    for tag, words in word_map.items():
        hits = _find(text, words)
        if hits:
            found[tag] = hits
    return found


def tags_in_plasmid(plasmid):
    text = normalize(plasmid)
    if not text:
        return {}
    found = tags_in_text(text)
    if found:
        return found
    for tag, pattern in PLASMID_FAMILIES:
        m = re.search(pattern, text)
        if m:
            return {tag: [m.group(0)]}
    return {}


# Tag from elution text first, then construct name, then plasmid
def derive_tag(elution="", enzyme_name="", plasmid="", lysis=""):
    by_source = [
        ("elution", tags_in_text(elution)),
        ("name", tags_in_text(enzyme_name)),
        ("plasmid", tags_in_plasmid(plasmid)),
        ("lysis", tags_in_text(lysis, LYSIS_WORDS)),
    ]
    by_source = [(src, found) for src, found in by_source if found]
    if not by_source:
        return "unknown", "", "", False

    def pick(found):
        tags = [t for t in TAG_PRIORITY if t in found]
        return tags[0] if tags else next(iter(found))

    chosen = ""
    for src, found in by_source:
        candidate = pick(found)
        if candidate != "none":
            chosen = candidate
            break
    if not chosen:
        return "none", by_source[0][0], f"{by_source[0][0]}: {by_source[0][1]['none'][0]}", False

    agree = [src for src, found in by_source if chosen in found]
    conflict = any(pick(found) not in (chosen, "none") for _, found in by_source)
    evidence = "; ".join(f"{src}: {', '.join(found[chosen])}" for src, found in by_source if chosen in found)
    return chosen, "+".join(agree), evidence, conflict


def add_tag_columns(df):
    derived = [
        derive_tag(elution=row.elution, enzyme_name=row.enzyme_name, plasmid=row.plasmid, lysis=row.lysis)
        for row in df.itertuples()
    ]
    df["tag"] = [d[0] for d in derived]
    df["tag_source"] = [d[1] for d in derived]
    df["tag_evidence"] = [d[2] for d in derived]
    df["tag_conflict"] = [d[3] for d in derived]
    return df


if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv(PROCESSED_DIR / "records.csv", keep_default_na=False)
    df = add_tag_columns(df)
    print(f"{len(df)} records")
    print("\ntag:")
    print(df["tag"].value_counts().to_string())
    print("\ntag_source (for tagged records):")
    print(df.loc[df["tag"] != "unknown", "tag_source"].value_counts().head(12).to_string())
    print(f"\nconflicting sources: {int(df['tag_conflict'].sum())}")
