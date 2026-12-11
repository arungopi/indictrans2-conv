"""
Prepare an English-Malayalam parallel dataset for LoRA fine-tuning IndicTrans2
with train_lora.py.

What it does
  1. Reads your parallel data (pairs of line-aligned files and/or TSV files)
  2. Cleans:  Unicode NFC, whitespace, Malayalam chillu normalization
  3. Filters: empty / identical / wrong-script / too long / bad length ratio /
              duplicates / sentences that appear in your test sets (--exclude)
  4. Splits in-domain data into train / dev / test (no source sentence shared
     between splits)
  5. Optionally mixes general-domain "replay" data into TRAIN only, to avoid
     forgetting
  6. Writes the folder layout train_lora.py expects, plus test files for
     compare_base_vs_lora.py, a rejected.tsv and a stats.json

Example
  python prepare_en_ml_dataset.py \
      --pairs my_conv.en:my_conv.ml \
      --tsv  extra_dialogues.tsv \
      --general_pairs bpcc_sample.en:bpcc_sample.ml --general_ratio 0.25 \
      --exclude in22conv.eng_Latn flores_devtest.eng_Latn \
      --dev_size 300 --test_size 300 \
      --out_dir en-ml-conv

Output
  en-ml-conv/
    train/eng_Latn-mal_Mlym/train.eng_Latn, train.mal_Mlym
    dev/eng_Latn-mal_Mlym/dev.eng_Latn,     dev.mal_Mlym
    test/test.eng_Latn, test.mal_Mlym
    rejected.tsv, stats.json
"""

import os
import re
import csv
import sys
import json
import random
import argparse
import unicodedata
from collections import Counter

SRC_LANG, TGT_LANG = "eng_Latn", "mal_Mlym"

# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
VIRAMA, ZWJ, ZWNJ = "്", "‍", "‌"
# Old-style chillu (consonant + virama + ZWJ) -> atomic chillu (Unicode 5.1+).
# Both render the same, but string metrics and dedup see them as different text.
CHILLU_MAP = {
    "ണ" + VIRAMA + ZWJ: "ൺ",  # ണ് -> ൺ
    "ന" + VIRAMA + ZWJ: "ൻ",  # ന് -> ൻ
    "ര" + VIRAMA + ZWJ: "ർ",  # ര് -> ർ
    "ല" + VIRAMA + ZWJ: "ൽ",  # ല് -> ൽ
    "ള" + VIRAMA + ZWJ: "ൾ",  # ള് -> ൾ
    "ക" + VIRAMA + ZWJ: "ൿ",  # ക് -> ൿ
}
_CHILLU_RE = re.compile("|".join(map(re.escape, CHILLU_MAP)))
_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")


def normalize_common(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ").replace("﻿", "")
    # curly quotes -> straight (the original repo README warns about quotes)
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"}))
    return _WS_RE.sub(" ", text).strip()


def normalize_ml(text):
    text = normalize_common(text)
    text = _CHILLU_RE.sub(lambda m: CHILLU_MAP[m.group(0)], text)
    # stray ZWJ left after chillu conversion carries no meaning
    return text.replace(ZWJ, "")


def normalize_en(text):
    return normalize_common(text)


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def is_ml_char(c):
    return "ഀ" <= c <= "ൿ"


def is_latin_letter(c):
    return c.isalpha() and c.isascii()


def script_ratio(text, pred):
    letters = [c for c in text if c.isalpha() or is_ml_char(c)]
    if not letters:
        return 0.0
    return sum(pred(c) for c in letters) / len(letters)


def check_pair(en, ml, args):
    """Return None if the pair is OK, otherwise a short rejection reason."""
    if not en or not ml:
        return "empty"
    if en == ml:
        return "identical"
    if _URL_RE.fullmatch(en) or _URL_RE.fullmatch(ml):
        return "url_only"
    if script_ratio(en, is_latin_letter) < args.min_script_ratio:
        return "en_not_latin"
    if any(is_ml_char(c) for c in en):
        return "malayalam_in_en"
    if script_ratio(ml, is_ml_char) < args.min_script_ratio:
        return "ml_not_malayalam"
    n_en = len(en.split())
    if n_en < args.min_words:
        return "too_short"
    if n_en > args.max_words or len(ml.split()) > args.max_words:
        return "too_long"
    ratio = len(ml) / max(1, len(en))
    if not (args.min_len_ratio <= ratio <= args.max_len_ratio):
        return f"len_ratio_{ratio:.2f}"
    return None


def dedup_key(text):
    """Key for duplicate/overlap detection: case- and punctuation-insensitive."""
    return re.sub(r"[^\w]", "", text.lower())


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def read_pairs_files(spec):
    try:
        en_path, ml_path = spec.split(":")
    except ValueError:
        sys.exit(f"--pairs expects EN_FILE:ML_FILE, got {spec!r}")
    with open(en_path, encoding="utf-8") as f:
        en = f.read().split("\n")
    with open(ml_path, encoding="utf-8") as f:
        ml = f.read().split("\n")
    # Drop only the empty element produced by the file's final newline.
    # (The previous version popped empty lines until the counts matched, which
    # hid a genuinely missing line and silently misaligned the pairs.)
    if en and en[-1] == "":
        en.pop()
    if ml and ml[-1] == "":
        ml.pop()
    if len(en) != len(ml):
        sys.exit(f"Line count mismatch: {en_path} has {len(en)}, {ml_path} has {len(ml)}")
    return list(zip(en, ml))


def read_tsv(path, en_col, ml_col):
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters="\t,") if sample else csv.excel_tab
        reader = csv.DictReader(f, dialect=dialect)
        if en_col not in reader.fieldnames or ml_col not in reader.fieldnames:
            sys.exit(f"{path}: need columns '{en_col}' and '{ml_col}', found {reader.fieldnames}")
        for row in reader:
            out.append((row[en_col] or "", row[ml_col] or ""))
    return out


def clean_source(raw_pairs, origin, args, rejected):
    kept = []
    for i, (en, ml) in enumerate(raw_pairs):
        en_n, ml_n = normalize_en(en), normalize_ml(ml)
        reason = check_pair(en_n, ml_n, args)
        if reason:
            rejected.append((origin, i + 1, reason, en.strip(), ml.strip()))
        else:
            kept.append((en_n, ml_n))
    return kept


def dedup(pairs, origin, seen, rejected, exclude_keys):
    """Drop exact duplicates, repeated sources, and test-set overlaps."""
    out = []
    for en, ml in pairs:
        k = dedup_key(en)
        if k in exclude_keys:
            rejected.append((origin, "-", "in_exclude_set", en, ml))
        elif k in seen:
            rejected.append((origin, "-", "duplicate_source", en, ml))
        else:
            seen.add(k)
            out.append((en, ml))
    return out


def write_split(pairs, folder, split):
    os.makedirs(folder, exist_ok=True)
    for idx, lang in ((0, SRC_LANG), (1, TGT_LANG)):
        with open(os.path.join(folder, f"{split}.{lang}"), "w", encoding="utf-8") as f:
            f.write("\n".join(p[idx] for p in pairs) + "\n")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", nargs="*", default=[], help="in-domain EN_FILE:ML_FILE (line-aligned)")
    p.add_argument("--tsv", nargs="*", default=[], help="in-domain TSV/CSV files with en/ml columns")
    p.add_argument("--en_col", default="en")
    p.add_argument("--ml_col", default="ml")
    p.add_argument("--general_pairs", nargs="*", default=[],
                   help="general-domain EN_FILE:ML_FILE used only as replay data in train")
    p.add_argument("--general_ratio", type=float, default=0.25,
                   help="replay data as a share of the final train set (0 = none)")
    p.add_argument("--exclude", nargs="*", default=[],
                   help="English files of test sets (IN22-Conv, FLORES, ...) to keep out of all splits")
    p.add_argument("--dev_size", type=int, default=300)
    p.add_argument("--test_size", type=int, default=300)
    p.add_argument("--min_words", type=int, default=1)
    p.add_argument("--max_words", type=int, default=120)
    p.add_argument("--min_len_ratio", type=float, default=0.5, help="len(ml chars)/len(en chars)")
    p.add_argument("--max_len_ratio", type=float, default=3.0)
    p.add_argument("--min_script_ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    if not args.pairs and not args.tsv:
        sys.exit("Give at least one in-domain source with --pairs or --tsv")

    rng = random.Random(args.seed)
    rejected = []

    exclude_keys = set()
    for path in args.exclude:
        with open(path, encoding="utf-8") as f:
            exclude_keys |= {dedup_key(normalize_en(l)) for l in f if l.strip()}

    # In-domain
    seen = set()
    in_domain = []
    for spec in args.pairs:
        raw = read_pairs_files(spec)
        in_domain += dedup(clean_source(raw, spec, args, rejected), spec, seen, rejected, exclude_keys)
    for path in args.tsv:
        raw = read_tsv(path, args.en_col, args.ml_col)
        in_domain += dedup(clean_source(raw, path, args, rejected), path, seen, rejected, exclude_keys)

    rng.shuffle(in_domain)
    n = len(in_domain)
    dev_size, test_size = args.dev_size, args.test_size
    if dev_size + test_size >= n:
        # small data: keep ~10% each for dev/test, at least 1 each
        dev_size = test_size = max(1, n // 10)
        print(f"! Only {n} in-domain pairs: using dev={dev_size}, test={test_size}")
    test = in_domain[:test_size]
    dev = in_domain[test_size:test_size + dev_size]
    train_in = in_domain[test_size + dev_size:]

    # General-domain replay (train only)
    train_general = []
    if args.general_pairs and args.general_ratio > 0:
        pool = []
        for spec in args.general_pairs:
            raw = read_pairs_files(spec)
            pool += dedup(clean_source(raw, spec, args, rejected), spec, seen, rejected, exclude_keys)
        want = int(len(train_in) * args.general_ratio / (1 - args.general_ratio))
        rng.shuffle(pool)
        train_general = pool[:want]
        if len(pool) < want:
            print(f"! Wanted {want} general pairs, only {len(pool)} available")

    train = train_in + train_general
    rng.shuffle(train)

    # Write
    pair_dir = f"{SRC_LANG}-{TGT_LANG}"
    write_split(train, os.path.join(args.out_dir, "train", pair_dir), "train")
    write_split(dev, os.path.join(args.out_dir, "dev", pair_dir), "dev")
    write_split(test, os.path.join(args.out_dir, "test"), "test")

    with open(os.path.join(args.out_dir, "rejected.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["source", "line", "reason", "en", "ml"])
        w.writerows(rejected)

    reasons = Counter(r[2] if not r[2].startswith("len_ratio") else "len_ratio" for r in rejected)
    stats = {
        "train": len(train), "train_in_domain": len(train_in), "train_general_replay": len(train_general),
        "dev": len(dev), "test": len(test),
        "rejected_total": len(rejected), "rejected_by_reason": dict(reasons.most_common()),
        "avg_en_words_train": round(sum(len(e.split()) for e, _ in train) / max(1, len(train)), 1),
    }
    with open(os.path.join(args.out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\nWrote {args.out_dir}/  ->  pass --data_dir {args.out_dir} --tgt_lang_list {TGT_LANG} to train_lora.py")
    if len(train_in) < 1000:
        print("! Fewer than 1000 in-domain training pairs: expect only small gains from LoRA.")


if __name__ == "__main__":
    main()
