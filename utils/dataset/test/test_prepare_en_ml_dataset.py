"""
Tests for prepare_en_ml_dataset.py

Layout expected:
    prepare_en_ml_dataset.py
    tests/test_prepare_en_ml_dataset.py

Run:
    pip install pytest
    pytest -v tests/test_prepare_en_ml_dataset.py
"""

import csv
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "prepare_en_ml_dataset.py"
sys.path.insert(0, str(ROOT))
import prepare_en_ml_dataset as prep  # noqa: E402

PAIR_DIR = "eng_Latn-mal_Mlym"
VIRAMA, ZWJ = "്", "‍"

# Distinct, valid conversational pairs to build test corpora from
CONV = [
    ("Amma, shall we go for a movie tomorrow?", "അമ്മേ, നാളെ നമുക്ക് ഒരു സിനിമയ്ക്ക് പോകാമോ?"),
    ("I will call you in the evening.", "ഞാൻ വൈകുന്നേരം നിന്നെ വിളിക്കാം."),
    ("Where did you keep my keys?", "എന്റെ താക്കോൽ നീ എവിടെ വെച്ചു?"),
    ("Sir, could you please sign this form?", "സർ, ദയവായി ഈ ഫോമിൽ ഒപ്പിടാമോ?"),
    ("I am very hungry now.", "എനിക്ക് ഇപ്പോൾ നല്ല വിശപ്പുണ്ട്."),
]


def default_args(**overrides):
    args = Namespace(min_words=1, max_words=120, min_len_ratio=0.5,
                     max_len_ratio=3.0, min_script_ratio=0.8)
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def make_conv(n):
    """n unique valid pairs (suffix keeps every source distinct)."""
    return [(f"{CONV[i % len(CONV)][0]} #{i}", f"{CONV[i % len(CONV)][1]} #{i}") for i in range(n)]


def write_pairs(dir_, name, pairs):
    en, ml = dir_ / f"{name}.en", dir_ / f"{name}.ml"
    en.write_text("\n".join(p[0] for p in pairs) + "\n", encoding="utf-8")
    ml.write_text("\n".join(p[1] for p in pairs) + "\n", encoding="utf-8")
    return f"{en}:{ml}"


def run(*args, check=True):
    res = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)],
                         capture_output=True, text=True)
    if check:
        assert res.returncode == 0, res.stderr
    return res


def read_lines(path):
    return [l for l in Path(path).read_text(encoding="utf-8").split("\n") if l]


def read_split(out, split):
    if split == "test":
        d, s = out / "test", "test"
    else:
        d, s = out / split / PAIR_DIR, split
    return read_lines(d / f"{s}.eng_Latn"), read_lines(d / f"{s}.mal_Mlym")


# --------------------------------------------------------------------------- #
# Unit tests: normalization
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("old, new", [
    ("ണ" + VIRAMA + ZWJ, "ൺ"),  # ൺ
    ("ന" + VIRAMA + ZWJ, "ൻ"),  # ൻ
    ("ര" + VIRAMA + ZWJ, "ർ"),  # ർ
    ("ല" + VIRAMA + ZWJ, "ൽ"),  # ൽ
    ("ള" + VIRAMA + ZWJ, "ൾ"),  # ൾ
    ("ക" + VIRAMA + ZWJ, "ൿ"),  # ൿ
])
def test_chillu_converted_to_atomic(old, new):
    assert prep.normalize_ml(f"ഞാ{old} വരാം") == f"ഞാ{new} വരാം"


def test_old_and_new_chillu_become_identical():
    old_style = "ഞാന" + VIRAMA + ZWJ + " ഇപ്പോൾ വരുന്നു."
    new_style = "ഞാൻ ഇപ്പോൾ വരുന്നു."
    assert prep.normalize_ml(old_style) == new_style


def test_no_stray_zwj_left():
    assert ZWJ not in prep.normalize_ml("അവ" + ZWJ + "ൻ")


def test_virama_without_zwj_untouched():
    # conjuncts like ന്ന must not be turned into chillus
    assert prep.normalize_ml("എന്നെ") == "എന്നെ"


def test_whitespace_quotes_nbsp_bom():
    assert prep.normalize_en("﻿  “Hello”   ‘world’\t\n") == "\"Hello\" 'world'"


def test_nfc_applied():
    decomposed = "café"  # e + combining acute
    assert prep.normalize_en(decomposed) == "café"


# --------------------------------------------------------------------------- #
# Unit tests: filters
# --------------------------------------------------------------------------- #
def test_valid_pair_passes():
    en, ml = CONV[0]
    assert prep.check_pair(en, ml, default_args()) is None


@pytest.mark.parametrize("en, ml, reason", [
    ("", "എന്തോ", "empty"),
    ("Hello", "", "empty"),
    ("Same text", "Same text", "identical"),
    ("www.example.com", "https://example.com", "url_only"),
    ("ഞാൻ വരാം", "ഞാൻ വരാം.", "en_not_latin"),
    ("I said ഹലോ to him today", "ഞാൻ അവനോട് ഹലോ പറഞ്ഞു", "malayalam_in_en"),
    ("I will come.", "I will come today.", "ml_not_malayalam"),
])
def test_rejection_reasons(en, ml, reason):
    assert prep.check_pair(en, ml, default_args()) == reason


def test_too_long():
    en = " ".join(["word"] * 121)
    assert prep.check_pair(en, "ഒരു വാക്ക്", default_args()) == "too_long"


def test_too_short_respects_min_words():
    assert prep.check_pair("Hi", "ഹായ്", default_args(min_words=2)) == "too_short"
    assert prep.check_pair("Hi", "ഹായ്", default_args(min_words=1)) is None


def test_length_ratio_both_directions():
    long_ml = "ഇത് " * 40
    assert prep.check_pair("Okay then.", long_ml.strip(), default_args()).startswith("len_ratio")
    short_ml = "ശരി"
    long_en = "This is a fairly long English sentence with many words in it."
    assert prep.check_pair(long_en, short_ml, default_args()).startswith("len_ratio")


def test_dedup_key_ignores_case_and_punctuation():
    assert prep.dedup_key("Where are you?") == prep.dedup_key("where are you")
    assert prep.dedup_key("Where are you?") != prep.dedup_key("Where were you?")


# --------------------------------------------------------------------------- #
# End-to-end tests
# --------------------------------------------------------------------------- #
@pytest.fixture
def corpus(tmp_path):
    """200 valid in-domain pairs plus junk, general data and an exclude file."""
    good = make_conv(200)
    junk = [
        ("", "എന്തോ"),                                     # empty
        ("Hello", "Hello"),                                # identical
        ("I will come.", "I will come today."),            # ml not Malayalam
        (good[0][0].upper() + "!!", good[0][1]),            # duplicate source (case/punct)
        ("I am coming now.", "ഞാന" + VIRAMA + ZWJ + " ഇപ്പോൾ വരുന്നു."),  # valid, old chillu
    ]
    in_domain = write_pairs(tmp_path, "conv", good + junk)

    general = [(f"The river flows to the sea {i}.", f"നദി കടലിലേക്ക് ഒഴുകുന്നു {i}.") for i in range(500)]
    general_spec = write_pairs(tmp_path, "gen", general)

    excluded = [good[5][0], good[6][0]]
    excl = tmp_path / "exclude.en"
    excl.write_text("\n".join(excluded) + "\n", encoding="utf-8")

    return Namespace(dir=tmp_path, in_domain=in_domain, general=general_spec,
                     exclude=excl, excluded=excluded, good=good, general_src={g[0] for g in general})


def test_output_layout(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    for p in [f"train/{PAIR_DIR}/train.eng_Latn", f"train/{PAIR_DIR}/train.mal_Mlym",
              f"dev/{PAIR_DIR}/dev.eng_Latn", f"dev/{PAIR_DIR}/dev.mal_Mlym",
              "test/test.eng_Latn", "test/test.mal_Mlym", "rejected.tsv", "stats.json"]:
        assert (out / p).is_file(), p


def test_sizes_and_line_alignment(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--dev_size", 20, "--test_size", 30, "--out_dir", out)
    sizes = {}
    for split in ("train", "dev", "test"):
        en, ml = read_split(out, split)
        assert len(en) == len(ml), split
        sizes[split] = len(en)
    assert sizes["dev"] == 20 and sizes["test"] == 30
    # 200 good + 1 valid old-chillu pair = 201 kept in-domain
    assert sum(sizes.values()) == 201


def test_pairs_stay_aligned(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    expected = {prep.normalize_en(e): prep.normalize_ml(m) for e, m in corpus.good}
    for split in ("train", "dev", "test"):
        for e, m in zip(*read_split(out, split)):
            if e in expected:
                assert expected[e] == m, f"misaligned in {split}: {e}"


def test_no_overlap_between_splits(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    tr, dv, ts = (set(map(prep.dedup_key, read_split(out, s)[0])) for s in ("train", "dev", "test"))
    assert not (tr & dv) and not (tr & ts) and not (dv & ts)


def test_excluded_sentences_absent(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--exclude", corpus.exclude,
        "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    all_en = set()
    for s in ("train", "dev", "test"):
        all_en |= set(read_split(out, s)[0])
    for sent in corpus.excluded:
        assert sent not in all_en


def test_rejected_tsv_reasons(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--exclude", corpus.exclude,
        "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    with open(out / "rejected.tsv", encoding="utf-8") as f:
        reasons = [r["reason"] for r in csv.DictReader(f, delimiter="\t")]
    for r in ("empty", "identical", "ml_not_malayalam", "duplicate_source", "in_exclude_set"):
        assert r in reasons, r
    assert reasons.count("in_exclude_set") == 2


def test_chillu_normalized_in_output(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    all_ml = "\n".join(m for s in ("train", "dev", "test") for m in read_split(out, s)[1])
    assert ZWJ not in all_ml
    assert "ഞാൻ ഇപ്പോൾ വരുന്നു." in all_ml


def test_replay_only_in_train_with_correct_ratio(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--general_pairs", corpus.general,
        "--general_ratio", 0.25, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    tr_en, _ = read_split(out, "train")
    n_general = sum(e in corpus.general_src for e in tr_en)
    assert n_general > 0
    assert abs(n_general / len(tr_en) - 0.25) < 0.01
    for s in ("dev", "test"):
        assert not set(read_split(out, s)[0]) & corpus.general_src, f"replay leaked into {s}"


def test_no_replay_when_ratio_zero(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--general_pairs", corpus.general,
        "--general_ratio", 0, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    assert not set(read_split(out, "train")[0]) & corpus.general_src


def test_stats_match_files(corpus):
    out = corpus.dir / "out"
    run("--pairs", corpus.in_domain, "--general_pairs", corpus.general,
        "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    for s in ("train", "dev", "test"):
        assert stats[s] == len(read_split(out, s)[0])
    assert stats["train"] == stats["train_in_domain"] + stats["train_general_replay"]
    with open(out / "rejected.tsv", encoding="utf-8") as f:
        assert stats["rejected_total"] == sum(1 for _ in f) - 1


def test_same_seed_is_deterministic(corpus):
    a, b = corpus.dir / "a", corpus.dir / "b"
    for out in (a, b):
        run("--pairs", corpus.in_domain, "--seed", 7, "--dev_size", 20, "--test_size", 20, "--out_dir", out)
    for s in ("train", "dev", "test"):
        assert read_split(a, s) == read_split(b, s)


def test_different_seed_changes_split(corpus):
    a, b = corpus.dir / "a", corpus.dir / "b"
    run("--pairs", corpus.in_domain, "--seed", 1, "--dev_size", 20, "--test_size", 20, "--out_dir", a)
    run("--pairs", corpus.in_domain, "--seed", 2, "--dev_size", 20, "--test_size", 20, "--out_dir", b)
    assert read_split(a, "test") != read_split(b, "test")


def test_tsv_input_with_custom_columns(tmp_path):
    tsv = tmp_path / "data.tsv"
    rows = make_conv(30)
    tsv.write_text("english\tmalayalam\n" + "\n".join(f"{e}\t{m}" for e, m in rows) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    run("--tsv", tsv, "--en_col", "english", "--ml_col", "malayalam",
        "--dev_size", 5, "--test_size", 5, "--out_dir", out)
    assert sum(len(read_split(out, s)[0]) for s in ("train", "dev", "test")) == 30


def test_small_dataset_falls_back_to_10_percent(tmp_path):
    spec = write_pairs(tmp_path, "small", make_conv(20))
    out = tmp_path / "out"
    res = run("--pairs", spec, "--dev_size", 300, "--test_size", 300, "--out_dir", out)
    assert "Only 20 in-domain pairs" in res.stdout
    assert len(read_split(out, "dev")[0]) == 2
    assert len(read_split(out, "test")[0]) == 2


def test_line_count_mismatch_fails(tmp_path):
    (tmp_path / "a.en").write_text("One.\nTwo.\nThree.\n", encoding="utf-8")
    (tmp_path / "a.ml").write_text("ഒന്ന്.\nരണ്ട്.\n", encoding="utf-8")
    res = run("--pairs", f"{tmp_path/'a.en'}:{tmp_path/'a.ml'}", "--out_dir", tmp_path / "out", check=False)
    assert res.returncode != 0
    assert "mismatch" in res.stderr


def test_missing_line_inside_file_fails(tmp_path):
    # Regression test: a missing line must not be hidden by trailing-newline handling
    (tmp_path / "b.en").write_text("One.\nTwo.\nThree.\n", encoding="utf-8")
    (tmp_path / "b.ml").write_text("ഒന്ന്.\nരണ്ട്.\n\n", encoding="utf-8")
    res = run("--pairs", f"{tmp_path/'b.en'}:{tmp_path/'b.ml'}", "--out_dir", tmp_path / "out", check=False)
    # ml has 3 lines (last one empty) and en has 3: counts match, so it runs,
    # and the empty translation is rejected instead of being paired with "Three."
    assert res.returncode == 0
    with open(tmp_path / "out" / "rejected.tsv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert any(r["reason"] == "empty" and r["en"] == "Three." for r in rows)


def test_files_without_final_newline_accepted(tmp_path):
    pairs = make_conv(12)
    (tmp_path / "c.en").write_text("\n".join(p[0] for p in pairs), encoding="utf-8")       # no final \n
    (tmp_path / "c.ml").write_text("\n".join(p[1] for p in pairs) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    run("--pairs", f"{tmp_path/'c.en'}:{tmp_path/'c.ml'}", "--dev_size", 1, "--test_size", 1, "--out_dir", out)
    assert sum(len(read_split(out, s)[0]) for s in ("train", "dev", "test")) == 12


def test_missing_tsv_columns_fails(tmp_path):
    tsv = tmp_path / "bad.tsv"
    tsv.write_text("src\ttgt\nHello there.\tഹലോ.\n", encoding="utf-8")
    res = run("--tsv", tsv, "--out_dir", tmp_path / "out", check=False)
    assert res.returncode != 0
    assert "need columns" in res.stderr


def test_no_input_fails(tmp_path):
    res = run("--out_dir", tmp_path / "out", check=False)
    assert res.returncode != 0
