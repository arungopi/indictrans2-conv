"""
Compare the IndicTrans2 base model with the same model + your LoRA adapter.

Both systems translate the SAME held-out test set (never lines from train/),
then the script reports:
  1. Automatic metrics: chrF++ (primary), BLEU, and optionally COMET
  2. Paired bootstrap significance: is the LoRA gain real or noise?
  3. Optional gender-agreement check for first-person Hindi verbs
  4. Per-sentence wins/losses (CSV) and a blind A/B sheet for human review

Run it once on your conversational test set and once on a general test set
(e.g. FLORES-200 devtest) to check the adapter didn't hurt general quality.

Example (Colab):
  python compare_base_vs_lora.py \
      --lora_dir trained-lora \
      --src_file test/test.eng_Latn --ref_file test/test.hin_Deva \
      --gender_file test/test.gender \
      --comet --out_dir eval-conv
"""

import os
import re
import csv
import json
import random
import argparse

import numpy as np
from sacrebleu.metrics import BLEU, CHRF


# --------------------------------------------------------------------------- #
# Translation
# --------------------------------------------------------------------------- #
def load_models(base_model, lora_dir, device):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, lora_dir)
    model = model.to(device)
    if device == "cuda":
        model.half()
    model.eval()
    return tokenizer, model


def translate(sents, model, tokenizer, ip, src_lang, tgt_lang, device,
              batch_size=16, num_beams=5, max_length=256):
    import torch

    out = []
    for i in range(0, len(sents), batch_size):
        batch = ip.preprocess_batch(sents[i:i + batch_size], src_lang=src_lang, tgt_lang=tgt_lang)
        inputs = tokenizer(batch, truncation=True, padding="longest",
                           return_tensors="pt", return_attention_mask=True).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, use_cache=True, min_length=0,
                                 max_length=max_length, num_beams=num_beams,
                                 num_return_sequences=1)
        dec = tokenizer.batch_decode(gen, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=True)
        out += ip.postprocess_batch(dec, lang=tgt_lang)
        print(f"   {min(i + batch_size, len(sents))}/{len(sents)}", end="\r")
    print()
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
CHRFPP = CHRF(word_order=2)
BLEU_M = BLEU()


def corpus_scores(hyps, refs):
    return {
        "chrF++": CHRFPP.corpus_score(hyps, [refs]).score,
        "BLEU": BLEU_M.corpus_score(hyps, [refs]).score,
    }


def paired_bootstrap(hyps_a, hyps_b, refs, n=1000, seed=12345):
    """Resample the test set n times; count how often B (LoRA) beats A (base)
    on corpus chrF++. p-value = share of samples where B is NOT better."""
    rng = np.random.default_rng(seed)
    N = len(refs)
    # chrF is built from n-gram statistics, so corpus score of a resample can be
    # computed exactly by summing per-sentence statistics.
    stats_a = np.array([CHRFPP._extract_corpus_statistics([h], [[r]]) for h, r in zip(hyps_a, refs)]).squeeze(1)
    stats_b = np.array([CHRFPP._extract_corpus_statistics([h], [[r]]) for h, r in zip(hyps_b, refs)]).squeeze(1)
    wins_b, deltas = 0, []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        sa = CHRFPP._compute_score_from_stats(stats_a[idx].sum(0).tolist()).score
        sb = CHRFPP._compute_score_from_stats(stats_b[idx].sum(0).tolist()).score
        deltas.append(sb - sa)
        wins_b += sb > sa
    deltas = np.array(deltas)
    return {
        "delta_mean": float(deltas.mean()),
        "delta_95ci": [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
        "p_value": float(1 - wins_b / n),
    }


def try_comet(srcs, hyps_a, hyps_b, refs, batch_size=16):
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        print(" | > COMET skipped: pip install unbabel-comet")
        return None
    import torch
    ckpt = download_model("Unbabel/wmt22-comet-da")
    m = load_from_checkpoint(ckpt)
    gpus = 1 if torch.cuda.is_available() else 0
    res = {}
    for name, hyps in [("base", hyps_a), ("lora", hyps_b)]:
        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
        res[name] = float(m.predict(data, batch_size=batch_size, gpus=gpus).system_score)
    return res


# --------------------------------------------------------------------------- #
# Gender agreement (heuristic)
# --------------------------------------------------------------------------- #
# First-person-only Hindi markers: "...ी/ई हूँ" vs "...ा/आ हूँ" (रही हूँ / रहा हूँ,
# करती हूँ / करता हूँ, आई हूँ / आया हूँ) and the 1st-person future -ऊँगी / -ऊँगा.
# Past tense थी/था is skipped because it is also 3rd person. Heuristic only:
# sentences with no marker (or both) are not scored.
FEM = re.compile(r"(ी|ई)\s+(हूँ|हूं)|(ूँ|ूं|ऊँ|ऊं)गी")
MASC = re.compile(r"(ा|आ)\s+(हूँ|हूं)|(ूँ|ूं|ऊँ|ऊं)गा")


def gender_of(text):
    f, m = bool(FEM.search(text)), bool(MASC.search(text))
    if f and not m:
        return "f"
    if m and not f:
        return "m"
    return None  # no marker or mixed


def gender_accuracy(hyps, genders):
    correct = total = 0
    for h, g in zip(hyps, genders):
        if g not in ("f", "m"):
            continue
        pred = gender_of(h)
        if pred is None:
            continue
        total += 1
        correct += pred == g
    return {"accuracy": correct / total if total else None, "n_scored": total}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="ai4bharat/indictrans2-en-indic-dist-200M")
    p.add_argument("--lora_dir", required=True)
    p.add_argument("--src_file", required=True)
    p.add_argument("--ref_file", required=True)
    p.add_argument("--gender_file", help="optional: one of f / m / - per line (speaker gender)")
    p.add_argument("--src_lang", default="eng_Latn")
    p.add_argument("--tgt_lang", default="hin_Deva")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_beams", type=int, default=5)
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--comet", action="store_true")
    p.add_argument("--out_dir", default="eval")
    args = p.parse_args()

    import torch
    from IndicTransToolkit.processor import IndicProcessor

    os.makedirs(args.out_dir, exist_ok=True)
    srcs, refs = read_lines(args.src_file), read_lines(args.ref_file)
    assert len(srcs) == len(refs), "src and ref files differ in length"
    genders = read_lines(args.gender_file) if args.gender_file else None
    if genders:
        assert len(genders) == len(srcs), "gender file differs in length"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_models(args.base_model, args.lora_dir, device)
    ip = IndicProcessor(inference=True)

    # Same weights, same decoding settings; only the adapter is switched.
    print(" | > Translating with BASE (adapter disabled) ...")
    with model.disable_adapter():
        base = translate(srcs, model, tokenizer, ip, args.src_lang, args.tgt_lang,
                         device, args.batch_size, args.num_beams)
    print(" | > Translating with LoRA ...")
    lora = translate(srcs, model, tokenizer, ip, args.src_lang, args.tgt_lang,
                     device, args.batch_size, args.num_beams)

    for name, hyps in [("base", base), ("lora", lora)]:
        with open(os.path.join(args.out_dir, f"hyp.{name}.{args.tgt_lang}"), "w", encoding="utf-8") as f:
            f.write("\n".join(hyps) + "\n")

    report = {
        "n_sentences": len(srcs),
        "identical_outputs": sum(b == l for b, l in zip(base, lora)),
        "base": corpus_scores(base, refs),
        "lora": corpus_scores(lora, refs),
        "bootstrap_chrF++": paired_bootstrap(base, lora, refs, n=args.n_bootstrap),
    }
    if genders:
        report["gender_base"] = gender_accuracy(base, genders)
        report["gender_lora"] = gender_accuracy(lora, genders)
    if args.comet:
        report["COMET"] = try_comet(srcs, base, lora, refs)

    # Per-sentence comparison, biggest LoRA losses first (look at these!)
    rows = []
    for i, (s, r, b, l) in enumerate(zip(srcs, refs, base, lora)):
        cb = CHRFPP.sentence_score(b, [r]).score
        cl = CHRFPP.sentence_score(l, [r]).score
        rows.append({"id": i, "delta": round(cl - cb, 2), "chrF_base": round(cb, 2),
                     "chrF_lora": round(cl, 2), "src": s, "ref": r, "base": b, "lora": l})
    rows.sort(key=lambda x: x["delta"])
    with open(os.path.join(args.out_dir, "per_sentence.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Blind A/B sheet: system order randomized per row; key kept separately.
    rng = random.Random(0)
    blind, key = [], []
    for i, (s, b, l) in enumerate(zip(srcs, base, lora)):
        if b == l:
            continue  # nothing to judge
        swap = rng.random() < 0.5
        a_txt, b_txt = (l, b) if swap else (b, l)
        blind.append({"id": i, "source": s, "A": a_txt, "B": b_txt,
                      "better (A/B/same)": "", "gender correct A (y/n)": "",
                      "gender correct B (y/n)": "", "notes": ""})
        key.append({"id": i, "A": "lora" if swap else "base", "B": "base" if swap else "lora"})
    if blind:
        with open(os.path.join(args.out_dir, "blind_ab.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(blind[0].keys()))
            w.writeheader()
            w.writerows(blind)
        with open(os.path.join(args.out_dir, "blind_ab_key.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "A", "B"])
            w.writeheader()
            w.writerows(key)

    with open(os.path.join(args.out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Console summary
    bs = report["bootstrap_chrF++"]
    print("\n================ BASE vs LoRA ================")
    print(f"Sentences: {report['n_sentences']}   identical outputs: {report['identical_outputs']}")
    for m in ("chrF++", "BLEU"):
        print(f"{m:7s} base {report['base'][m]:6.2f}   lora {report['lora'][m]:6.2f}   "
              f"delta {report['lora'][m] - report['base'][m]:+.2f}")
    if report.get("COMET"):
        c = report["COMET"]
        print(f"COMET   base {c['base']:.4f}  lora {c['lora']:.4f}  delta {c['lora'] - c['base']:+.4f}")
    print(f"chrF++ delta 95% CI [{bs['delta_95ci'][0]:+.2f}, {bs['delta_95ci'][1]:+.2f}]  "
          f"p = {bs['p_value']:.3f}  ->  "
          f"{'significant' if bs['p_value'] < 0.05 else 'NOT significant'} at 0.05")
    if genders:
        gb, gl = report["gender_base"], report["gender_lora"]
        fmt = lambda g: "n/a" if g["accuracy"] is None else f"{g['accuracy']:.1%} (n={g['n_scored']})"
        print(f"Gender agreement  base {fmt(gb)}   lora {fmt(gl)}")
    print(f"\nFiles in {args.out_dir}/: report.json, per_sentence.csv, blind_ab.csv, blind_ab_key.csv, hyp.*")


if __name__ == "__main__":
    main()
