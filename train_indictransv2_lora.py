"""
LoRA fine-tuning for IndicTrans2 (e.g. English -> Malayalam / Hindi).

What this script does
---------------------
1. Loads an IndicTrans2 checkpoint and attaches a small LoRA adapter to it
   (the original weights stay frozen; only the adapter is trained).
2. Reads parallel text from a folder laid out like this:

       <data_dir>/train/<src>-<tgt>/train.<src>   and   train.<tgt>
       <data_dir>/dev/<src>-<tgt>/dev.<src>       and   dev.<tgt>

   e.g.  en-ml-conv/train/eng_Latn-mal_Mlym/train.eng_Latn
         (prepare_en_ml_dataset.py produces exactly this layout)
3. Trains with the Hugging Face Seq2SeqTrainer, evaluating BLEU / chrF / chrF++
   on the dev set every `--eval_steps`, keeping the best checkpoint, and
   stopping early if the metric stops improving.
4. Saves ONLY the adapter weights to `--output_dir` (a few MB). To use it,
   load the base model and then PeftModel.from_pretrained(base, output_dir).

Typical call (English -> Malayalam on a T4 GPU)
-----------------------------------------------
    python train_lora.py \
        --model ai4bharat/indictrans2-en-indic-dist-200M \
        --src_lang_list eng_Latn --tgt_lang_list mal_Mlym \
        --data_dir en-ml-conv --output_dir trained-lora \
        --metric_for_best_model eval_chrFpp --greater_is_better --print_samples

Notes
-----
* Every option has a default suited to a few thousand sentence pairs on one
  small GPU. Scale `--max_steps` to your data (see the help text).
* A "step" is one optimizer update = batch_size x grad_accum_steps sentence pairs.
* `validate_and_fix_schedule()` corrects settings that would silently ruin a run
  (warmup longer than the run, evaluation that never happens, ...).
"""

import os
import argparse
import warnings

import pandas as pd
import torch
from datasets import Dataset
from sacrebleu.metrics import BLEU, CHRF
from peft import LoraConfig, get_peft_model
from IndicTransToolkit import IndicProcessor, IndicDataCollator

from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    EarlyStoppingCallback,
)

# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
# These are logged as eval_BLEU, eval_chrF and eval_chrFpp. For Indic languages
# prefer chrF++ for picking the best checkpoint: BLEU compares whole words, and
# agglutinative languages like Malayalam are punished harshly for one wrong suffix.
BLEU_METRIC = BLEU()
CHRF_METRIC = CHRF()
CHRFPP_METRIC = CHRF(word_order=2)  # word_order=2 turns chrF into chrF++

MAX_SEQ_LEN = 256  # tokens; longer sentences are truncated for training and generation


# --------------------------------------------------------------------------- #
# Command-line options
# --------------------------------------------------------------------------- #
def get_arg_parse():
    parser = argparse.ArgumentParser(
        description="LoRA fine-tuning for IndicTrans2",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- What to train on ---------------------------------------------------
    parser.add_argument("--model", type=str, required=True,
                        help="Hugging Face model id or local path, "
                             "e.g. ai4bharat/indictrans2-en-indic-dist-200M")
    parser.add_argument("--src_lang_list", type=str, required=True,
                        help="comma separated source language codes, e.g. eng_Latn")
    parser.add_argument("--tgt_lang_list", type=str, required=True,
                        help="comma separated target language codes, e.g. mal_Mlym")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="folder containing train/ and dev/ (layout in the file docstring)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="where checkpoints and the final adapter are written")

    # --- How long to train --------------------------------------------------
    # One step = one optimizer update = batch_size * grad_accum_steps sentence pairs.
    # Rule of thumb: max_steps ~ 3-5 passes over your data, e.g. 3000 pairs with an
    # effective batch of 32 is ~94 steps per pass -> about 300-500 steps is plenty.
    # Too many steps on little data overfits; early stopping then picks the best one.
    parser.add_argument("--max_steps", type=int, default=3000,
                        help="total optimizer updates (overrides --num_train_epochs)")
    parser.add_argument("--num_train_epochs", type=int, default=100,
                        help="ignored while --max_steps > 0; kept for compatibility")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="sentence pairs per GPU per forward pass (limited by GPU memory)")
    parser.add_argument("--grad_accum_steps", type=int, default=2,
                        help="forward passes whose gradients are summed before one update. "
                             "Effective batch = batch_size * grad_accum_steps (* number of GPUs). "
                             "If you run out of memory, halve --batch_size and double this.")

    # --- Evaluation / checkpoints ------------------------------------------
    parser.add_argument("--eval_steps", type=int, default=250,
                        help="evaluate on the dev set every N steps")
    parser.add_argument("--save_steps", type=int, default=250,
                        help="save a checkpoint every N steps (must be a multiple of --eval_steps)")
    parser.add_argument("--eval_num_beams", type=int, default=5,
                        help="beam size used when generating translations for evaluation. "
                             "Lower it (1-2) to make evaluation faster.")
    parser.add_argument("--metric_for_best_model", type=str, default="eval_loss",
                        help="metric that decides the best checkpoint: eval_loss, "
                             "eval_BLEU, eval_chrF or eval_chrFpp (recommended)")
    parser.add_argument("--greater_is_better", action="store_true",
                        help="set when a HIGHER metric is better (BLEU/chrF/chrF++). "
                             "Set automatically for those metrics.")
    parser.add_argument("--patience", type=int, default=5,
                        help="stop if the metric fails to improve for this many evaluations")
    parser.add_argument("--threshold", type=float, default=1e-3,
                        help="minimum change that counts as an improvement")
    parser.add_argument("--print_samples", action="store_true",
                        help="print example predictions vs references at every evaluation")
    parser.add_argument("--n_print_samples", type=int, default=10,
                        help="how many examples --print_samples shows")

    # --- Optimizer and learning-rate schedule ------------------------------
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                        help="peak learning rate (LoRA tolerates much higher values than full fine-tuning)")
    parser.add_argument("--lr_scheduler", type=str, default="cosine",
                        choices=["inverse_sqrt", "linear", "polynomial",
                                 "cosine", "constant", "constant_with_warmup"],
                        help="how the learning rate changes after warmup")
    # Warmup = the learning rate climbs from ~0 to its peak over the first N steps,
    # which keeps the first noisy updates from damaging the model. Keep it at
    # roughly 3-10% of --max_steps. Use EITHER warmup_steps OR warmup_ratio;
    # warmup_steps wins when both are set.
    parser.add_argument("--warmup_steps", type=int, default=100,
                        help="number of warmup steps (0 = use --warmup_ratio instead)")
    parser.add_argument("--warmup_ratio", type=float, default=0.0,
                        help="warmup as a fraction of --max_steps, e.g. 0.1")
    parser.add_argument("--optimizer", type=str, default="adamw_torch",
                        choices=["adam_hf", "adamw_torch", "adamw_torch_fused",
                                 "adamw_apex_fused", "adafactor"])
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.98)
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="gradients are clipped to this norm for stability")
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="dropout of the BASE model layers (separate from --lora_dropout)")

    # --- LoRA adapter -------------------------------------------------------
    parser.add_argument("--lora_r", type=int, default=16,
                        help="adapter rank: higher = more capacity and more trainable parameters")
    parser.add_argument("--lora_alpha", type=int, default=32,
                        help="scaling of the adapter output; alpha / r is the effective scale")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                        help="dropout inside the adapter; a regularizer against overfitting")
    parser.add_argument("--lora_target_modules", type=str,
                        default="q_proj,k_proj,v_proj,out_proj,fc1,fc2",
                        help="comma separated layer names that get an adapter. "
                             "Attention only = q_proj,k_proj,v_proj,out_proj; "
                             "adding fc1,fc2 (feed-forward layers) gives more capacity.")

    # --- Hardware / logging -------------------------------------------------
    # Match these to your machine. Free Colab has 2 CPU cores; more workers than
    # cores only slows data loading down.
    parser.add_argument("--num_workers", type=int, default=2,
                        help="data-loader worker processes during training")
    parser.add_argument("--num_proc", type=int, default=2,
                        help="processes used to tokenize the dataset once at startup")
    parser.add_argument("--report_to", type=str, default="none",
                        choices=["wandb", "tensorboard", "azure_ml", "none"])

    return parser


# --------------------------------------------------------------------------- #
# Safety checks on the training schedule
# --------------------------------------------------------------------------- #
def validate_and_fix_schedule(args):
    """Correct settings that would silently waste a training run.

    Each correction prints what it changed. The cases covered:
      * evaluation interval longer than the whole run (it would never evaluate,
        so "best checkpoint" selection and early stopping would do nothing)
      * save interval not a multiple of the evaluation interval (the Trainer
        refuses this when it must reload the best checkpoint)
      * warmup that is half the run or longer (the learning rate would stay
        close to zero for the entire run, so the adapter barely changes)
      * BLEU/chrF chosen as the metric without saying higher is better
    """
    if args.max_steps > 0 and args.eval_steps > args.max_steps:
        print(f" | > eval_steps ({args.eval_steps}) > max_steps ({args.max_steps}): "
              f"it would never evaluate. Setting eval_steps = save_steps = {args.max_steps}.")
        args.eval_steps = args.max_steps
        args.save_steps = args.max_steps

    if args.save_steps % args.eval_steps != 0:
        print(f" | > save_steps ({args.save_steps}) must be a multiple of eval_steps "
              f"({args.eval_steps}). Setting save_steps = eval_steps.")
        args.save_steps = args.eval_steps

    if args.max_steps > 0:
        # warmup_steps takes priority over warmup_ratio, as in the Trainer
        warmup = args.warmup_steps if args.warmup_steps > 0 else int(args.warmup_ratio * args.max_steps)
        if warmup >= args.max_steps // 2:
            new_warmup = max(1, int(0.1 * args.max_steps))
            print(f" | > warmup ({warmup}) is >= half of max_steps ({args.max_steps}); "
                  f"the adapter would barely train. Setting warmup_steps = {new_warmup}.")
            args.warmup_steps = new_warmup

    if not args.greater_is_better and any(m in args.metric_for_best_model for m in ("BLEU", "chrF")):
        print(" | > BLEU/chrF: higher is better. Setting greater_is_better = True.")
        args.greater_is_better = True


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def tokenize_batch(batch, tokenizer):
    """Turn a batch of text pairs into token ids (called by Dataset.map).

    Padding is NOT applied here; the data collator pads each batch to its own
    longest sentence, which wastes fewer tokens.
    """
    model_inputs = tokenizer(batch["sentence_SRC"], truncation=True,
                             padding=False, max_length=MAX_SEQ_LEN)
    # The target side uses the target-language tokenizer settings
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(batch["sentence_TGT"], truncation=True,
                           padding=False, max_length=MAX_SEQ_LEN)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def load_translation_dataset(data_dir, split, tokenizer, processor,
                             src_lang_list, tgt_lang_list, num_proc=2, seed=42):
    """Read <data_dir>/<split>/<src>-<tgt>/<split>.<lang> files into one tokenized Dataset.

    Every (source, target) language combination found in the lists is added, so
    several language pairs can be trained together. Source and target files must
    have the same number of lines (line N of one is the translation of line N of the other).
    """
    texts = {"sentence_SRC": [], "sentence_TGT": []}

    for src_lang in src_lang_list:
        for tgt_lang in tgt_lang_list:
            if src_lang == tgt_lang:
                continue

            folder = os.path.join(data_dir, split, f"{src_lang}-{tgt_lang}")
            src_path = os.path.join(folder, f"{split}.{src_lang}")
            tgt_path = os.path.join(folder, f"{split}.{tgt_lang}")
            if not os.path.exists(src_path) or not os.path.exists(tgt_path):
                raise FileNotFoundError(
                    f"Expected {split}.{src_lang} and {split}.{tgt_lang} in {folder}")

            with open(src_path, encoding="utf-8") as f:
                src_lines = f.readlines()
            with open(tgt_path, encoding="utf-8") as f:
                tgt_lines = f.readlines()

            # Misaligned files would silently teach wrong translations, so stop here
            if len(src_lines) != len(tgt_lines):
                raise ValueError(
                    f"{split}.{src_lang} has {len(src_lines)} lines but "
                    f"{split}.{tgt_lang} has {len(tgt_lines)}")

            # Drop pairs where either side is blank (e.g. left over from manual
            # editing); a blank target would otherwise be a training example
            # that teaches the model to output nothing.
            pairs = [(s.strip(), t.strip()) for s, t in zip(src_lines, tgt_lines)
                     if s.strip() and t.strip()]
            if len(pairs) < len(src_lines):
                print(f" | > Dropped {len(src_lines) - len(pairs)} empty pairs "
                      f"from {split} {src_lang}-{tgt_lang}")
            src_lines = [s for s, _ in pairs]
            tgt_lines = [t for _, t in pairs]

            # IndicProcessor adds the language tags the model expects and applies
            # Indic-specific normalization. is_target marks the output side.
            texts["sentence_SRC"] += processor.preprocess_batch(
                src_lines, src_lang=src_lang, tgt_lang=tgt_lang, is_target=False)
            texts["sentence_TGT"] += processor.preprocess_batch(
                tgt_lines, src_lang=tgt_lang, tgt_lang=src_lang, is_target=True)

    dataset = Dataset.from_dict(texts).shuffle(seed=seed)
    return dataset.map(lambda batch: tokenize_batch(batch, tokenizer),
                       batched=True, num_proc=num_proc)


# --------------------------------------------------------------------------- #
# Evaluation metrics
# --------------------------------------------------------------------------- #
def make_compute_metrics(tokenizer, metric_dict, print_samples=False, n_samples=10):
    """Build the function the Trainer calls after each evaluation.

    It receives generated token ids and reference token ids, decodes both to
    text and returns one score per metric (these appear as eval_<name>).
    """
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):  # some versions return (tokens, extras)
            preds = preds[0]

        # -100 marks padding the loss should ignore; the tokenizer can't decode it
        labels[labels == -100] = tokenizer.pad_token_id
        preds[preds == -100] = tokenizer.pad_token_id

        with tokenizer.as_target_tokenizer():
            preds = [x.strip() for x in tokenizer.batch_decode(
                preds, skip_special_tokens=True, clean_up_tokenization_spaces=True)]
            labels = [x.strip() for x in tokenizer.batch_decode(
                labels, skip_special_tokens=True, clean_up_tokenization_spaces=True)]

        assert len(preds) == len(labels), "predictions and references differ in length"

        if print_samples:
            # min() so a dev set smaller than n_samples doesn't crash sampling
            sample = pd.DataFrame({"pred": preds, "ref": labels}).sample(
                n=min(n_samples, len(preds)))
            for pred, ref in zip(sample["pred"], sample["ref"]):
                print(f" | > Prediction: {pred}")
                print(f" | > Reference:  {ref}\n")

        return {name: metric.corpus_score(preds, [labels]).score
                for name, metric in metric_dict.items()}

    return compute_metrics


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(args):
    validate_and_fix_schedule(args)

    # Choose numeric precision from the hardware. Mixed precision halves memory
    # use and speeds training up: T4 only supports fp16, newer GPUs (A100, L4,
    # RTX 30/40) support bf16, which is more stable. CPU falls back to fp32.
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    if not use_cuda:
        warnings.warn("No GPU found: training on CPU will be very slow. In Colab use "
                      "Runtime > Change runtime type > T4 GPU.")

    src_langs = args.src_lang_list.split(",")
    tgt_langs = args.tgt_lang_list.split(",")

    # --- Model and tokenizer ------------------------------------------------
    print(f" | > Loading {args.model} and tokenizer ...")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model,
        trust_remote_code=True,       # IndicTrans2 ships its own model code
        attn_implementation="eager",  # the custom model doesn't support SDPA / flash attention
        dropout=args.dropout,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    processor = IndicProcessor(inference=False)  # inference=False: training-time preprocessing

    # Pads every batch to its longest sentence (rounded up to a multiple of 8,
    # which is faster with mixed precision) and marks label padding as -100 so
    # the loss ignores it.
    data_collator = IndicDataCollator(
        tokenizer=tokenizer,
        model=model,
        padding="longest",
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
    )

    # --- Data ---------------------------------------------------------------
    train_dataset = load_translation_dataset(
        args.data_dir, "train", tokenizer, processor, src_langs, tgt_langs, args.num_proc)
    print(f" | > Loaded train set from {args.data_dir}: {len(train_dataset)} pairs")

    eval_dataset = load_translation_dataset(
        args.data_dir, "dev", tokenizer, processor, src_langs, tgt_langs, args.num_proc)
    print(f" | > Loaded dev set from {args.data_dir}: {len(eval_dataset)} pairs")

    # --- LoRA adapter -------------------------------------------------------
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules.split(","),
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        inference_mode=False,  # we are training
    )
    model.set_label_smoothing(args.label_smoothing)
    model = get_peft_model(model, lora_config)  # freezes the base weights, adds adapters
    model.print_trainable_parameters()

    compute_metrics = make_compute_metrics(
        tokenizer,
        metric_dict={"BLEU": BLEU_METRIC, "chrF": CHRF_METRIC, "chrFpp": CHRFPP_METRIC},
        print_samples=args.print_samples,
        n_samples=args.n_print_samples,
    )

    # --- Trainer settings ---------------------------------------------------
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        do_train=True,
        do_eval=True,
        fp16=use_fp16,
        bf16=use_bf16,

        # Length of training
        max_steps=args.max_steps,  # takes priority over num_train_epochs
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        eval_accumulation_steps=args.grad_accum_steps,

        # Optimizer and schedule
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        optim=args.optimizer,
        weight_decay=args.weight_decay,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        max_grad_norm=args.max_grad_norm,

        # Evaluation: generate real translations (needed for BLEU/chrF), not just loss
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        predict_with_generate=True,
        generation_max_length=MAX_SEQ_LEN,
        generation_num_beams=args.eval_num_beams,
        # PeftModel hides the model's forward() signature, so the Trainer cannot
        # find the label column on its own and would warn / skip the eval loss.
        label_names=["labels"],

        # Checkpoints: keep only the newest one, and at the end reload the best
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=args.greater_is_better,

        # Logging
        logging_strategy="steps",
        logging_steps=max(1, min(100, args.eval_steps // 5)),
        include_tokens_per_second=True,
        include_num_input_tokens_seen=True,
        report_to=args.report_to,

        # Data loading
        dataloader_num_workers=args.num_workers,
        # prefetch_factor may only be set when worker processes are used
        dataloader_prefetch_factor=2 if args.num_workers > 0 else None,
        group_by_length=True,  # batch similar-length sentences together: less padding
        sortish_sampler=True,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=args.patience,
            early_stopping_threshold=args.threshold,
        )],
    )

    # --- Train and save -----------------------------------------------------
    print(" | > Starting training ...")
    try:
        trainer.train()
    except KeyboardInterrupt:
        # Ctrl-C / "stop" in a notebook: keep whatever was learned so far
        print(" | > Training interrupted; saving the current adapter ...")

    # Writes only the adapter (adapter_config.json + adapter_model.safetensors).
    # Because load_best_model_at_end=True, the weights saved here are the best
    # checkpoint by --metric_for_best_model, not necessarily the last step.
    model.save_pretrained(args.output_dir)
    print(f" | > Saved LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main(get_arg_parse().parse_args())
