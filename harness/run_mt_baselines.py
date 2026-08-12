#!/usr/bin/env python3
"""Dedicated MT baselines for MyanglishBench: NLLB-200 and mBART-50 on Apple MPS.

Runs Myanmar->English on the full dataset for each baseline model, scoring with
the same exact-match metrics as run_benchmark.py plus corpus BLEU (sacreBLEU)
and chrF2++. Optionally runs a Myanglish->English probe: NLLB/mBART have no
romanized-Burmese language code, so we feed myanglish_full with the closest
Latin-script source code — the expected failure demonstrates why a dedicated
Myanglish benchmark is needed.

Outputs: results_v2/baselines/<model_slug>_<task>/ {predictions.csv, metrics.json}
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import string
import time
from pathlib import Path

MODELS = {
    "nllb200_600m": {
        "hf_id": "facebook/nllb-200-distilled-600M",
        "family": "nllb",
        "my": "mya_Mymr",
        "en": "eng_Latn",
        "latin": "eng_Latn",
    },
    "nllb200_3b": {
        "hf_id": "facebook/nllb-200-3.3B",
        "family": "nllb",
        "my": "mya_Mymr",
        "en": "eng_Latn",
        "latin": "eng_Latn",
    },
    "mbart50": {
        "hf_id": "facebook/mbart-large-50-many-to-many-mmt",
        "family": "mbart",
        "my": "my_MM",
        "en": "en_XX",
        "latin": "en_XX",
    },
}

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def strip_punctuation_lower(text: str) -> str:
    return " ".join(text.lower().translate(PUNCTUATION_TABLE).split())


def normalize_english_for_em(text: str, remove_articles: bool = False) -> str:
    normalized = strip_punctuation_lower(text)
    if remove_articles:
        normalized = " ".join(re.sub(r"\b(a|an|the)\b", " ", normalized).split())
    return normalized


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", default="myanglish_bench_v1.1.csv")
    parser.add_argument("--models", default="nllb200_600m,mbart50,nllb200_3b")
    parser.add_argument("--tasks", default="my2en,myanglish2en")
    parser.add_argument("--myanglish-limit", type=int, default=200,
                        help="Row cap for the myanglish2en probe (0 = all rows).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out-root", default="results_v2/baselines")
    args = parser.parse_args()

    import torch
    from sacrebleu.metrics import BLEU, CHRF
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    print(f"device={device} dtype={dtype}")

    rows = load_rows(Path(args.input_csv))
    print(f"dataset: {len(rows)} rows")
    bleu, chrf = BLEU(), CHRF(word_order=2)

    for slug in [s.strip() for s in args.models.split(",") if s.strip()]:
        config = MODELS[slug]
        print(f"\n=== loading {slug} ({config['hf_id']}) ===")
        tokenizer = AutoTokenizer.from_pretrained(config["hf_id"])
        model = AutoModelForSeq2SeqLM.from_pretrained(config["hf_id"], dtype=dtype).to(device)
        model.eval()

        for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            if task == "my2en":
                src_lang, tgt_lang = config["my"], config["en"]
                sources = [r["myanmar_script"] for r in rows]
                task_rows = rows
            elif task == "myanglish2en":
                src_lang, tgt_lang = config["latin"], config["en"]
                task_rows = rows[: args.myanglish_limit] if args.myanglish_limit else rows
                sources = [r["myanglish_full"] for r in task_rows]
            else:
                raise ValueError(f"unknown task {task}")

            references = [r["english_translation"] for r in task_rows]
            tokenizer.src_lang = src_lang
            forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)

            out_dir = Path(args.out_root) / f"{slug}_{task}"
            out_dir.mkdir(parents=True, exist_ok=True)
            predictions: list[str] = []
            started = time.time()
            with torch.no_grad():
                for i in range(0, len(sources), args.batch_size):
                    batch = sources[i : i + args.batch_size]
                    enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
                    generated = model.generate(
                        **enc,
                        forced_bos_token_id=forced_bos,
                        num_beams=args.num_beams,
                        max_new_tokens=args.max_new_tokens,
                    )
                    predictions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
                    done = min(i + args.batch_size, len(sources))
                    if done % (args.batch_size * 20) < args.batch_size or done == len(sources):
                        rate = done / (time.time() - started)
                        print(f"[{slug}/{task}] {done}/{len(sources)} ({rate:.1f} rows/s)")

            exact = [
                int(normalize_english_for_em(p) == normalize_english_for_em(r))
                for p, r in zip(predictions, references)
            ]
            norm_exact = [
                int(
                    normalize_english_for_em(p, remove_articles=True)
                    == normalize_english_for_em(r, remove_articles=True)
                )
                for p, r in zip(predictions, references)
            ]
            metrics = {
                "model": config["hf_id"],
                "slug": slug,
                "task": task,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "rows": len(task_rows),
                "device": device,
                "dtype": str(dtype),
                "num_beams": args.num_beams,
                "exact_match_accuracy": round(sum(exact) / len(exact), 4),
                "normalized_exact_match_accuracy": round(sum(norm_exact) / len(norm_exact), 4),
                "bleu": round(bleu.corpus_score(predictions, [references]).score, 2),
                "chrf2pp": round(chrf.corpus_score(predictions, [references]).score, 2),
                "runtime_seconds": round(time.time() - started, 1),
            }
            with (out_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["id", "source", "reference", "prediction", "exact_match", "normalized_exact_match"])
                for row, src, ref, pred, em, nem in zip(task_rows, sources, references, predictions, exact, norm_exact):
                    writer.writerow([row["id"], src, ref, pred, em, nem])
            with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            print(f"[{slug}/{task}] BLEU={metrics['bleu']} chrF2++={metrics['chrf2pp']} "
                  f"exact={metrics['exact_match_accuracy']*100:.1f}%")

        del model
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
