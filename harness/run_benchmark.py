#!/usr/bin/env python3
"""MyanglishBench hosted-API benchmark runner (v2).

Prompts, metrics,
judge logic, and CSV schemas are IDENTICAL to that script so results stay
comparable. Changes:

  * hosted OpenAI-compatible APIs only (default: OpenRouter), no local backends
  * concurrent rows per direction (--concurrency), retries with exponential
    backoff honoring Retry-After on 429/5xx
  * resume now RETRIES rows that previously errored (the old harness skipped
    them forever); result files are compacted and id-sorted at direction end
  * OpenRouter provider pinning: --quantizations bf16,fp16 restricts serving
    precision so the paper's precision claim is verifiable; the provider that
    actually served each run is recorded in summary.json
  * summary.json carries full provenance (dataset path+rows, git describe,
    quantizations, providers_seen, timestamps)

Typical use (key in OPENROUTER_API_KEY):
  python3 run_benchmark.py --model-name meta-llama/llama-3.3-70b-instruct \
      --display-name "Llama 3.3 70B" --results-dir results_v2/llama33_70b_main \
      --sample-csv eval_full_6644.csv --sample-size 6644
Add --use-glossary --glossary-top-k 20 for the glossary condition.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import string
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
from typing import Any

COLUMN_ALIASES = {
    "id": ["id"],
    "myanmar": ["myanmar", "myanmar_script"],
    "english": ["english", "english_translation"],
    "full_version": ["full_version", "myanglish_full"],
    "short_version": ["short_version", "myanglish_short"],
}

DIRECTIONS = [
    {
        "id": 1,
        "slug": "direction_1_myanmar_to_english",
        "label": "1. Myanmar -> English",
        "kind": "english",
        "input_key": "myanmar",
        "ground_truth_key": "english",
        "system_prompt": (
            "Translate the following Myanmar text to English. "
            "Respond with ONLY the English translation. No explanations."
        ),
    },
    {
        "id": 2,
        "slug": "direction_2_full_to_myanmar",
        "label": "2. Full -> Myanmar",
        "kind": "text",
        "input_key": "full_version",
        "ground_truth_key": "myanmar",
        "system_prompt": (
            "Convert the following text to Myanmar script. "
            "Respond with ONLY the Myanmar script. No explanations."
        ),
    },
    {
        "id": 3,
        "slug": "direction_3_short_to_myanmar",
        "label": "3. Short -> Myanmar",
        "kind": "text",
        "input_key": "short_version",
        "ground_truth_key": "myanmar",
        "system_prompt": (
            "Convert the following text to Myanmar script. "
            "Respond with ONLY the Myanmar script. No explanations."
        ),
    },
    {
        "id": 4,
        "slug": "direction_4_short_to_full",
        "label": "4. Short -> Full",
        "kind": "text",
        "input_key": "short_version",
        "ground_truth_key": "full_version",
        "system_prompt": (
            "Expand the following abbreviated text to its full form. "
            "Respond with ONLY the expanded text. No explanations."
        ),
    },
    {
        "id": 5,
        "slug": "direction_5_full_to_short",
        "label": "5. Full -> Short",
        "kind": "text",
        "input_key": "full_version",
        "ground_truth_key": "short_version",
        "system_prompt": (
            "Abbreviate the following text by shortening words and dropping vowels. "
            "Respond with ONLY the abbreviated text. No explanations."
        ),
    },
    {
        "id": 6,
        "slug": "direction_6_full_chained_english",
        "label": "6. Full -> Myan -> Eng (chain)",
        "kind": "english_chain",
        "input_key": "full_version",
        "ground_truth_key": "english",
        "dependency_direction": 2,
    },
    {
        "id": 7,
        "slug": "direction_7_short_chained_english",
        "label": "7. Short -> Myan -> Eng (chain)",
        "kind": "english_chain",
        "input_key": "short_version",
        "ground_truth_key": "english",
        "dependency_direction": 3,
    },
]

ENGLISH_JUDGE_PROMPT = (
    "You are an evaluation judge. Given a reference English translation and a "
    "model's English translation, classify the model output as:\n"
    "- CORRECT: meaning is preserved, even if wording differs\n"
    "- PARTIAL: core meaning is partially preserved but some information is lost or added\n"
    "- WRONG: meaning is incorrect or unrelated\n\n"
    "Respond with ONLY one word: CORRECT, PARTIAL, or WRONG."
)

TEXT_JUDGE_PROMPT_TEMPLATE = (
    "You are an evaluation judge for Myanmar and Myanglish normalization tasks. "
    "Given the task description, the original input, the reference output, and the "
    "model output, classify the model output as:\n"
    "- CORRECT: acceptable output that preserves the intended meaning and target form; "
    "minor surface variation is okay\n"
    "- PARTIAL: mostly acceptable but has noticeable formatting, wording, abbreviation, "
    "or content issues\n"
    "- WRONG: unacceptable output, wrong meaning, wrong script, or unrelated\n\n"
    "Respond with ONLY one word: CORRECT, PARTIAL, or WRONG."
)

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MyanglishBench via a hosted OpenAI-compatible API.")
    parser.add_argument("--input-csv", default="myanglish_bench_v1.1.csv")
    parser.add_argument("--sample-csv", default="eval_sample_200.csv")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--force-resample", action="store_true")
    parser.add_argument("--results-dir", default="results_v2/run")
    parser.add_argument("--model-name", required=False, default="meta-llama/llama-3.3-70b-instruct")
    parser.add_argument("--display-name", default="")
    parser.add_argument("--api-base-url", default="https://openrouter.ai/api")
    parser.add_argument(
        "--api-key",
        default="",
        help="Falls back to OPENROUTER_API_KEY, then OPENAI_API_KEY.",
    )
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--judge-model-name", default="openai/gpt-4o-mini")
    parser.add_argument("--judge-api-base-url", default="", help="Defaults to --api-base-url.")
    parser.add_argument("--judge-api-key", default="", help="Defaults to the generation key chain.")
    parser.add_argument("--judge-max-tokens", type=int, default=4)
    parser.add_argument("--judge-temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--request-retries", type=int, default=5)
    parser.add_argument(
        "--quantizations",
        default="bf16,fp16",
        help="OpenRouter provider quantization allowlist (comma-separated; empty disables pinning).",
    )
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--directions", default="all")
    parser.add_argument("--prepare-sample-only", action="store_true")
    parser.add_argument("--use-glossary", action="store_true")
    parser.add_argument("--glossary-csv", default="myanglish_lexicon.csv")
    parser.add_argument("--glossary-top-k", type=int, default=20)
    return parser.parse_args()


# ---------- dataset loading / sampling (identical semantics to v1 harness) ----------

def detect_columns(fieldnames: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in fieldnames:
                mapping[canonical] = alias
                break
        if canonical not in mapping and canonical != "id":
            raise ValueError(f"Could not find a column for '{canonical}'. Available: {fieldnames}")
    mapping.setdefault("id", "")
    return mapping


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        mapping = detect_columns(reader.fieldnames or [])
        return [
            {
                "id": (row.get(mapping["id"], "") or str(idx)).strip(),
                "myanmar": row[mapping["myanmar"]].strip(),
                "english": row[mapping["english"]].strip(),
                "full_version": row[mapping["full_version"]].strip(),
                "short_version": row[mapping["short_version"]].strip(),
            }
            for idx, row in enumerate(reader, start=1)
        ]


def ensure_sample_csv(input_csv: Path, sample_csv: Path, sample_size: int, sample_seed: int, force: bool) -> list[dict[str, str]]:
    if sample_csv.exists() and not force:
        return load_rows(sample_csv)
    rows = load_rows(input_csv)
    if sample_size > len(rows):
        raise ValueError(f"sample_size={sample_size} > dataset rows {len(rows)}")
    sample = random.Random(sample_seed).sample(rows, sample_size)
    sample.sort(key=lambda r: int(r["id"]) if r["id"].isdigit() else r["id"])
    sample_csv.parent.mkdir(parents=True, exist_ok=True)
    with sample_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "myanmar", "english", "full_version", "short_version"])
        writer.writeheader()
        writer.writerows(sample)
    return sample


# ---------- normalization + metrics (verbatim from v1 harness) ----------

def normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


def split_glossary_variants(text: str) -> list[str]:
    raw = (text or "").strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    return [normalize_whitespace(p) for p in raw.split("/") if p.strip()] if raw else []


def strip_punctuation_lower(text: str) -> str:
    return " ".join(text.lower().translate(PUNCTUATION_TABLE).split())


def normalize_english_for_em(text: str, remove_articles: bool = False) -> str:
    normalized = strip_punctuation_lower(text)
    if remove_articles:
        normalized = " ".join(re.sub(r"\b(a|an|the)\b", " ", normalized).split())
    return normalized


def exact_sentence_match(prediction: str, reference: str) -> int:
    return int(normalize_whitespace(prediction) == normalize_whitespace(reference))


def token_match_counts(prediction: str, reference: str) -> tuple[int, int]:
    ref_tokens = normalize_whitespace(reference).split()
    pred_tokens = normalize_whitespace(prediction).split()
    if not ref_tokens:
        return (1, 1) if not pred_tokens else (0, 1)
    matches = sum(
        1 for idx, tok in enumerate(ref_tokens) if idx < len(pred_tokens) and pred_tokens[idx] == tok
    )
    return matches, len(ref_tokens)


def token_accuracy(prediction: str, reference: str) -> float:
    matches, total = token_match_counts(prediction, reference)
    return matches / total if total else 1.0


def english_exact_match(prediction: str, reference: str) -> int:
    return int(normalize_english_for_em(prediction) == normalize_english_for_em(reference))


def english_normalized_exact_match(prediction: str, reference: str) -> int:
    return int(
        normalize_english_for_em(prediction, remove_articles=True)
        == normalize_english_for_em(reference, remove_articles=True)
    )


# ---------- glossary (verbatim semantics from v1 harness) ----------

class GlossaryHelper:
    def __init__(self, entries: list[dict[str, Any]]):
        self.entries = entries

    @classmethod
    def from_csv(cls, glossary_csv: Path) -> "GlossaryHelper":
        with glossary_csv.open("r", encoding="utf-8", newline="") as f:
            entries = [
                {
                    "word": normalize_whitespace((row.get("word") or "").strip()),
                    "full": split_glossary_variants(row.get("full") or ""),
                    "compressed": split_glossary_variants(row.get("compressed") or ""),
                    "frequency": int((row.get("frequency") or "0").strip() or 0),
                }
                for row in csv.DictReader(f)
            ]
        return cls(entries)

    def hints_for(self, input_key: str, source_text: str, top_k: int) -> list[str]:
        if input_key == "myanmar":
            return []
        text_tokens = normalize_whitespace(source_text).split()
        matches = []
        for entry in self.entries:
            variants = entry["full"] if input_key == "full_version" else entry["compressed"]
            matched = [v for v in variants if self._contains_variant(text_tokens, v)]
            if matched:
                matches.append({"entry": entry, "matched_variants": matched})
        matches.sort(
            key=lambda item: (
                -item["entry"]["frequency"],
                -max(len(v.split()) for v in item["matched_variants"]),
                item["entry"]["word"],
            )
        )
        hints = []
        for item in matches[:top_k]:
            entry = item["entry"]
            pieces = []
            if entry["word"]:
                pieces.append(f"Myanmar={entry['word']}")
            if entry["full"]:
                pieces.append(f"Full={' / '.join(entry['full'])}")
            if entry["compressed"]:
                pieces.append(f"Short={' / '.join(entry['compressed'])}")
            hints.append("; ".join(pieces))
        return hints

    @staticmethod
    def _contains_variant(text_tokens: list[str], variant: str) -> bool:
        vt = normalize_whitespace(variant).split()
        if not vt:
            return False
        return any(text_tokens[i : i + len(vt)] == vt for i in range(len(text_tokens) - len(vt) + 1))


def with_glossary(system_prompt: str, user_prompt: str, glossary: GlossaryHelper | None, input_key: str, source_text: str, top_k: int) -> tuple[str, str]:
    if glossary is None:
        return system_prompt, user_prompt
    hints = glossary.hints_for(input_key, source_text, top_k)
    if not hints:
        return system_prompt, user_prompt
    block = "Relevant glossary hints:\n" + "\n".join(f"- {h}" for h in hints)
    return system_prompt, f"{user_prompt}\n\n{block}"


# ---------- API client with backoff + provider capture ----------

class ApiClient:
    def __init__(self, base_url: str, api_key: str, model_name: str, temperature: float, max_tokens: int, retries: int, quantizations: list[str], disable_reasoning: bool = False):
        self.url = self._normalize_url(base_url)
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.is_openrouter = "openrouter.ai" in self.url
        self.quantizations = quantizations if self.is_openrouter else []
        # Thinking models (e.g. Qwen3.5) spend the token budget on hidden
        # reasoning and return empty content; disable at the gateway.
        self.disable_reasoning = disable_reasoning and self.is_openrouter
        self.providers_seen: Counter[str] = Counter()
        self._lock = threading.Lock()

    @staticmethod
    def _normalize_url(base_url: str) -> str:
        stripped = base_url.rstrip("/")
        if stripped.endswith("/chat/completions"):
            return stripped
        if stripped.endswith("/v1"):
            return f"{stripped}/chat/completions"
        return f"{stripped}/v1/chat/completions"

    def generate(self, system_prompt: str, user_prompt: str, *, max_tokens: int | None = None, temperature: float | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }
        if self.quantizations:
            payload["provider"] = {"quantizations": self.quantizations}
        if self.disable_reasoning:
            payload["reasoning"] = {"enabled": False}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                request = urllib.request.Request(
                    url=self.url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
                )
                with urllib.request.urlopen(request, timeout=300) as response:
                    data = json.loads(response.read().decode("utf-8"))
                if "error" in data and "choices" not in data:
                    raise RuntimeError(f"API error: {data['error']}")
                provider = data.get("provider")
                if provider:
                    with self._lock:
                        self.providers_seen[provider] += 1
                content = data["choices"][0]["message"]["content"] or ""
                if not content.strip():
                    raise RuntimeError("empty content from model (reasoning may have consumed the token budget)")
                return normalize_whitespace(content)
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code not in RETRYABLE_STATUS or attempt >= self.retries:
                    try:
                        detail = exc.read().decode("utf-8")[:300]
                    except Exception:  # noqa: BLE001
                        detail = ""
                    raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else min(2 ** attempt * 2.0, 60.0)
                time.sleep(delay)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise RuntimeError(str(exc)) from exc
                time.sleep(min(2 ** attempt * 2.0, 60.0))
        raise RuntimeError(str(last_error))


# ---------- judging (verbatim label logic from v1 harness) ----------

def parse_judge_label(raw: str) -> str:
    raw = raw.upper().strip()
    for label in ("CORRECT", "PARTIAL", "WRONG"):
        if raw == label or raw.startswith(label):
            return label
    return "WRONG"


def english_judge_label(client: ApiClient, reference: str, model_output: str, max_tokens: int, temperature: float) -> str:
    user_prompt = f"Reference: {reference}\nModel output: {model_output}"
    return parse_judge_label(client.generate(ENGLISH_JUDGE_PROMPT, user_prompt, max_tokens=max_tokens, temperature=temperature))


def text_judge_label(client: ApiClient, direction: dict[str, Any], source_text: str, reference: str, model_output: str, max_tokens: int, temperature: float) -> str:
    user_prompt = (
        f"Task: {direction['label']}\n"
        f"Original input: {source_text}\n"
        f"Reference output: {reference}\n"
        f"Model output: {model_output}"
    )
    return parse_judge_label(client.generate(TEXT_JUDGE_PROMPT_TEMPLATE, user_prompt, max_tokens=max_tokens, temperature=temperature))


# ---------- resumable concurrent direction runner ----------

def load_and_compact(result_path: Path, fieldnames: list[str]) -> dict[str, dict[str, str]]:
    """Read existing results, keep only clean rows (errors get retried), rewrite file."""
    if not result_path.exists():
        return {}
    with result_path.open("r", encoding="utf-8", newline="") as f:
        first = f.readline()
        f.seek(0)
        if first.startswith("id,"):
            rows = [row for row in csv.DictReader(f) if row.get("id")]
        else:  # headerless partial file from an interrupted run
            rows = [dict(zip(fieldnames, r)) for r in csv.reader(f) if r and r[0]]
    clean = {row["id"]: row for row in rows if row.get("id") and not row.get("error")}
    write_rows_sorted(result_path, fieldnames, clean)
    return clean


def write_rows_sorted(result_path: Path, fieldnames: list[str], rows_by_id: dict[str, dict[str, str]]) -> None:
    ordered = sorted(rows_by_id.values(), key=lambda r: int(r["id"]) if r["id"].isdigit() else 0)
    with result_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)


def early_quality_gate(rows: list[dict[str, str]], label: str) -> None:
    """Abort loudly if the first rows of a run look like silent garbage."""
    outputs = [r.get("model_output") or r.get("english_output", "") for r in rows if not r.get("error")]
    errors = sum(1 for r in rows if r.get("error"))
    problems = []
    if errors / max(len(rows), 1) > 0.5:
        problems.append(f"error rate {errors}/{len(rows)}")
    if outputs:
        if sum(1 for o in outputs if len(o.strip()) < 3) / len(outputs) > 0.3:
            problems.append("30%+ near-empty outputs")
        top = Counter(o.strip() for o in outputs).most_common(1)[0]
        if len(outputs) >= 10 and top[1] / len(outputs) > 0.8:
            problems.append(f"80%+ identical outputs ({top[0][:40]!r})")
    if problems:
        raise SystemExit(
            f"EARLY QUALITY GATE FAILED [{label}]: {'; '.join(problems)}. "
            "First 30 rows look like silent garbage — inspect outputs before rerunning."
        )


def run_rows_concurrently(rows: list[dict[str, str]], existing: dict[str, dict[str, str]], worker, result_path: Path, fieldnames: list[str], concurrency: int, label: str, progress_every: int) -> dict[str, dict[str, str]]:
    pending = [row for row in rows if row["id"] not in existing]
    results = dict(existing)
    if not pending:
        return results
    lock = threading.Lock()
    done_count = 0
    write_header = not result_path.exists() or result_path.stat().st_size == 0
    with result_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
            f.flush()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(worker, row): row for row in pending}
            for future in as_completed(futures):
                out_row = future.result()
                with lock:
                    results[out_row["id"]] = out_row
                    writer.writerow(out_row)
                    f.flush()
                    done_count += 1
                    if done_count == 30:
                        early_quality_gate(list(results.values()), label)
                    if done_count % progress_every == 0 or done_count == len(pending):
                        sample = next(
                            (r.get("model_output") or r.get("english_output", "")
                             for r in reversed(list(results.values())) if not r.get("error")),
                            "<none>",
                        )
                        print(f"[{label}] {done_count}/{len(pending)} new rows | sample: {sample[:60]!r}")
    write_rows_sorted(result_path, fieldnames, results)
    return results


def run_direction(direction: dict[str, Any], rows: list[dict[str, str]], results_dir: Path, client: ApiClient, judge: ApiClient, args: argparse.Namespace, glossary: GlossaryHelper | None) -> dict[str, Any]:
    result_path = results_dir / f"{direction['slug']}.csv"
    kind = direction["kind"]

    if kind == "text":
        fieldnames = ["id", "input", "ground_truth", "model_output", "exact_match", "token_accuracy", "semantic_label", "error"]
    elif kind == "english":
        fieldnames = ["id", "input", "ground_truth", "model_output", "exact_match", "normalized_exact_match", "semantic_label", "error"]
    else:
        fieldnames = ["id", "input", "myanmar_intermediate", "english_output", "ground_truth", "exact_match", "normalized_exact_match", "semantic_label", "error"]

    existing = load_and_compact(result_path, fieldnames)

    dep_outputs: dict[str, str] = {}
    dep_prompt = ""
    if kind == "english_chain":
        dep_direction = next(d for d in DIRECTIONS if d["id"] == direction["dependency_direction"])
        dep_path = results_dir / f"{dep_direction['slug']}.csv"
        if dep_path.exists():
            with dep_path.open("r", encoding="utf-8", newline="") as f:
                dep_outputs = {
                    r["id"]: r["model_output"] for r in csv.DictReader(f) if r.get("id") and not r.get("error")
                }
        dep_prompt = dep_direction["system_prompt"]
    direction1_prompt = DIRECTIONS[0]["system_prompt"]

    def worker(row: dict[str, str]) -> dict[str, str]:
        source_text = row[direction["input_key"]]
        ground_truth = row[direction["ground_truth_key"]]
        out: dict[str, str] = {"id": row["id"], "input": source_text, "ground_truth": ground_truth, "error": ""}
        try:
            if kind == "text":
                system_prompt, user_prompt = with_glossary(
                    direction["system_prompt"], source_text, glossary, direction["input_key"], source_text, args.glossary_top_k
                )
                output = client.generate(system_prompt, user_prompt)
                out["model_output"] = output
                out["exact_match"] = str(exact_sentence_match(output, ground_truth))
                out["token_accuracy"] = str(round(token_accuracy(output, ground_truth), 4))
                out["semantic_label"] = text_judge_label(
                    judge, direction, source_text, ground_truth, output, args.judge_max_tokens, args.judge_temperature
                )
            elif kind == "english":
                output = client.generate(direction["system_prompt"], source_text)
                out["model_output"] = output
                out["exact_match"] = str(english_exact_match(output, ground_truth))
                out["normalized_exact_match"] = str(english_normalized_exact_match(output, ground_truth))
                out["semantic_label"] = english_judge_label(
                    judge, ground_truth, output, args.judge_max_tokens, args.judge_temperature
                )
            else:
                intermediate = dep_outputs.get(row["id"], "")
                if not intermediate:
                    dep_system, dep_user = with_glossary(
                        dep_prompt, source_text, glossary, direction["input_key"], source_text, args.glossary_top_k
                    )
                    intermediate = client.generate(dep_system, dep_user)
                english_output = client.generate(direction1_prompt, intermediate)
                out["myanmar_intermediate"] = intermediate
                out["english_output"] = english_output
                out["exact_match"] = str(english_exact_match(english_output, ground_truth))
                out["normalized_exact_match"] = str(english_normalized_exact_match(english_output, ground_truth))
                out["semantic_label"] = english_judge_label(
                    judge, ground_truth, english_output, args.judge_max_tokens, args.judge_temperature
                )
        except Exception as exc:  # noqa: BLE001
            out["error"] = str(exc)[:500]
        return out

    all_rows = run_rows_concurrently(
        rows, existing, worker, result_path, fieldnames, args.concurrency, direction["label"], args.progress_every
    )
    return summarize_direction(direction, all_rows)


def summarize_direction(direction: dict[str, Any], rows_by_id: dict[str, dict[str, str]]) -> dict[str, Any]:
    kind = direction["kind"]
    total = len(rows_by_id)
    errors = sum(1 for r in rows_by_id.values() if r.get("error"))
    clean = [r for r in rows_by_id.values() if not r.get("error")]
    counts = Counter(r.get("semantic_label", "") for r in clean)
    correct, partial = counts.get("CORRECT", 0), counts.get("PARTIAL", 0)
    wrong = len(clean) - correct - partial
    summary: dict[str, Any] = {
        "direction_id": direction["id"],
        "label": direction["label"],
        "rows_total": total,
        "rows_with_errors": errors,
        "exact_match_accuracy": round(sum(int(r["exact_match"]) for r in clean) / total, 4) if total else 0.0,
        "semantic_strict_accuracy": round(correct / total, 4) if total else 0.0,
        "semantic_lenient_accuracy": round((correct + partial) / total, 4) if total else 0.0,
        "counts": {"CORRECT": correct, "PARTIAL": partial, "WRONG": wrong},
    }
    if kind == "text":
        matches = tokens = 0
        for r in clean:
            output_col = "model_output"
            m, t = token_match_counts(r[output_col], r["ground_truth"])
            matches += m
            tokens += t
        summary["token_accuracy"] = round(matches / tokens, 4) if tokens else 0.0
    else:
        summary["normalized_exact_match_accuracy"] = (
            round(sum(int(r["normalized_exact_match"]) for r in clean) / total, 4) if total else 0.0
        )
    return summary


def git_describe(repo_dir: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=5
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main() -> None:
    args = parse_args()
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
    if not api_key and not args.prepare_sample_only:
        raise SystemExit("No API key: pass --api-key or set OPENROUTER_API_KEY / OPENAI_API_KEY.")

    input_csv, sample_csv = Path(args.input_csv), Path(args.sample_csv)
    rows = ensure_sample_csv(input_csv, sample_csv, args.sample_size, args.sample_seed, args.force_resample)
    print(f"Sample: {sample_csv} ({len(rows)} rows) from {input_csv}")
    if args.prepare_sample_only:
        return

    quantizations = [q.strip() for q in args.quantizations.split(",") if q.strip()]
    client = ApiClient(args.api_base_url, api_key, args.model_name, args.temperature, args.max_tokens, args.request_retries, quantizations, disable_reasoning=True)
    judge_key = args.judge_api_key or api_key
    judge = ApiClient(args.judge_api_base_url or args.api_base_url, judge_key, args.judge_model_name, args.judge_temperature, args.judge_max_tokens, args.request_retries, [])

    glossary = GlossaryHelper.from_csv(Path(args.glossary_csv)) if args.use_glossary else None
    if args.use_glossary:
        print(f"Glossary-assisted run: {args.glossary_csv}, top_k={args.glossary_top_k}")

    selected = DIRECTIONS if args.directions == "all" else [
        d for d in DIRECTIONS if str(d["id"]) in {p.strip() for p in args.directions.split(",")}
    ]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    summaries = [run_direction(d, rows, results_dir, client, judge, args, glossary) for d in selected]

    payload = {
        "harness": "run_benchmark.py v2.0",
        "git_commit": git_describe(Path(__file__).parent),
        "dataset_csv": str(input_csv),
        "sample_csv": str(sample_csv),
        "sample_size": len(rows),
        "sample_seed": args.sample_seed,
        "backend": "openai-compatible",
        "api_base_url": args.api_base_url,
        "model_id": args.model_name,
        "display_name": args.display_name or args.model_name,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "judge_backend": "openai-compatible",
        "judge_model": args.judge_model_name,
        "requested_quantizations": quantizations,
        "providers_seen": dict(client.providers_seen),
        "judge_providers_seen": dict(judge.providers_seen),
        "concurrency": args.concurrency,
        "use_glossary": args.use_glossary,
        "glossary_csv": args.glossary_csv if args.use_glossary else None,
        "glossary_top_k": args.glossary_top_k if args.use_glossary else None,
        "runtime_seconds": round(time.time() - started, 1),
        "finished_at_unix": int(time.time()),
        "directions": summaries,
    }
    with (results_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n=== {payload['display_name']} (n={len(rows)}) ===")
    print("Direction                      | Exact  | Strict | Lenient | Err")
    for s in summaries:
        print(
            f"{s['label']:<30} | {s['exact_match_accuracy']*100:5.1f}% "
            f"| {s['semantic_strict_accuracy']*100:5.1f}% | {s['semantic_lenient_accuracy']*100:5.1f}% "
            f"| {s['rows_with_errors']}"
        )


if __name__ == "__main__":
    main()
