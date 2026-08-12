# MyanglishBench — Human Evaluation Guidelines

Thank you for helping validate MyanglishBench! You will judge whether a model's
output preserves the meaning of a reference. Your labels will be compared with an
automatic judge (an LLM) to measure how trustworthy it is.

## Your task

For each row in your sheet you see:
- **task** — which conversion the model attempted (e.g. Myanmar → English)
- **source** — the input the model saw
- **reference** — the correct answer
- **model_output** — what the model produced

Fill in the **label** column with exactly one of: `CORRECT`, `PARTIAL`, `WRONG`.

## Label definitions

**English-output tasks** (Myanmar → English, chained → English):
- `CORRECT` — meaning is preserved, even if the wording differs
- `PARTIAL` — core meaning partially preserved, but some information is lost or added
- `WRONG` — meaning is incorrect or unrelated

**Myanmar/Myanglish-output tasks** (→ Myanmar script, Short ↔ Full Myanglish):
- `CORRECT` — acceptable output preserving intended meaning and target form; minor
  surface variation (spacing, minor spelling variants) is okay
- `PARTIAL` — mostly acceptable but with noticeable formatting, wording,
  abbreviation, or content issues
- `WRONG` — unacceptable: wrong meaning, wrong script, or unrelated

## Rules

1. **Work independently.** Do not discuss items with the other annotators until
   everyone has finished (except during the calibration round).
2. **Judge meaning, not style.** "He is going to school" vs "He goes to school" =
   CORRECT for English tasks.
3. **Extra text matters.** If the model adds explanations, notes, or a second
   guess, judge everything it produced: added content that changes/extends the
   meaning → at best PARTIAL.
4. **Empty or non-answer output** (refusals, "I cannot translate") → WRONG.
5. Use the optional **notes** column for anything odd (ambiguous reference,
   source error, etc.).
6. Please don't use any AI tools for the labels — the point is human judgment.

## Process

1. **Calibration round** — everyone labels the same 20 items
   (`calibration_sheet.csv`), then we discuss disagreements together.
2. **Main round** — you each label your assigned sheet (~150–250 items,
   independent). Expect roughly 1–2 hours.

Your name will appear in the paper's acknowledgments (with your permission), and
your labels are used only in aggregate.
