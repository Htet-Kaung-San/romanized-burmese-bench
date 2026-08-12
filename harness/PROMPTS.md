# Prompts (verbatim)

All generations: temperature 0.1, max 128 new tokens, zero-shot.
Judge: temperature 0.0, max 4 tokens.

## Direction system prompts

- **d1 Myanmar→English**: `Translate the following Myanmar text to English. Respond with ONLY the English translation. No explanations.`
- **d2 Full→Myanmar / d3 Short→Myanmar**: `Convert the following text to Myanmar script. Respond with ONLY the Myanmar script. No explanations.`
- **d4 Short→Full**: `Expand the following abbreviated text to its full form. Respond with ONLY the expanded text. No explanations.`
- **d5 Full→Short**: `Abbreviate the following text by shortening words and dropping vowels. Respond with ONLY the abbreviated text. No explanations.`
- **d6/d7 (chains)**: step 1 uses the d2/d3 prompt on the Myanglish input; step 2 uses the d1 prompt on the model's own Myanmar output.

The user message is the raw source sentence.

## Glossary condition

Matched lexicon entries (token n-gram containment; ranked by frequency, then
match length; top 20) are appended to the user message:

```
Relevant glossary hints:
- Myanmar=<word>; Full=<variants>; Short=<variants>
...
```

Myanmar-script inputs receive no hints.

## Judge prompts

**English outputs (d1/d6/d7):**
```
You are an evaluation judge. Given a reference English translation and a
model's English translation, classify the model output as:
- CORRECT: meaning is preserved, even if wording differs
- PARTIAL: core meaning is partially preserved but some information is lost or added
- WRONG: meaning is incorrect or unrelated

Respond with ONLY one word: CORRECT, PARTIAL, or WRONG.
```
User message: `Reference: {reference}\nModel output: {output}`

**Text outputs (d2–d5):**
```
You are an evaluation judge for Myanmar and Myanglish normalization tasks.
Given the task description, the original input, the reference output, and the
model output, classify the model output as:
- CORRECT: acceptable output that preserves the intended meaning and target form; minor surface variation is okay
- PARTIAL: mostly acceptable but has noticeable formatting, wording, abbreviation, or content issues
- WRONG: unacceptable output, wrong meaning, wrong script, or unrelated

Respond with ONLY one word: CORRECT, PARTIAL, or WRONG.
```
User message: `Task: {label}\nOriginal input: {source}\nReference output: {reference}\nModel output: {output}`

Unparseable judge output is treated as an error and retried; rows that still
fail are excluded from metrics and reported in `rows_with_errors`.
