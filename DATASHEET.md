# Datasheet — MyanglishBench v1.1

## Motivation
Created to make the romanized register of Burmese (Myanglish) measurable for
LLM evaluation. No prior benchmark covered romanized Burmese despite its
dominance in Myanmar's informal digital communication.

## Composition
6,644 conversational sentences, four aligned fields (Myanmar script, English,
full Myanglish, short Myanglish); plus a 721-entry romanization lexicon
(word, full variants, abbreviated variants, source-corpus frequency).
Average sentence length 6.8 Myanmar tokens. No personal data: source sentences
are generic conversational/phrasebook-style text from a public OCR corpus.

## Collection and construction
1. **Source**: 22,540 word-segmented Myanmar sentences from the public myOCR
   corpus (LU Lab).
2. **Lexicon**: a native Burmese speaker manually romanized the most frequent
   words (721 entries; 83.6% of source-corpus token occurrences), including
   abbreviated variants reflecting real typing conventions.
3. **Filtering**: sentences fully covered by the lexicon were retained;
   Myanglish fields generated from lexicon entries (first variant used for
   evaluation; all variants retained in the lexicon).
4. **English references**: generated with GPT-4o-mini from the Myanmar source.
   This is a known limitation: references are model translations, not human
   translations. Native speakers validated model-output judgments against
   these references in a human study (see paper); reference errors would
   depress all evaluated systems equally.
5. **v1.1 audit**: malformed variant expansions repaired, digits normalized,
   duplicates verified absent; a validation gate enforces schema invariants.

## Recommended uses
LLM/MT evaluation on romanized Burmese; studying informal romanization;
lexicon-assisted prompting research. **Not** a representative sample of wild
Myanglish spelling variation (lexicon-bounded vocabulary), and not suitable
for training conversational systems (short, phrasebook-register sentences).

## Distribution and maintenance
Data: CC BY-NC-SA 4.0, inherited from the myOCR source corpus (CC BY-NC-SA 4.0); harness code: MIT. Errata and versioned updates via the release repository.
