# Changelog

## 0.6.0 (2026-12-16)

- Controls for the genre explanation (`controls.py`, `civintel ru22fact-controls`, `notebooks/kaggle_controls_cpu.ipynb`): length-only probe per language, length-matched Ukrainian and Russian test sets, and verdict-word deletion in all four languages for every evidence text. Results in `results/ru22fact-controls/`: length alone reaches 0.947 on Ukrainian, but on length-matched test sets the models keep 0.94-0.99, and all-language masking changes nothing. Paper: new paragraph and Table 4, abstract and limitations updated.

## 0.5.0 (2026-11-19)

- Verdict-word masking control (`mask_verdict_words`, `run_masked_control`, neural variant `cleaned_masked`, `notebooks/kaggle_masked.ipynb`): deleting the verdict words leaves the scores unchanged (character n-gram evidence 0.684, XLM-R 0.683 ± 0.004; Ukrainian 0.989 and 1.000). Results in `results/ru22fact-masked/` and `results/ru22fact-neural/xlmr-masked/`.
- Paper: the verdict-word finding is restated with this evidence (the label is carried by the kind of text, not by the verdict words); abstract shortened; limitations updated.

## 0.4.0 (2026-11-19)

- Fine-tuned XLM-R base and multilingual-E5 base on claim and evidence, three seeds each, on raw and artefact-removed evidence (Kaggle T4). Results in `results/ru22fact-neural/` and in the README; both encoders keep their scores after artefact removal and reach 0.997-1.000 on Ukrainian and Russian.
- Paper: encoder section and table, AVeriTeC in related work, updated limitations, repository renamed to `multilingual-factcheck-artefacts`.
- Notebooks stored without outputs.
- `civintel ru22fact-neural` and `notebooks/kaggle_xlmr.ipynb`: fine-tune `xlm-roberta-base` on claim
  and evidence pairs, three seeds, on raw and on artefact-removed evidence (Kaggle GPU).
- `notebooks/kaggle_me5.ipynb`: the same experiment with a second encoder, `intfloat/multilingual-e5-base`.
- Notebooks clone the repository under its new name, `multilingual-factcheck-artefacts`.

## 0.3.0 (2026-11-19)

- Artefact control: evidence and format-only models refitted after removing search-engine sentences,
  citation markers, list numbering and markdown, and with the first 300 characters only.
- Verdict-word rates per language and label.
- Paper in `paper/` (LaTeX source, PDF, figure script); results of the full run in
  `results/ru22fact-v0.3.0/` (replacing `results/ru22fact-v0.2.0/`, whose numbers are unchanged).
- Zenodo DOI badge.

## 0.2.0 (2026-11-19)

- RU22Fact support: `civintel ru22fact-download` fetches the three splits from a pinned commit and
  checks SHA-256 digests (the data are not redistributed); two malformed source rows are dropped
  and counted.
- `civintel ru22fact-verify`: claim-verification baselines (majority; character n-gram TF-IDF with
  logistic regression on the claim, the evidence, or both), regularisation chosen on validation,
  test macro-F1 with 95% bootstrap intervals, per-language and per-class results, risk-coverage
  (abstention) metrics, English-only cross-lingual transfer, and a format-only probe of the
  evidence.
- Author metadata, `CITATION.cff`, continuous integration on Python 3.9 and 3.12; unused
  dependencies removed; corrected RU22Fact citation (LREC-COLING 2024, paper 1239) and SWARM
  description in `docs/DATA_SOURCES.md`.

## 0.1.0 (2026-11-19)

- Deterministic lexical pipeline for multilingual report matching and evidence audit on synthetic
  fixtures.
