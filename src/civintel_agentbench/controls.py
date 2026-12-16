"""Controls for the genre explanation (v0.6.0).

1. Length-only probe per language: one logistic regression per language on the log length of the artefact-removed
   evidence. If length alone separates Supported from Refuted, the label is carried by what kind of text the
   evidence is.
2. Length-matched test sets for Ukrainian and Russian: test claims are binned by evidence length (deciles within the
   language) and, in each bin, Supported and Refuted claims are subsampled to equal numbers. Models trained as
   before are scored on this subset, where length can no longer tell the labels apart.
3. Verdict words of all four languages deleted from every evidence text (the v0.5.0 control deleted only the words of
   the claim's own language).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .verification import (INPUTS, VERDICT_CUES, bootstrap_ci, clean_evidence, macro_f1, make_model, mask_verdict_words,
                           per_language)

LANGS = ("en", "uk", "ru", "zh")


def bootstrap_ci_labels(y_true, y_pred, labels, n: int = 1000, seed: int = 0) -> list:
    """95% percentile interval of macro-F1 over the given labels (claims resampled with replacement)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = [macro_f1(y_true[i], y_pred[i], labels=labels)
              for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    return [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))]


def mask_all_languages(text: str) -> str:
    for lang in LANGS:
        text = mask_verdict_words(text, lang)
    return text


def log_length(evidence: pd.Series) -> np.ndarray:
    return np.log1p(evidence.astype(str).str.len().to_numpy()).reshape(-1, 1)


def length_probe(data: pd.DataFrame, seed: int = 0) -> dict:
    """One length-only model per language, trained on that language's training claims."""
    train, test = data[data["split"] == "train"], data[data["split"] == "test"]
    pred = pd.Series(index=test.index, dtype=object)
    for lang in LANGS:
        tr, te = train[train["lang"] == lang], test[test["lang"] == lang]
        if tr.empty or te.empty:
            continue
        model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
        model.fit(log_length(tr["evidence"]), tr["label"])
        pred[te.index] = model.predict(log_length(te["evidence"]))
    return {"macro_f1": macro_f1(test["label"], pred), "per_language": per_language(test, pred.to_numpy())}


def length_matched_index(test: pd.DataFrame, lang: str, bins: int = 10, seed: int = 0) -> pd.Index:
    """Supported and Refuted test claims of one language, equal numbers per length decile."""
    rng = np.random.default_rng(seed)
    group = test[(test["lang"] == lang) & test["label"].isin(["Supported", "Refuted"])].copy()
    if group.empty:
        return group.index
    group["bin"] = pd.qcut(log_length(group["evidence"]).ravel(), q=bins, labels=False, duplicates="drop")
    keep = []
    for _, b in group.groupby("bin"):
        s, r = b[b["label"] == "Supported"].index, b[b["label"] == "Refuted"].index
        k = min(len(s), len(r))
        if k:
            keep += list(rng.choice(s, k, replace=False)) + list(rng.choice(r, k, replace=False))
    return pd.Index(sorted(keep))


def run_controls(data: pd.DataFrame, seed: int = 0, bootstrap: int = 1000) -> dict:
    labels_sr = ["Supported", "Refuted"]
    data = data.copy()
    data["evidence"] = data["evidence"].map(clean_evidence)
    out = {"length_probe": length_probe(data, seed)}

    variants = {"cleaned_masked_own_language": None, "cleaned_masked_all_languages": None}
    frames = {}
    for name in variants:
        frame = data.copy()
        if name.endswith("own_language"):
            frame["evidence"] = [mask_verdict_words(t, l) for t, l in zip(frame["evidence"], frame["lang"])]
        else:
            frame["evidence"] = frame["evidence"].map(mask_all_languages)
        frames[name] = frame

    test_idx = data[data["split"] == "test"].index
    matched = {lang: length_matched_index(data.loc[test_idx], lang, seed=seed) for lang in ("uk", "ru")}
    out["length_matched_sizes"] = {lang: {"claims": int(len(ix)),
                                          "of_supported_refuted": int(((data.loc[test_idx, "lang"] == lang)
                                                                       & data.loc[test_idx, "label"].isin(labels_sr)).sum())}
                                   for lang, ix in matched.items()}

    for name, frame in frames.items():
        train, test = frame[frame["split"] == "train"], frame[frame["split"] == "test"]
        out[name] = {}
        for key in ("evidence", "claim+evidence"):
            text = INPUTS[key]
            model = make_model(1.0, seed).fit(text(train), train["label"])
            pred = pd.Series(model.predict(text(test)), index=test.index)
            res = {"macro_f1": macro_f1(test["label"], pred),
                   "macro_f1_ci95": bootstrap_ci(test["label"], pred, n=bootstrap, seed=seed),
                   "per_language": per_language(test, pred.to_numpy())}
            for lang, ix in matched.items():
                if len(ix):
                    res["length_matched_" + lang] = {
                        "macro_f1": macro_f1(test.loc[ix, "label"], pred[ix], labels=labels_sr),
                        "macro_f1_ci95": bootstrap_ci_labels(test.loc[ix, "label"], pred[ix], labels_sr, bootstrap, seed),
                        "n": int(len(ix))}
            out[name][key] = res

    # Length probe on the matched subsets: should fall to chance by construction (a check, not a finding).
    probe = length_probe(data, seed)
    out["length_probe_matched_check"] = {}
    train = data[data["split"] == "train"]
    for lang, ix in matched.items():
        tr = train[train["lang"] == lang]
        if len(ix) and not tr.empty:
            m = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
            m.fit(log_length(tr["evidence"]), tr["label"])
            p = m.predict(log_length(data.loc[ix, "evidence"]))
            out["length_probe_matched_check"][lang] = macro_f1(data.loc[ix, "label"], p, labels=labels_sr)
    out["verdict_cue_patterns"] = VERDICT_CUES
    return out


def controls_table(r: dict) -> str:
    lines = ["| Input | Evidence | Overall | en | uk | ru | zh | uk, length-matched | ru, length-matched |",
             "|---|---|---|---|---|---|---|---|---|"]
    lp = r["length_probe"]
    lines.append("| length only (per-language model) | cleaned | {:.3f} | {} | | |".format(
        lp["macro_f1"], " | ".join("{:.3f}".format(lp["per_language"][l]["macro_f1"]) for l in LANGS)))
    for name in ("cleaned_masked_own_language", "cleaned_masked_all_languages"):
        for key in ("evidence", "claim+evidence"):
            x = r[name][key]
            lines.append("| {} | {} | {:.3f} | {} | {} | {} |".format(
                key, name.replace("cleaned_masked_", "verdict words removed, "), x["macro_f1"],
                " | ".join("{:.3f}".format(x["per_language"][l]["macro_f1"]) for l in LANGS),
                "{:.3f} (n={})".format(x["length_matched_uk"]["macro_f1"], x["length_matched_uk"]["n"]) if "length_matched_uk" in x else "",
                "{:.3f} (n={})".format(x["length_matched_ru"]["macro_f1"], x["length_matched_ru"]["n"]) if "length_matched_ru" in x else ""))
    return "\n".join(lines)
