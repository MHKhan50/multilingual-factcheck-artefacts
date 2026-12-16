import numpy as np
import pandas as pd

from civintel_agentbench.controls import length_matched_index, mask_all_languages, run_controls


def synthetic(n=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for split in ("train", "validate", "test"):
        for lang in ("en", "uk", "ru", "zh"):
            for i in range(n):
                label = ["Supported", "Refuted", "NEI"][i % 3] if lang in ("en", "zh") else ["Supported", "Refuted"][i % 2]
                length = int(rng.integers(50, 120) if label == "Supported" else rng.integers(80, 400))
                rows.append({"split": split, "lang": lang, "label": label, "claim": f"claim {i} {lang}",
                             "evidence": ("word " * (length // 5)) + ("fake " if label == "Refuted" else "")})
    return pd.DataFrame(rows)


def test_mask_all_languages_removes_foreign_cues():
    assert "фейк" not in mask_all_languages("This is фейк news, fake")
    assert "fake" not in mask_all_languages("Це fake").lower()


def test_length_matched_is_balanced():
    d = synthetic()
    t = d[d.split == "test"]
    ix = length_matched_index(t, "uk")
    c = t.loc[ix, "label"].value_counts()
    assert c["Supported"] == c["Refuted"] and len(ix) > 0


def test_run_controls_end_to_end():
    r = run_controls(synthetic(), bootstrap=50)
    assert 0 <= r["length_probe"]["macro_f1"] <= 1
    assert "length_matched_uk" in r["cleaned_masked_all_languages"]["evidence"]


def test_matched_interval_contains_point_estimate():
    r = run_controls(synthetic(), bootstrap=200)
    m = r["cleaned_masked_all_languages"]["evidence"]["length_matched_uk"]
    lo, hi = m["macro_f1_ci95"]
    assert lo - 1e-9 <= m["macro_f1"] <= hi + 1e-9
