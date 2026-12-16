# RU22Fact controls for the genre explanation

Test split, macro-F1; length-matched columns over Supported and Refuted, equal numbers per length decile.

| Input | Evidence | Overall | en | uk | ru | zh | uk, length-matched | ru, length-matched |
|---|---|---|---|---|---|---|---|---|
| length only (per-language model) | cleaned | 0.388 | 0.180 | 0.947 | 0.534 | 0.464 | | |
| evidence | verdict words removed, own_language | 0.675 | 0.625 | 0.989 | 0.975 | 0.704 | 0.987 (n=116) | 0.953 (n=128) |
| claim+evidence | verdict words removed, own_language | 0.680 | 0.630 | 0.993 | 0.966 | 0.722 | 0.991 (n=116) | 0.941 (n=128) |
| evidence | verdict words removed, all_languages | 0.683 | 0.636 | 0.989 | 0.976 | 0.715 | 0.991 (n=116) | 0.957 (n=128) |
| claim+evidence | verdict words removed, all_languages | 0.680 | 0.632 | 0.990 | 0.966 | 0.714 | 0.987 (n=116) | 0.941 (n=128) |
