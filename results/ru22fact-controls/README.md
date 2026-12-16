# RU22Fact controls (Kaggle CPU, 16 December 2026)

Produced by `notebooks/kaggle_controls_cpu.ipynb` (`civintel ru22fact-controls`). Point estimates are used as
reported. In this run the 95% intervals for the length-matched subsets (`length_matched_uk`, `length_matched_ru`)
were computed over three labels although these subsets contain only Supported and Refuted, so they do not bracket
the point estimates and are not used; the code has since been corrected (`bootstrap_ci_labels`). The other intervals
are unaffected.
