# Next experiment (not run): can text features beat the age-only rule by more?
Status 2026-12-23: not run, because the competition data cannot be reached from the cloud workspace (Kaggle only, no redistribution). Nothing in the shipped model or the Writeup changed.

Known ceiling: gradient boosting on the same 17 profile fields adds only +0.014 AUC over the shipped logistic regression, so non-linear tabular models will not help much. Remaining candidates:
1. Description text: TF-IDF of the 100 most frequent words, plus a logistic layer. Cost: about 100 more coefficients in model.json (about 2 KB more). Keep only if it adds at least +0.01 AUC with a cluster-bootstrap CI above 0.
2. Photo count and quality flags already in the data (PhotoAmt, VideoAmt are used). Image pixels are not in the free starter data; skip.

Protocol (fixed before looking at results): hold out 20% of RescuerIDs once, never used for choices. Pick features and C by 5-fold GroupKFold on the other 80%. Report the held-out AUC once. If the gain over the shipped model is not clearly positive, change nothing.
Cost check after any change: model size, scoring microseconds per profile, egress per 1,000 users must stay in the same order (2.4 KB, 26 microseconds, EUR 0.02).
Run on Kaggle in a copy of the notebook when the Mac browser is back.
