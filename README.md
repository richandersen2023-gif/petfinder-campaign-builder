# PetFinder Campaign Builder

Entry for the Kaggle hackathon **PetFinder.my - AI Fur Good**.

A rescuer uploads a pet's photos and a few details. Small models that run in the browser:

1. pick the most appealing photo (trained on PetFinder Pawpularity images),
2. estimate how long the pet will wait for adoption and what that care costs (trained on PetFinder Adoption Prediction data),
3. set a fundraising goal and "sponsor a week of care" ask ladder,

then publish a shareable campaign page with simulated payment and sponsor-match hooks.

## Layout
- `src/models/` training and validation scripts
- `notebooks/` the Kaggle notebook
- `data/` local datasets (not committed; download from Kaggle)

## First results (Dec 16, 2026)
Adoption speed, 5-fold CV grouped by rescuer (quadratic weighted kappa):

| Model | QWK |
|---|---|
| Majority class | -0.03 |
| Logistic regression, 6 features | 0.14 |
| LightGBM, 22 tabular features | 0.28 (rounded), 0.38 (tuned thresholds, optimistic) |

Photo appeal (Pawpularity, 9,912 photos), 5-fold CV, MobileNetV3-Large embeddings + small head:

| Model | RMSE | Corr |
|---|---|---|
| Predict the mean | 20.59 | 0.00 |
| Linear model on the 12 photo flags | 20.59 | 0.02 |
| Ridge on embeddings | 18.70 | 0.43 |
| SVR on embeddings | 18.47 | 0.46 |

Picking the more popular of two photos: 64.5% of random pairs, 74% when scores differ by 20+ points, 79% at 30+.
Known weakness: predictions shrink toward the middle (top-decile photos average 85 but are predicted 46), so we use the score to rank photos, not as an absolute number.

Browser model: `web/models/photo_appeal_fp16.onnx` (8.4 MB, MobileNetV3 + ridge head, fp16 weights). Matches the fp32 model on 400 real photos (Spearman 0.9999). int8 dynamic quantization was rejected (Spearman 0.72).
