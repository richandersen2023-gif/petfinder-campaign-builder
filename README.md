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

Campaign success (DonorsChoose, 871k projects 2013-2018). Trained on projects posted before 2017, tested on 2017-2018 (248k):

| Model | AUC | Brier |
|---|---|---|
| Always predict "funded" | 0.500 | 0.147 |
| Logistic, goal size only | 0.694 | 0.136 |
| LightGBM, transferable features (goal, creator's prior campaigns, text lengths, timing) | 0.713 | 0.135 |
| LightGBM, all features incl. school subject/grade | 0.735 | 0.131 |

The app uses the transferable model, since pet campaigns have the same fields. Goal size matters most: 97% of goals under $200 were funded vs 59% over $1,500.
Known issues: it under-predicts by about 5-10 points on 2017-2018 because the overall funded rate rose from 77% to 83%; and the transfer from classroom projects to pet appeals is an assumption we can't test without real pet campaign data.

Donation sizes (466k sampled gifts): median $25, 75th percentile $50; $25 and $50 are the most common amounts (20% and 17% of gifts). Used to set the ask ladder.

## Engagement game and bot filtering
On the donor page, visitors pick the cuter of two shelter photos. After 8 picks a logistic bot detector
(`src/models/bot_detector.py`, `web/models/bot_detector.json`) scores the session from think time, timing
regularity, pointer path, side bias and agreement with the photo model. Verified sessions unlock RM0.10 per vote
from a (simulated) sponsor; flagged sessions unlock nothing. Caps bound the damage of any bot that slips through:
RM2 per device per day, RM200 sponsor pool.

Validation is on simulated sessions (no real labelled bot traffic exists yet), so the honest test is
leave-one-bot-family-out: train without one bot type and test on it.

| Held-out bot family | Simple rule recall | Logistic recall | LightGBM recall | Humans wrongly flagged (logistic) |
|---|---|---|---|---|
| Scripted fixed-interval | 99.5% | 100% | 100% | 0.1% |
| Random delays | 30% | 100% | 100% | 0.1% |
| Headless bot faking mouse + timing | 10% | 63% | 0% | 0.1% |
| Paid click farm | 0% | 45% | 7% | 0.0% |

LightGBM is perfect in-distribution but collapses on bot types it hasn't seen, so we ship the logistic model.
Phone taps have no pointer path, so for touch sessions the two pointer features are imputed with typical human values.

## Kaggle notebook
`notebooks/pawfund_models.ipynb` (source: `notebooks/pawfund_models.py`) trains and validates every model end to end and
exports the app's model files. The exported `adoption.json`, `campaign.json`, `bot_detector.json`, `photo_calibration.json`
and `photo_appeal_fp16.onnx` are byte-identical to the ones in `web/models/`.
