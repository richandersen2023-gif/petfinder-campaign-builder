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
