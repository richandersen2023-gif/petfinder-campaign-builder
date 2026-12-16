"""Adoption-wait model using only fields a rescuer types into the app; exported as LightGBM JSON for the browser.
Validated with 5-fold CV grouped by rescuer. Output: probabilities over AdoptionSpeed 0-4, turned into expected days in care."""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score, log_loss
D, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(f"{D}/train/train.csv")
df["desc_len"] = df.Description.fillna("").str.len()
df["mixed_breed"] = ((df.Breed1 == 307) | (df.Breed2 > 0)).astype(int)   # 307 = "Mixed Breed"
F = ["Type","Age","Gender","MaturitySize","FurLength","Vaccinated","Dewormed","Sterilized","Health",
     "Quantity","Fee","State","PhotoAmt","desc_len","mixed_breed"]
X, y, g = df[F], df.AdoptionSpeed.values, df.RescuerID
DAYS = np.array([0, 4, 19, 60, 120])   # class midpoints in days; class 4 (not adopted by day 100) capped at 120
P = np.zeros((len(df),5)); prior = np.zeros((len(df),5))
params = dict(objective="multiclass", n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
for tr, va in GroupKFold(5).split(X, y, g):
    P[va] = lgb.LGBMClassifier(**params).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])
    prior[va] = np.bincount(y[tr], minlength=5)/len(tr)
ed = P @ DAYS; true_d = DAYS[y]
print("log loss: model", round(log_loss(y,P),4), "class-prior baseline", round(log_loss(y,prior),4))
print("QWK (argmax of expected class):", round(cohen_kappa_score(y, np.clip(np.rint(P@np.arange(5)),0,4).astype(int), weights="quadratic"),4))
print("expected-days MAE: model", round(np.abs(ed-true_d).mean(),1), "baseline", round(np.abs(prior@DAYS-true_d).mean(),1))
q = pd.qcut(ed, 5, labels=False); print(pd.DataFrame({"pred_days":ed,"true_days":true_d,"q":q}).groupby("q").mean().round(1).T)
m = lgb.LGBMClassifier(**params).fit(X, y)
json.dump({"features":F, "days":DAYS.tolist(), "model":m.booster_.dump_model()}, open(out,"w"))
print("saved", out)
