"""Train and validate the photo-appeal head on MobileNetV3 embeddings (5-fold CV, baselines, error analysis)."""
import sys, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
df = pd.read_csv(sys.argv[1]); E = np.load(sys.argv[2]); y = df.Pawpularity.values.astype(float)
flags = [c for c in df.columns if c not in ("Id","Pawpularity")]
rmse = lambda a,b: mean_squared_error(a,b)**0.5
skf = StratifiedKFold(5, shuffle=True, random_state=42); bins = pd.qcut(y, 10, labels=False)
oof = {k: np.zeros(len(y)) for k in ["mean","flags","ridge","svr"]}
En = E / np.linalg.norm(E, axis=1, keepdims=True)
for tr, va in skf.split(E, bins):
    oof["mean"][va] = y[tr].mean()
    oof["flags"][va] = LinearRegression().fit(df[flags].iloc[tr], y[tr]).predict(df[flags].iloc[va])
    oof["ridge"][va] = Ridge(alpha=30).fit(En[tr], y[tr]).predict(En[va])
    oof["svr"][va] = SVR(C=8, epsilon=1.0).fit(En[tr], y[tr]).predict(En[va])
for k,v in oof.items(): print(f"{k:6s} RMSE {rmse(y,v):.3f}  corr {np.corrcoef(y,v)[0,1] if v.std()>0 else 0:.3f}")
p = oof["svr"]
# pairwise: given two photos, does the model pick the more popular one?
rng = np.random.default_rng(0); i, j = rng.integers(0,len(y),(2,200000)); d = y[i]-y[j]
for gap in [0,10,20,30]:
    m = np.abs(d) > gap; acc = ((p[i]-p[j])[m]*d[m] > 0).mean(); print(f"pairwise acc |gap|>{gap}: {acc:.3f} (n={m.sum()})")
print("error analysis (SVR RMSE by group):")
for f in ["Blur","Human","Occlusion","Group","Collage"]:
    for v in [0,1]:
        m = df[f]==v; print(f"  {f}={v}: n={m.sum():5d} rmse={rmse(y[m],p[m]):.2f} mean-baseline={rmse(y[m],oof['mean'][m]):.2f}")
print("by true score decile: true mean vs pred mean")
print(pd.DataFrame({"t":y,"p":p,"b":bins}).groupby("b")[["t","p"]].mean().round(1).T)
