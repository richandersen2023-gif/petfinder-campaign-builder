"""Campaign-success model on DonorsChoose (2013-2018): P(campaign reaches its goal) from launch-time features.
Time-based validation: train on projects posted before 2017, test on 2017-2018.
'Transferable' model uses only features a pet campaign also has (goal, creator's prior campaigns, text lengths, timing)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
P = pd.read_csv(sys.argv[1], dtype={"pid":str})
P["y"] = (P.status=="Fully Funded").astype(int)
P["cost"] = pd.to_numeric(P.cost.astype(str).str.replace(r"[$,]","",regex=True), errors="coerce")
P["posted"] = pd.to_datetime(P.posted, errors="coerce"); P = P.dropna(subset=["cost","posted"])
P["log_cost"] = np.log1p(P.cost); P["month"] = P.posted.dt.month; P["dow"] = P.posted.dt.dayofweek
P["log_seq"] = np.log1p(pd.to_numeric(P.teacher_seq, errors="coerce").fillna(1))
P["title_len"] = P.title.fillna("").str.len()
for c in ["ptype","subject","grade","resource"]: P[c] = P[c].astype("category")
print(P.shape, "funded rate", P.y.mean().round(3), "years", P.posted.dt.year.min(), P.posted.dt.year.max())
tr = P.posted < "2017-01-01"; te = ~tr; print("train", tr.sum(), "test", te.sum(), "test funded rate", P.y[te].mean().round(3))
transfer = ["log_cost","log_seq","title_len","essay_len","essay_words","essay_excl","month","dow"]
full = transfer + ["ptype","subject","grade","resource"]
res = {}
res["majority (always funded)"] = np.full(te.sum(), P.y[tr].mean())
lr = LogisticRegression().fit(P.loc[tr,["log_cost"]], P.y[tr]); res["logistic, goal only"] = lr.predict_proba(P.loc[te,["log_cost"]])[:,1]
for name, f in [("LightGBM, transferable features", transfer), ("LightGBM, all features", full)]:
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(P.loc[tr,f], P.y[tr]); res[name] = m.predict_proba(P.loc[te,f])[:,1]
    if f is transfer: mt = m
yt = P.y[te].values
for k,v in res.items():
    auc = roc_auc_score(yt,v) if v.std()>0 else 0.5; print(f"{k:34s} AUC {auc:.3f}  Brier {brier_score_loss(yt,v):.4f}")
p = res["LightGBM, transferable features"]; T = P[te].assign(p=p)
print("\ncalibration (transferable): predicted vs actual by decile")
T["dec"] = pd.qcut(T.p, 10, labels=False); print(T.groupby("dec")[["p","y"]].mean().round(3).T)
print("\nfunded rate by goal size (test set):")
T["goal_bin"] = pd.cut(T.cost, [0,200,350,500,750,1000,1500,3000,1e9]); print(T.groupby("goal_bin", observed=True).agg(n=("y","size"), funded=("y","mean"), pred=("p","mean")).round(3))
print("\nfunded rate by creator's prior campaigns:"); T["seq_bin"] = pd.cut(np.expm1(T.log_seq), [0,1,2,5,20,1e6])
print(T.groupby("seq_bin", observed=True).agg(n=("y","size"), funded=("y","mean")).round(3))
print("\nimportance:", dict(sorted(zip(transfer, mt.feature_importances_), key=lambda x:-x[1])))
mt.booster_.save_model(sys.argv[2]); print("saved", sys.argv[2])
