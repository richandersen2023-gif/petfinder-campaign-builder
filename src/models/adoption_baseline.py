import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = sys.argv[1]
df = pd.read_csv(f"{D}/train/train.csv")
y = df.AdoptionSpeed.values
print(df.shape, "\nclass dist:", np.bincount(y)/len(y))
print("rescuers:", df.RescuerID.nunique(), "top rescuer share:", df.RescuerID.value_counts().iloc[0]/len(df))
df["desc_len"] = df.Description.fillna("").str.len()
df["name_missing"] = df.Name.isna().astype(int)
df["rescuer_count"] = df.groupby("RescuerID").PetID.transform("count")
feats = ["Type","Age","Breed1","Breed2","Gender","Color1","Color2","Color3","MaturitySize","FurLength",
         "Vaccinated","Dewormed","Sterilized","Health","Quantity","Fee","State","VideoAmt","PhotoAmt",
         "desc_len","name_missing","rescuer_count"]
X = df[feats]; g = df.RescuerID
gkf = GroupKFold(5)
qwk = lambda a,b: cohen_kappa_score(a,b,weights="quadratic")

def cut(p, t): return np.digitize(p, t)
def fit_t(p, yt):
    t = np.array([0.5,1.5,2.5,3.5])
    for _ in range(3):
        for i in range(4):
            best = (qwk(yt, cut(p,t)), t[i])
            for c in np.linspace(t[i]-0.5, t[i]+0.5, 41):
                tt=t.copy(); tt[i]=c; tt.sort(); s=qwk(yt,cut(p,tt))
                if s>best[0]: best=(s,c)
            t[i]=best[1]; t.sort()
    return t
oof_lgb = np.zeros(len(df)); oof_lr = np.zeros(len(df)); maj=[]
for tr, va in gkf.split(X, y, g):
    maj.append(np.full(len(va), np.bincount(y[tr]).argmax()))
    m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(X.iloc[tr], y[tr]); oof_lgb[va] = m.predict(X.iloc[va])
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X.iloc[tr][["Age","PhotoAmt","Fee","Quantity","desc_len","Type"]], y[tr])
    oof_lr[va] = lr.predict(X.iloc[va][["Age","PhotoAmt","Fee","Quantity","desc_len","Type"]])
yv = np.concatenate([y[va] for _,va in gkf.split(X,y,g)])
print("majority-class QWK:", round(qwk(yv, np.concatenate(maj)),4))
print("logreg(6 feats) QWK:", round(qwk(y, oof_lr),4), "acc", round(accuracy_score(y, oof_lr),3))
t = fit_t(oof_lgb, y)
print("LightGBM QWK (naive round):", round(qwk(y, np.clip(np.rint(oof_lgb),0,4).astype(int)),4))
print("LightGBM QWK (tuned thresholds, optimistic):", round(qwk(y, cut(oof_lgb,t)),4), "thresholds", t.round(2))
print("P(not adopted in 100d) by predicted bucket:")
b = cut(oof_lgb,t); print(pd.crosstab(b, y==4, normalize="index").round(3))
imp = pd.Series(m.feature_importances_, feats).sort_values(ascending=False); print(imp.head(10))
