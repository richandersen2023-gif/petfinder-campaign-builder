"""Bot detector for the photo-voting game. Each session = a visitor's first 8 votes.
Real labelled bot traffic doesn't exist for this product yet, so we simulate humans and 4 bot families,
and validate with leave-one-bot-family-out to measure how well it generalises to a bot type it never saw.
Human choices follow the photo model's appeal scores (Pawpularity pairs), bots don't look at photos."""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, precision_score, recall_score
rng = np.random.default_rng(7); V = 8
paw = pd.read_csv(sys.argv[1]).Pawpularity.values
def pairs(n):
    a, b = rng.choice(paw, (2, n, V)); return a, b
def session(kind):
    a, b = pairs(1); a, b = a[0], b[0]; d = (a - b) / 20
    if kind == "human":
        rt = rng.lognormal(np.log(rng.uniform(1.0, 3.0)), 0.45, V)              # think time, seconds
        moves = rng.poisson(rng.uniform(8, 40), V)                               # pointer events before click
        straight = np.clip(rng.normal(0.75, 0.12, V), 0.3, 0.99)                 # path straightness (1 = ruler line)
        p_a = 1 / (1 + np.exp(-d * rng.uniform(0.6, 1.4)))
        left = rng.random(V) < p_a; touch = rng.random() < 0.55; wd = 0
    elif kind == "scripted":                                                     # fixed-interval script, no pointer
        rt = np.full(V, rng.uniform(0.2, 1.5)) + rng.normal(0, 0.01, V); moves = np.zeros(V, int)
        straight = np.ones(V); left = np.full(V, rng.random() < 0.5); touch = False; wd = rng.random() < 0.6
    elif kind == "jitter":                                                       # random delays, random choices
        rt = rng.uniform(0.3, 3.0, V); moves = rng.poisson(1, V); straight = np.clip(rng.normal(0.98, 0.02, V), 0, 1)
        left = rng.random(V) < 0.5; touch = False; wd = rng.random() < 0.3
    elif kind == "mimic":                                                        # headless bot faking human timing + mouse
        rt = rng.lognormal(np.log(1.6), 0.25, V); moves = rng.poisson(15, V); straight = np.clip(rng.normal(0.95, 0.03, V), 0, 1)
        left = rng.random(V) < 0.5; touch = False; wd = rng.random() < 0.1
    elif kind == "farm":                                                         # paid click-farm humans going fast
        rt = rng.lognormal(np.log(0.6), 0.3, V); moves = rng.poisson(5, V); straight = np.clip(rng.normal(0.85, 0.08, V), 0.3, 0.99)
        left = rng.random(V) < rng.uniform(0.7, 1.0); touch = rng.random() < 0.8; wd = 0
    agree = np.mean(left == (a > b))
    return dict(rt_median=np.median(rt), rt_cv=rt.std() / rt.mean(), rt_min=rt.min(), moves_mean=moves.mean(),
                moves_zero=np.mean(moves == 0), straight_mean=straight.mean(), left_ratio=left.mean(),
                agree_model=agree, touch=int(touch), webdriver=int(wd), kind=kind)
kinds = {"human": 6000, "scripted": 1000, "jitter": 1000, "mimic": 1000, "farm": 1000}
df = pd.DataFrame([session(k) for k, n in kinds.items() for _ in range(n)])
df["y"] = (df.kind != "human").astype(int); F = [c for c in df.columns if c not in ("kind", "y")]
mk = lambda: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=30, verbose=-1)
print("Leave-one-bot-family-out (train without that family, test on held-out humans + that family):")
hum = df[df.kind == "human"].index.values.copy(); rng.shuffle(hum); h_te, h_tr = hum[:1500], hum[1500:]
rows = []
for fam in ["scripted", "jitter", "mimic", "farm"]:
    tr = np.r_[h_tr, df[(df.kind != "human") & (df.kind != fam)].index]; te = np.r_[h_te, df[df.kind == fam].index]
    for name, m in [("rule: webdriver or rt_cv<0.05", None), ("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))), ("LightGBM", mk())]:
        if m is None: p = ((df.loc[te, "webdriver"] == 1) | (df.loc[te, "rt_cv"] < 0.05)).astype(float).values
        else: p = m.fit(df.loc[tr, F], df.y[tr]).predict_proba(df.loc[te, F])[:, 1]
        yt = df.y[te].values; pred = p >= 0.5
        rows.append(dict(held_out=fam, model=name, auc=roc_auc_score(yt, p) if len(set(p))>1 else 0.5, bot_recall=recall_score(yt, pred), human_false_flag=pred[yt == 0].mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
m = mk().fit(df[F], df.y)
from sklearn.model_selection import cross_val_predict
p = cross_val_predict(mk(), df[F], df.y, cv=5, method="predict_proba")[:, 1]
print("\n5-fold CV all families: AUC", round(roc_auc_score(df.y, p), 4), "| humans flagged at 0.5:", round((p[df.y == 0] >= .5).mean(), 4))
print("recall by family:", df.assign(p=p)[df.y == 1].groupby("kind").p.apply(lambda s: round((s >= .5).mean(), 3)).to_dict())
m.booster_.save_model("/tmp/bot_lgb.txt"); json.dump(F, open("/tmp/bot_features.json", "w")); print("features", F)

# Ship the logistic model: it generalises far better to unseen bot families than LightGBM (see table above).
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(df[F], df.y)
sc, cl = lr[0], lr[1]
json.dump({"features": F, "mean": sc.mean_.round(6).tolist(), "scale": sc.scale_.round(6).tolist(),
           "coef": cl.coef_[0].round(6).tolist(), "intercept": round(float(cl.intercept_[0]), 6), "votes_per_session": V},
          open(sys.argv[2], "w"), indent=1)
print("coefficients:", dict(zip(F, cl.coef_[0].round(2))))
