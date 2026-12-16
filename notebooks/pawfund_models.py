# %% [markdown]
# # PawFund Campaign Builder: the models behind the app
#
# **Live app:** https://richandersen2023-gif.github.io/petfinder-campaign-builder/ ·
# **Code:** https://github.com/richandersen2023-gif/petfinder-campaign-builder
#
# PawFund turns one rescue pet into a fundable online campaign. Four small models do the work, and all of them run
# in the visitor's browser, so there is no inference server to pay for:
#
# | # | Model | Product decision it drives | Data |
# |---|---|---|---|
# | 1 | Adoption wait (LightGBM, 5 classes) | How many weeks of care to fund | PetFinder.my Adoption Prediction (14,993 pets) |
# | 2 | Photo appeal (MobileNetV3 + ridge, ONNX) | Which photo becomes the campaign cover | PetFinder.my Pawpularity (9,912 photos) |
# | 3 | Campaign success (LightGBM, binary) | How to split the need into milestones donors will finish | DonorsChoose.org (871k projects, 2013-2018) |
# | 4 | Bot detector (logistic regression) | Whether game votes unlock sponsor money | Simulated sessions (no labelled bot data exists) |
#
# Every section has a baseline, honest validation and an error analysis. The last section exports the exact files the app loads,
# and estimates hosting cost per 1,000 users against expected funds raised.
#
# **To run on Kaggle:** add the datasets *PetFinder.my Adoption Prediction*, *PetFinder.my Pawpularity Score* and
# *DonorsChoose.org Open Data* (or the competition's own data), and turn **Internet on** (to download ImageNet weights for MobileNetV3).
# Runs in about 10 minutes on CPU.

# %%
import os, glob, csv, gzip, json, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (cohen_kappa_score, log_loss, mean_squared_error, roc_auc_score,
                             brier_score_loss, recall_score)
warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
INPUT = os.environ.get("PAWFUND_INPUT", "/kaggle/input")
OUT = os.environ.get("PAWFUND_OUT", "/kaggle/working/app_models")
os.makedirs(OUT, exist_ok=True)

def find(name, must=()):
    """Find a data file anywhere under INPUT whose header contains the given columns."""
    for p in sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True)):
        try:
            head = pd.read_csv(p, nrows=2).columns
        except Exception:
            continue
        if all(c in head for c in must):
            return p
    return None

ADOPT = find("train.csv", ["AdoptionSpeed", "RescuerID"])
PAW = find("train.csv", ["Pawpularity"])
PAW_IMG = os.path.join(os.path.dirname(PAW), "train") if PAW else None
PROJECTS = find("Projects.csv", ["Project Cost"]) or find("projects_slim.csv.gz", ["cost"])
DONATIONS = find("Donations.csv", ["Donation Amount"]) or find("donations_sample10.csv.gz", ["amount"])
print(json.dumps(dict(ADOPT=ADOPT, PAW=PAW, PAW_IMG=PAW_IMG, PROJECTS=PROJECTS, DONATIONS=DONATIONS), indent=1))

# %% [markdown]
# ## 1. Adoption wait: how long will this pet need care?
#
# The app asks the rescuer only what they know (type, age, sex, size, fur, vaccination, deworming, sterilization, health,
# state, fee, number of photos, story length, mixed breed). We predict the five *AdoptionSpeed* classes and convert them to
# expected days in care, which sets the fundraising goal.
#
# **Validation:** 5-fold CV **grouped by RescuerID**, because the real test set has unseen rescuers and big rescuers would
# otherwise leak between folds.

# %%
df = pd.read_csv(ADOPT)
df["desc_len"] = df.Description.fillna("").str.len()
df["mixed_breed"] = ((df.Breed1 == 307) | (df.Breed2 > 0)).astype(int)   # 307 = "Mixed Breed"
F_ADOPT = ["Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
           "Quantity", "Fee", "State", "PhotoAmt", "desc_len", "mixed_breed"]
X, y, g = df[F_ADOPT], df.AdoptionSpeed.values, df.RescuerID
DAYS = np.array([0, 4, 19, 60, 120])   # class midpoints in days; class 4 (not adopted within 100 days) capped at 120
print(df.shape, "class shares:", np.round(np.bincount(y) / len(y), 3))

ADOPT_PARAMS = dict(objective="multiclass", n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
P = np.zeros((len(df), 5)); prior = np.zeros((len(df), 5)); p_lr = np.zeros((len(df), 5))
for tr, va in GroupKFold(5).split(X, y, g):
    prior[va] = np.bincount(y[tr], minlength=5) / len(tr)
    p_lr[va] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])
    P[va] = lgb.LGBMClassifier(**ADOPT_PARAMS).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])
qwk = lambda a, b: cohen_kappa_score(a, b, weights="quadratic")
true_days = DAYS[y]
res = pd.DataFrame({
    "log loss": [log_loss(y, prior), log_loss(y, p_lr), log_loss(y, P)],
    "QWK (expected class)": [0, qwk(y, np.rint(p_lr @ np.arange(5)).astype(int)), qwk(y, np.clip(np.rint(P @ np.arange(5)), 0, 4).astype(int))],
    "days MAE": [np.abs(prior @ DAYS - true_days).mean(), np.abs(p_lr @ DAYS - true_days).mean(), np.abs(P @ DAYS - true_days).mean()],
}, index=["class prior (baseline)", "logistic regression", "LightGBM (shipped)"]).round(3)
res

# %% [markdown]
# **Calibration of expected days**, the number the app actually uses. Pets are split into fifths by predicted days:

# %%
ed = P @ DAYS
cal = pd.DataFrame({"predicted days": ed, "actual days": true_days, "fifth": pd.qcut(ed, 5, labels=False)}).groupby("fifth").mean().round(1)
print(cal.T)
q5 = pd.qcut(ed, 5, labels=False)
print("Share never adopted within 100 days: fastest fifth", round((y[q5 == 0] == 4).mean(), 3), "| slowest fifth", round((y[q5 == 4] == 4).mean(), 3))

# %% [markdown]
# **Error analysis:** where is the wait estimate worst?

# %%
err = pd.DataFrame({"abs_err": np.abs(ed - true_days), "Type": df.Type.map({1: "dog", 2: "cat"}),
                    "age_band": pd.cut(df.Age, [-1, 3, 12, 36, 1000], labels=["<=3m", "4-12m", "1-3y", ">3y"]),
                    "photos": pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"])})
for c in ["Type", "age_band", "photos"]:
    print(err.groupby(c, observed=True).abs_err.agg(["count", "mean"]).round(1), "\n")

# %% [markdown]
# The model is calibrated at the group level (predicted and actual days per fifth agree within ~1 day), but individual
# errors are large (MAE ~37 days vs ~41 for the prior). Adoption depends on things a form can't capture, such as luck,
# the rescuer's network and photo quality. **Product consequence:** the app funds care in weekly milestones, so if a pet
# is adopted early the remaining milestones simply never open, and money isn't stranded.

# %% [markdown]
# ## 2. Photo appeal: which photo should be the cover?
#
# MobileNetV3-Large (ImageNet weights, 5.5M params) gives a 1,280-d embedding; a small regression head predicts Pawpularity.
# It is small enough to run on a phone through ONNX Runtime Web.

# %%
import torch, torchvision
from PIL import Image
torch.set_num_threads(os.cpu_count() or 4)
W = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2
bb = torchvision.models.mobilenet_v3_large(weights=W).eval(); bb.classifier = bb.classifier[:1]
tf = W.transforms()
paw = pd.read_csv(PAW); yp = paw.Pawpularity.values.astype(float)
t0 = time.time(); feats = []
with torch.no_grad():
    for i in range(0, len(paw), 64):
        x = torch.stack([tf(Image.open(f"{PAW_IMG}/{j}.jpg").convert("RGB")) for j in paw.Id[i:i + 64]])
        feats.append(bb(x).numpy())
E = np.concatenate(feats); En = E / np.linalg.norm(E, axis=1, keepdims=True)
print(E.shape, f"{time.time() - t0:.0f}s")

# %%
flags = [c for c in paw.columns if c not in ("Id", "Pawpularity")]
rmse = lambda a, b: mean_squared_error(a, b) ** 0.5
skf = StratifiedKFold(5, shuffle=True, random_state=SEED); bins = pd.qcut(yp, 10, labels=False)
oof = {k: np.zeros(len(yp)) for k in ["predict the mean", "12 photo flags (linear)", "ridge on embeddings (shipped)", "SVR on embeddings"]}
for tr, va in skf.split(En, bins):
    oof["predict the mean"][va] = yp[tr].mean()
    oof["12 photo flags (linear)"][va] = LinearRegression().fit(paw[flags].iloc[tr], yp[tr]).predict(paw[flags].iloc[va])
    oof["ridge on embeddings (shipped)"][va] = Ridge(alpha=30).fit(En[tr], yp[tr]).predict(En[va])
    oof["SVR on embeddings"][va] = SVR(C=8, epsilon=1.0).fit(En[tr], yp[tr]).predict(En[va])
rng = np.random.default_rng(0); i1, i2 = rng.integers(0, len(yp), (2, 200000)); dlt = yp[i1] - yp[i2]
def pair_acc(p, gap):
    m = np.abs(dlt) > gap; return ((p[i1] - p[i2])[m] * dlt[m] > 0).mean()
pd.DataFrame({k: {"RMSE": rmse(yp, v), "corr": np.corrcoef(yp, v)[0, 1] if v.std() else 0,
                  "pick better of 2 (any gap)": pair_acc(v, 0) if v.std() else .5,
                  "pick better of 2 (gap>20)": pair_acc(v, 20) if v.std() else .5} for k, v in oof.items()}).T.round(3)

# %% [markdown]
# The app uses the score to **rank a rescuer's own photos**, so pairwise accuracy is the metric that matters: 64.5% overall
# and ~74% when two photos differ by 20+ points. We ship ridge (a single linear layer, so backbone + head export as one ONNX
# graph) rather than SVR, a 0.2 RMSE trade for a much simpler browser model.
#
# **Error analysis:** predictions shrink toward the middle, so we show a *percentile vs shelter photos*, never a grade.

# %%
p_r = oof["ridge on embeddings (shipped)"]
print(pd.DataFrame({"true": yp, "pred": p_r, "decile": bins}).groupby("decile")[["true", "pred"]].mean().round(1).T)
for f in ["Blur", "Human", "Occlusion", "Group", "Collage"]:
    m = paw[f] == 1
    print(f"{f:9s} n={m.sum():5d}  RMSE with flag {rmse(yp[m], p_r[m]):.2f}  without {rmse(yp[~m], p_r[~m]):.2f}")

# %% [markdown]
# **Export to the browser:** backbone + normalisation + ridge head as one ONNX graph, converted to fp16 weights (8.4 MB).
# int8 dynamic quantisation was tried and rejected: its photo ranking agreed with fp32 at only Spearman 0.72.

# %%
ridge = Ridge(alpha=30).fit(En, yp)
class PhotoAppeal(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.bb = bb; self.head = torch.nn.Linear(1280, 1)
        self.head.weight.data = torch.tensor(ridge.coef_[None], dtype=torch.float32)
        self.head.bias.data = torch.tensor([ridge.intercept_], dtype=torch.float32)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):            # x: (N,3,224,224) RGB in [0,1], resized to 256 short side + centre-cropped
        f = self.bb((x - self.mean) / self.std); f = f / f.norm(dim=1, keepdim=True); return self.head(f)
pm = PhotoAppeal().eval()
fp32 = f"{OUT}/photo_appeal.onnx"
torch.onnx.export(pm, torch.rand(1, 3, 224, 224), fp32, input_names=["image"], output_names=["appeal"],
                  dynamic_axes={"image": {0: "n"}, "appeal": {0: "n"}}, opset_version=17, dynamo=False)
try:
    import onnx, onnxruntime as ort
    from onnxconverter_common import float16
    from scipy.stats import spearmanr
    fp16 = f"{OUT}/photo_appeal_fp16.onnx"
    onnx.save(float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True), fp16)
    xs = torch.stack([tf(Image.open(f"{PAW_IMG}/{j}.jpg").convert("RGB")) for j in paw.Id.sample(200, random_state=1)])
    xs = (xs * torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)).numpy()
    a = ort.InferenceSession(fp32).run(None, {"image": xs})[0].ravel(); b = ort.InferenceSession(fp16).run(None, {"image": xs})[0].ravel()
    print(f"fp16 file {os.path.getsize(fp16) / 1e6:.1f} MB, Spearman vs fp32 = {spearmanr(a, b)[0]:.4f}")
except ImportError as e:
    print("onnx/onnxruntime/onnxconverter-common not installed; skipped fp16 conversion:", e)
json.dump({"pred_quantiles": np.percentile(p_r, np.arange(101)).round(3).tolist()}, open(f"{OUT}/photo_calibration.json", "w"))

# %% [markdown]
# ## 3. Campaign success: how big should each goal be?
#
# No public dataset of pet fundraising outcomes exists, so we learn *how goal size and appeal text relate to finishing a
# crowdfunding goal* from DonorsChoose.org, a large public crowdfunding site with a fixed-goal, all-or-nothing model.
#
# **Validation:** time split, train on projects posted before 2017 and test on 2017-2018 (248k), so the test mimics deploying
# the model on future campaigns. The shipped model uses only **transferable** features a pet campaign also has.

# %%
def slim_projects(src):
    """Parse the raw 2.1 GB Projects.csv with the csv module (pandas' default parser misreads ~25% of rows because of
    quotes inside essays) and keep finished projects only."""
    csv.field_size_limit(10**9); rows = []
    with open(src, newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f); next(r)
        for row in r:
            if len(row) != 15 or row[13] not in ("Fully Funded", "Expired"):
                continue
            e = row[6]
            rows.append((row[3], row[4], row[5], len(e), len(e.split()), e.count("!"), row[7], row[9], row[10], row[11], row[12], row[13]))
    return pd.DataFrame(rows, columns=["teacher_seq", "ptype", "title", "essay_len", "essay_words", "essay_excl",
                                       "subject", "grade", "resource", "cost", "posted", "status"])
Pj = slim_projects(PROJECTS) if PROJECTS.endswith("Projects.csv") else pd.read_csv(PROJECTS)
Pj["y"] = (Pj.status == "Fully Funded").astype(int)
Pj["cost"] = pd.to_numeric(Pj.cost.astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
Pj["posted"] = pd.to_datetime(Pj.posted, errors="coerce"); Pj = Pj.dropna(subset=["cost", "posted"])
Pj["log_cost"] = np.log1p(Pj.cost); Pj["month"] = Pj.posted.dt.month; Pj["dow"] = Pj.posted.dt.dayofweek
Pj["log_seq"] = np.log1p(pd.to_numeric(Pj.teacher_seq, errors="coerce").fillna(1))
Pj["title_len"] = Pj.title.fillna("").str.len()
for c in ["ptype", "subject", "grade", "resource"]:
    Pj[c] = Pj[c].astype("category")
tr = Pj.posted < "2017-01-01"; te = ~tr
print(f"{len(Pj):,} finished projects; funded rate train {Pj.y[tr].mean():.3f}, test {Pj.y[te].mean():.3f}")
F_CAMP = ["log_cost", "log_seq", "title_len", "essay_len", "essay_words", "essay_excl", "month", "dow"]
F_FULL = F_CAMP + ["ptype", "subject", "grade", "resource"]
CAMP_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, verbose=-1)
yt = Pj.y[te].values; preds = {"always 'funded' (baseline)": np.full(te.sum(), Pj.y[tr].mean())}
preds["logistic, goal size only"] = LogisticRegression().fit(Pj.loc[tr, ["log_cost"]], Pj.y[tr]).predict_proba(Pj.loc[te, ["log_cost"]])[:, 1]
camp = lgb.LGBMClassifier(**CAMP_PARAMS).fit(Pj.loc[tr, F_CAMP], Pj.y[tr])
preds["LightGBM, transferable (shipped)"] = camp.predict_proba(Pj.loc[te, F_CAMP])[:, 1]
preds["LightGBM, all features"] = lgb.LGBMClassifier(**CAMP_PARAMS).fit(Pj.loc[tr, F_FULL], Pj.y[tr]).predict_proba(Pj.loc[te, F_FULL])[:, 1]
pd.DataFrame({k: {"AUC": roc_auc_score(yt, v) if v.std() else .5, "Brier": brier_score_loss(yt, v)} for k, v in preds.items()}).T.round(4)

# %%
T = Pj[te].assign(p=preds["LightGBM, transferable (shipped)"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
c = T.groupby(pd.qcut(T.p, 10, labels=False))[["p", "y"]].mean()
ax[0].plot([0.4, 1], [0.4, 1], "--", color="grey"); ax[0].plot(c.p, c.y, "o-")
ax[0].set(xlabel="predicted P(funded)", ylabel="actual funded rate", title="Calibration, 2017-2018 test set")
gb = T.groupby(pd.cut(T.cost, [0, 200, 350, 500, 750, 1000, 1500, 3000, 1e9]), observed=True).agg(funded=("y", "mean"), pred=("p", "mean"))
gb.plot.bar(ax=ax[1], rot=45); ax[1].set(title="Funded rate by goal size (USD)", xlabel="")
plt.tight_layout(); plt.show()
print(gb.round(3))

# %% [markdown]
# **Findings and limits**
# * Goal size is the strongest signal: 97% of goals under \$200 were funded vs 59% over \$1,500. This drives the app's main
#   design choice, **splitting a pet's need into milestones** sized so each has at least an 85% predicted chance.
# * The model under-predicts on 2017-2018 by about 5-10 points because the platform's overall funded rate rose (77% to 83%).
#   The app uses the probabilities to *compare* goal sizes, which is robust to that shift.
# * Transfer from US classrooms to Malaysian pets is an assumption we cannot test without pet campaign outcomes. We transfer
#   goals in units of a typical gift (US median gift \$25 ~ an assumed RM30 typical Malaysian gift), not by exchange rate.

# %% [markdown]
# ## 4. Donation sizes: setting the ask buttons

# %%
if DONATIONS.endswith("Donations.csv"):
    amt = pd.read_csv(DONATIONS, usecols=["Donation Amount"])["Donation Amount"]
else:
    amt = pd.read_csv(DONATIONS).amount
amt = amt[amt > 0]
print("quantiles:", amt.quantile([.25, .5, .75, .9]).round(2).to_dict())
print("most common gift amounts:", amt.round(0).value_counts(normalize=True).head(6).round(3).to_dict())
# %% [markdown]
# Gifts cluster at round anchors (\$25 and \$50 are the two most common). The app shows four buttons tied to concrete care
# units (one week of food, a vet visit, a month of care, a month plus sterilization) and pre-selects the second one.

# %% [markdown]
# ## 5. Bot detector for the voting game
#
# Visitors pick the cuter of two shelter photos; each **verified** vote unlocks RM0.10 from a sponsor. After 8 votes we score
# the session from think-time, timing regularity, pointer path, side bias and agreement with the photo model.
#
# There is no labelled bot traffic for this product, so we simulate humans and four bot families. In-distribution accuracy
# on simulated data is meaningless (it is near-perfect), so the honest test is **leave-one-bot-family-out**: train without
# a family, test on it.

# %%
rng = np.random.default_rng(7); V = 8
def session(kind):
    a, b = rng.choice(yp, (2, V)); d = (a - b) / 20
    if kind == "human":
        rt = rng.lognormal(np.log(rng.uniform(1.0, 3.0)), 0.45, V); moves = rng.poisson(rng.uniform(8, 40), V)
        straight = np.clip(rng.normal(0.75, 0.12, V), 0.3, 0.99); left = rng.random(V) < 1 / (1 + np.exp(-d * rng.uniform(0.6, 1.4)))
        touch = rng.random() < 0.55; wd = 0
    elif kind == "scripted":
        rt = np.full(V, rng.uniform(0.2, 1.5)) + rng.normal(0, 0.01, V); moves = np.zeros(V, int); straight = np.ones(V)
        left = np.full(V, rng.random() < 0.5); touch = False; wd = rng.random() < 0.6
    elif kind == "jitter":
        rt = rng.uniform(0.3, 3.0, V); moves = rng.poisson(1, V); straight = np.clip(rng.normal(0.98, 0.02, V), 0, 1)
        left = rng.random(V) < 0.5; touch = False; wd = rng.random() < 0.3
    elif kind == "mimic":
        rt = rng.lognormal(np.log(1.6), 0.25, V); moves = rng.poisson(15, V); straight = np.clip(rng.normal(0.95, 0.03, V), 0, 1)
        left = rng.random(V) < 0.5; touch = False; wd = rng.random() < 0.1
    else:  # paid click farm
        rt = rng.lognormal(np.log(0.6), 0.3, V); moves = rng.poisson(5, V); straight = np.clip(rng.normal(0.85, 0.08, V), 0.3, 0.99)
        left = rng.random(V) < rng.uniform(0.7, 1.0); touch = rng.random() < 0.8; wd = 0
    return dict(rt_median=np.median(rt), rt_cv=rt.std() / rt.mean(), rt_min=rt.min(), moves_mean=moves.mean(),
                moves_zero=np.mean(moves == 0), straight_mean=straight.mean(), left_ratio=left.mean(),
                agree_model=np.mean(left == (a > b)), touch=int(touch), webdriver=int(wd), kind=kind)
S = pd.DataFrame([session(k) for k, n in {"human": 6000, "scripted": 1000, "jitter": 1000, "mimic": 1000, "farm": 1000}.items() for _ in range(n)])
S["y"] = (S.kind != "human").astype(int); F_BOT = [c for c in S.columns if c not in ("kind", "y")]
hum = S[S.kind == "human"].index.values.copy(); rng.shuffle(hum); h_te, h_tr = hum[:1500], hum[1500:]
rows = []
for fam in ["scripted", "jitter", "mimic", "farm"]:
    trn = np.r_[h_tr, S[(S.kind != "human") & (S.kind != fam)].index]; tst = np.r_[h_te, S[S.kind == fam].index]
    models = {"rule: webdriver or regular timing": None,
              "logistic (shipped)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
              "LightGBM": lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=30, verbose=-1)}
    for name, m in models.items():
        p = ((S.loc[tst, "webdriver"] == 1) | (S.loc[tst, "rt_cv"] < 0.05)).astype(float).values if m is None \
            else m.fit(S.loc[trn, F_BOT], S.y[trn]).predict_proba(S.loc[tst, F_BOT])[:, 1]
        yy = S.y[tst].values
        rows.append(dict(held_out=fam, model=name, bot_recall=recall_score(yy, p >= .5), humans_flagged=(p[yy == 0] >= .5).mean()))
pd.DataFrame(rows).pivot(index="held_out", columns="model", values="bot_recall").round(3)

# %% [markdown]
# LightGBM is perfect on bot families it has seen but collapses on unseen ones (0% on the headless "mimic" bot); the
# logistic model degrades gracefully, so it ships. Humans wrongly flagged stay at or below 0.1%. Because detection will
# never be complete, **economic caps** bound the damage: RM0.10 per vote, RM2 per device per day, RM200 per sponsor pool.
# Limitations: simulated data, and phone taps have no pointer path (we impute typical human values for touch sessions).

# %% [markdown]
# ## 6. Export the exact files the app loads

# %%
def compact(dump):
    trees = []
    for ti in dump["tree_info"]:
        f, t, l, r, v = [], [], [], [], []
        def walk(n):
            if "split_feature" not in n:
                v.append(round(n["leaf_value"], 6)); return ~(len(v) - 1)
            assert n["decision_type"] == "<="
            i = len(f); f.append(n["split_feature"]); t.append(n["threshold"]); l.append(0); r.append(0)
            l[i] = walk(n["left_child"]); r[i] = walk(n["right_child"]); return i
        root = walk(ti["tree_structure"]); trees.append({"f": f, "t": t, "l": l, "r": r, "v": v, "root": root})
    return {"num_class": dump["num_class"], "features": dump["feature_names"], "trees": trees}
adopt_full = lgb.LGBMClassifier(**ADOPT_PARAMS).fit(X, y)
a = compact(adopt_full.booster_.dump_model()); a["days"] = DAYS.tolist()
json.dump(a, open(f"{OUT}/adoption.json", "w"), separators=(",", ":"))
json.dump(compact(camp.booster_.dump_model()), open(f"{OUT}/campaign.json", "w"), separators=(",", ":"))
lr_bot = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(S[F_BOT], S.y)
json.dump({"features": F_BOT, "mean": lr_bot[0].mean_.round(6).tolist(), "scale": lr_bot[0].scale_.round(6).tolist(),
           "coef": lr_bot[1].coef_[0].round(6).tolist(), "intercept": round(float(lr_bot[1].intercept_[0]), 6), "votes_per_session": V},
          open(f"{OUT}/bot_detector.json", "w"), indent=1)
# sanity check: the compact tree format reproduces LightGBM's probabilities
def tree_proba(model, x):
    s = np.zeros(model["num_class"])
    for i, tr_ in enumerate(model["trees"]):
        n = tr_["root"]
        while n >= 0:
            n = tr_["l"][n] if x[tr_["f"][n]] <= tr_["t"][n] else tr_["r"][n]
        s[i % model["num_class"]] += tr_["v"][~n]
    e = np.exp(s - s.max()); return e / e.sum()
diff = max(np.abs(tree_proba(a, X.iloc[i].values.astype(float)) - adopt_full.predict_proba(X.iloc[[i]])[0]).max() for i in range(50))
print(f"max |compact - LightGBM| over 50 pets: {diff:.2e}")
for fn in sorted(os.listdir(OUT)):
    print(f"{fn:28s} {os.path.getsize(f'{OUT}/{fn}') / 1e6:6.2f} MB")

# %% [markdown]
# ## 7. Operating cost per 1,000 active users vs expected funds
#
# Everything is static files on free hosting (GitHub Pages or Cloudflare Pages) and **all inference runs in the browser**,
# so the marginal cost per user is bandwidth only. Payment fees are charged by the rescuer's own payment provider on each
# gift and are not an operating cost of PawFund.

# %%
MB = {"page shell (HTML, JS, CSS, ORT loader)": 0.5, "tree models + game photos": 2.3,
      "photo model + ONNX Runtime wasm (builders only)": 19.7}
users = 1000; builders = 0.10 * users; visitors = users - builders          # assume 1 in 10 active users builds a campaign
gb = (builders * sum(MB.values()) + visitors * (MB["page shell (HTML, JS, CSS, ORT loader)"] + 0.6)) / 1000
cost_free = 0.0; cost_paid = gb * 0.085                                       # USD, if moved to a paid CDN at ~$0.085/GB
inference = 0.0
gift_myr, conv = 30, np.array([0.02, 0.05, 0.08])                             # M+R 2025: mobile donation-page conversion 8%
donations = visitors * conv * gift_myr
game = visitors * 0.30 * 8 * 0.10                                             # 30% play one verified 8-vote round, sponsor-paid
print(f"bandwidth per 1,000 users: {gb:.1f} GB -> hosting ${cost_free:.2f} (free tier) or ${cost_paid:.2f} on a paid CDN; inference ${inference:.2f}")
print("expected donations per 1,000 users (2% / 5% / 8% of visitors give RM30):", [f"RM{d:,.0f}" for d in donations])
print(f"sponsor money unlocked by verified game votes: ~RM{game:,.0f}")
print(f"funds raised per $1 of operating cost on a paid CDN: about RM{donations[0] / max(cost_paid, 1e-9):,.0f} even at 2% conversion")
