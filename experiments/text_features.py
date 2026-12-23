# %% [markdown]
# # PawPledge Lite: a near-zero-cost fundraising spotlight for animal rescuers
# Kaggle hackathon: PetFinder.my - AI Fur Good.
#
# **Idea.** A rescuer has only a few "spotlight" slots on a fundraising page. Which animals should get them?
# We predict from cheap profile fields which animals will wait longest for adoption (AdoptionSpeed >= 3, i.e. not adopted
# within 30 days) and spotlight those with a "sponsor their care" pledge. The model is a logistic regression,
# so it exports to a few KB of JSON and runs **in the browser**: no server, no inference bill.
#
# **What is measured and what is simulated.**
# * Measured on the real data: how well the model finds slow-to-adopt animals (group-CV by rescuer, vs baselines).
# * Simulated (clearly labelled): donation amounts, conversion rates, bot traffic. PetFinder data has no donation data,
#   so any dollar figure here is a scenario, not a result.
#
# Cell 1 locates the data. If the competition data is missing it falls back to a synthetic stand-in so the notebook
# still runs; in that case every number is flagged `SYNTHETIC` and must not be quoted.

# %%
import glob, json, math, os, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, r2_score, mean_squared_error

warnings.filterwarnings("ignore")
SEED = 7
rng = np.random.default_rng(SEED)
DATA_ROOT = os.environ.get("PAWPLEDGE_DATA_DIR", "/kaggle/input")
OUT_DIR = os.environ.get("PAWPLEDGE_OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "out")
os.makedirs(OUT_DIR, exist_ok=True)


def find_csv(required_cols):
    for p in sorted(glob.glob(os.path.join(DATA_ROOT, "**", "*.csv"), recursive=True)):
        try:
            cols = set(pd.read_csv(p, nrows=1).columns)
        except Exception:
            continue
        if set(required_cols) <= cols:
            return p
    return None


ADOPT_COLS = ["Type", "Age", "Breed1", "Breed2", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
              "Sterilized", "Health", "Quantity", "Fee", "VideoAmt", "PhotoAmt", "Description", "AdoptionSpeed"]
PAW_COLS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion",
            "Info", "Blur", "Pawpularity"]

adopt_path = find_csv(ADOPT_COLS)
paw_path = find_csv(PAW_COLS)
SYNTHETIC = adopt_path is None
print("adoption csv:", adopt_path, "| pawpularity csv:", paw_path, "| SYNTHETIC:", SYNTHETIC)

# %% [markdown]
# ## 1. Data
# Target `needs_help = AdoptionSpeed >= 3` (0 = same day ... 4 = no adoption after 100 days).
# Rescuers are not independent (one rescuer posts many animals), so we split by `RescuerID` (GroupKFold) to avoid
# leakage between folds.

# %%
def synthetic_adoption(n=6000):
    """TEST STAND-IN ONLY. Not PetFinder data. Used when the competition data is absent."""
    r = np.random.default_rng(1)
    df = pd.DataFrame({
        "Type": r.integers(1, 3, n), "Age": np.minimum(r.gamma(1.2, 10, n).astype(int), 200),
        "Breed1": r.choice([307, 266, 265, 285, 264, 292, 299, 141, 243, 252], n),
        "Breed2": r.choice([0, 0, 0, 307, 266], n), "Gender": r.integers(1, 4, n),
        "MaturitySize": r.integers(1, 5, n), "FurLength": r.integers(1, 4, n),
        "Vaccinated": r.integers(1, 4, n), "Dewormed": r.integers(1, 4, n), "Sterilized": r.integers(1, 4, n),
        "Health": r.choice([1, 1, 1, 2, 3], n), "Quantity": r.choice([1, 1, 1, 2, 3, 5], n),
        "Fee": r.choice([0, 0, 0, 50, 100], n), "VideoAmt": r.choice([0, 0, 0, 1], n),
        "PhotoAmt": np.minimum(r.poisson(3, n), 30),
        "Description": ["word " * int(x) for x in r.integers(0, 120, n)],
        "RescuerID": r.integers(0, 900, n),
    })
    z = 0.025 * df.Age + 0.25 * (df.Type == 1) - 0.12 * df.PhotoAmt - 0.4 * (df.VideoAmt > 0) + 0.3 * (df.Health > 1)
    z += 0.004 * df.Description.str.split().str.len() * -1 + r.normal(0, 1.1, n)
    df["AdoptionSpeed"] = np.clip(np.round(2 + z), 0, 4).astype(int)
    return df


def synthetic_paw(n=4000):
    r = np.random.default_rng(2)
    df = pd.DataFrame({c: r.integers(0, 2, n) for c in PAW_COLS[:-1]})
    df["Pawpularity"] = np.clip(38 + 4 * df["Face"] + 3 * df["Eyes"] - 5 * df["Blur"] - 3 * df["Collage"] + r.normal(0, 20, n), 1, 100)
    return df


df = synthetic_adoption() if SYNTHETIC else pd.read_csv(adopt_path)
if "RescuerID" not in df.columns:
    df["RescuerID"] = np.arange(len(df))
df["needs_help"] = (df["AdoptionSpeed"] >= 3).astype(int)
print(df.shape, "needs_help rate: %.3f" % df.needs_help.mean())
df.head(3)

# %% [markdown]
# ## 2. Features (cheap on purpose)
# Only profile fields a rescuer already fills in. No images, no text embeddings, no paid API: that is what keeps
# the running cost near zero. The same feature code is mirrored in JavaScript in the web app; a parity test
# in Python (`score_row`) checks the exported JSON reproduces sklearn exactly.

# %%
TOP_BREEDS = 20
CAT_FIELDS = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Breed1"]


def raw_numeric(row):
    """Raw (unscaled) numeric features from one profile dict. Mirrored 1:1 in webapp/index.html."""
    desc = str(row.get("Description") or "")
    words = len(desc.split())
    breed2 = int(row.get("Breed2") or 0)
    breed1 = int(row.get("Breed1") or 0)
    fee = float(row.get("Fee") or 0)
    return {
        "age_log": math.log1p(min(float(row.get("Age") or 0), 120)),
        "qty_log": math.log1p(min(float(row.get("Quantity") or 1), 10)),
        "fee_pos": 1.0 if fee > 0 else 0.0,
        "fee_log": math.log1p(min(fee, 1000)),
        "video": float(min(float(row.get("VideoAmt") or 0), 3)),
        "photo": float(min(float(row.get("PhotoAmt") or 0), 10)),
        "words_log": math.log1p(min(words, 300)),
        "mixed": 1.0 if (breed2 > 0 or breed1 == 307) else 0.0,
    }


NUM_NAMES = list(raw_numeric({}).keys())


class Featurizer:
    def fit(self, d):
        nums = pd.DataFrame([raw_numeric(r) for r in d.to_dict("records")])
        self.mean = nums.mean().to_dict()
        self.std = {k: (v if v > 1e-9 else 1.0) for k, v in nums.std(ddof=0).to_dict().items()}
        self.levels = {}
        for f in CAT_FIELDS:
            vc = d[f].value_counts()
            if f == "Breed1":
                self.levels[f] = [int(x) for x in vc.index[:TOP_BREEDS]]
            else:
                self.levels[f] = [int(x) for x in vc.index if vc[x] >= 30]
        self.names = list(NUM_NAMES) + [f"{f}={l}" for f in CAT_FIELDS for l in self.levels[f]] + ["Breed1=other"]
        return self

    def transform(self, d):
        recs = d.to_dict("records")
        nums = pd.DataFrame([raw_numeric(r) for r in recs])
        X = [((nums[k] - self.mean[k]) / self.std[k]).to_numpy() for k in NUM_NAMES]
        for f in CAT_FIELDS:
            col = d[f].astype(int).to_numpy()
            for l in self.levels[f]:
                X.append((col == l).astype(float))
        known = np.zeros(len(d))
        col = d["Breed1"].astype(int).to_numpy()
        for l in self.levels["Breed1"]:
            known += (col == l)
        X.append((known == 0).astype(float))
        return np.vstack(X).T


def export_spec(feat, lr):
    return {
        "version": 1, "target": "AdoptionSpeed>=3", "numeric": NUM_NAMES,
        "mean": feat.mean, "std": feat.std, "levels": feat.levels,
        "coef": [round(float(c), 5) for c in lr.coef_[0]], "intercept": round(float(lr.intercept_[0]), 5),
        "names": feat.names, "top_breeds": TOP_BREEDS,
    }


def score_row(spec, row):
    """Pure-python scorer over the exported JSON (the reference for the JavaScript port)."""
    raw = raw_numeric(row)
    z = spec["intercept"]
    i = 0
    for k in spec["numeric"]:
        z += spec["coef"][i] * (raw[k] - spec["mean"][k]) / spec["std"][k]
        i += 1
    for f in CAT_FIELDS:
        v = int(row.get(f) or 0)
        for l in spec["levels"][f]:
            z += spec["coef"][i] * (1.0 if v == l else 0.0)
            i += 1
    if int(row.get("Breed1") or 0) not in spec["levels"]["Breed1"]:
        z += spec["coef"][i]
    return 1.0 / (1.0 + math.exp(-z))


# %% [markdown]
# # Experiment: do description-text features help? (pre-registered, see docs/EXPERIMENT_PLAN.md)
# Protocol fixed before running: 20% of rescuers are held out once and used only for the final comparison.
# Features and C are chosen by 5-fold GroupKFold on the other 80%. The held-out AUC is printed once.

# %%
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import sparse
from sklearn.metrics import roc_auc_score

y = df["needs_help"].to_numpy()
groups = df["RescuerID"].astype(str).to_numpy()
dev_i, hold_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(df, y, groups))
dev, hold = df.iloc[dev_i].reset_index(drop=True), df.iloc[hold_i].reset_index(drop=True)
ydev, yhold, gdev = y[dev_i], y[hold_i], groups[dev_i]
print(len(dev), len(hold), "rescuers in holdout:", len(set(groups[hold_i])))


def build(dtr, dte, n_words):
    f = Featurizer().fit(dtr)
    Xtr, Xte = f.transform(dtr), f.transform(dte)
    if n_words:
        tv = TfidfVectorizer(max_features=n_words, stop_words="english", min_df=20, sublinear_tf=True)
        Ttr = tv.fit_transform(dtr["Description"].fillna("").astype(str)).toarray()
        Tte = tv.transform(dte["Description"].fillna("").astype(str)).toarray()
        Xtr, Xte = np.hstack([Xtr, Ttr]), np.hstack([Xte, Tte])
    return Xtr, Xte


def cv_auc(n_words, C):
    p = np.zeros(len(dev))
    for tr, te in GroupKFold(n_splits=5).split(dev, ydev, gdev):
        Xtr, Xte = build(dev.iloc[tr], dev.iloc[te], n_words)
        p[te] = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ydev[tr]).predict_proba(Xte)[:, 1]
    return roc_auc_score(ydev, p)


grid = {(n, C): cv_auc(n, C) for n in (0, 50, 100, 200) for C in (0.1, 0.3, 1.0)}
for k, v in grid.items():
    print(k, round(v, 4))
best_text = max((k for k in grid if k[0] > 0), key=grid.get)
print("best text config on dev:", best_text, "baseline dev AUC:", round(grid[(0, 0.3)], 4))

# %%
# One look at the held-out rescuers.
Xb, Hb = build(dev, hold, 0)
pb = LogisticRegression(C=0.3, max_iter=3000).fit(Xb, ydev).predict_proba(Hb)[:, 1]
Xt, Ht = build(dev, hold, best_text[0])
pt = LogisticRegression(C=best_text[1], max_iter=3000).fit(Xt, ydev).predict_proba(Ht)[:, 1]
ghold = groups[hold_i]
diff_ci = cluster_bootstrap = None
ug = np.unique(ghold)
idx = {g: np.where(ghold == g)[0] for g in ug}
r = np.random.default_rng(SEED)
ds = []
for _ in range(300):
    pick = np.concatenate([idx[g] for g in r.choice(ug, len(ug))])
    ds.append(roc_auc_score(yhold[pick], pt[pick]) - roc_auc_score(yhold[pick], pb[pick]))
lo, hi = np.percentile(ds, [2.5, 97.5])
print(("SYNTHETIC DATA: do not quote\n" if SYNTHETIC else "") +
      f"holdout AUC baseline {roc_auc_score(yhold, pb):.4f}  with text {roc_auc_score(yhold, pt):.4f}  diff CI95 [{lo:.4f}, {hi:.4f}]")
print("DECISION:", "adopt text features" if (lo > 0 and np.median(ds) >= 0.01) else "keep the shipped model, change nothing")
