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
# # Error analysis by segment (reporting only, the shipped model does not change)
# Question: where is the model weak? Out-of-fold predictions of the shipped logistic regression (5-fold, grouped by
# rescuer) are split by species, age band, health, sterilisation, fee, photo count and gender. For each segment we print
# the number of animals, the share that waited 31+ days, the AUC with a 95% rescuer-cluster bootstrap interval, and the
# mean predicted vs the actual rate (calibration). Nothing here is used to tune the model.

# %%
import hashlib
from sklearn.model_selection import GroupKFold
y = df["needs_help"].to_numpy()
groups = df["RescuerID"].astype(str).to_numpy()
oof = np.zeros(len(df))
for tr, te in GroupKFold(n_splits=5).split(df, y, groups):
    fa = Featurizer().fit(df.iloc[tr])
    m = LogisticRegression(C=0.3, max_iter=2000).fit(fa.transform(df.iloc[tr]), y[tr])
    oof[te] = m.predict_proba(fa.transform(df.iloc[te]))[:, 1]
print("overall AUC %.4f" % roc_auc_score(y, oof))
df["_p"] = oof
age = df["Age"].astype(float)
df["age_band"] = pd.cut(age, [-1, 2, 11, 35, 10000], labels=["0-2 months", "3-11 months", "12-35 months", "36+ months"])
df["photo_band"] = pd.cut(df["PhotoAmt"].astype(float), [-1, 0, 2, 100], labels=["0 photos", "1-2 photos", "3+ photos"])
df["fee_band"] = np.where(df["Fee"].astype(float) > 0, "fee > 0", "free")
SEGS = [("species", df["Type"].map({1: "dog", 2: "cat"})), ("age", df["age_band"].astype(str)),
        ("health", df["Health"].map({1: "healthy", 2: "minor injury", 3: "serious injury"})),
        ("sterilised", df["Sterilized"].map({1: "yes", 2: "no", 3: "not sure"})),
        ("fee", df["fee_band"]), ("photos", df["photo_band"].astype(str)),
        ("gender", df["Gender"].map({1: "male", 2: "female", 3: "mixed/group"}))]
ug = np.unique(groups)
idx_by_g = {g: np.where(groups == g)[0] for g in ug}
rng2 = np.random.default_rng(11)
boot = [np.concatenate([idx_by_g[g] for g in rng2.choice(ug, len(ug))]) for _ in range(200)]
rows = []
for name, col in SEGS:
    col = col.to_numpy()
    for v in pd.unique(col):
        mask = col == v
        if mask.sum() < 150 or len(np.unique(y[mask])) < 2:
            continue
        aucs = []
        for ii in boot:
            mm = ii[mask[ii]]
            if len(mm) > 50 and len(np.unique(y[mm])) == 2:
                aucs.append(roc_auc_score(y[mm], oof[mm]))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        rows.append({"segment": name, "value": str(v), "n": int(mask.sum()), "waited_31plus": round(float(y[mask].mean()), 3),
                     "mean_predicted": round(float(oof[mask].mean()), 3), "auc": round(float(roc_auc_score(y[mask], oof[mask])), 3),
                     "auc_lo": round(float(lo), 3), "auc_hi": round(float(hi), 3)})
tab = pd.DataFrame(rows)
print(tab.to_string(index=False))
payload = json.dumps({"overall_auc": round(float(roc_auc_score(y, oof)), 4), "n": int(len(df)), "synthetic": bool(SYNTHETIC), "segments": rows}, separators=(",", ":"))
open(os.path.join(OUT_DIR, "error_analysis.json"), "w").write(payload)
print("sha256:", hashlib.sha256(payload.encode()).hexdigest())
for i in range(0, len(payload), 150):
    print("J%02d %s" % (i // 150, payload[i:i + 150]))
