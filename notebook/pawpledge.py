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
# ## 3. Models and baselines (group CV by rescuer)
# * `prior`: always predicts the base rate (AUC 0.5 by construction).
# * `age_only`: logistic regression on age alone: the "obvious" one-line rule.
# * `logreg` (ours): all cheap profile features. Exportable to JSON, runs in the browser.
# * `hgb`: gradient boosting on the same features: a more expensive reference to show what we give up.

# %%
def p_at_k(y, p, frac=0.2):
    k = max(1, int(len(y) * frac))
    idx = np.argsort(-p)[:k]
    return float(np.mean(y[idx]))


def metrics(y, p):
    base = float(np.mean(y))
    pk = p_at_k(y, p)
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "precision@20%": pk, "lift@20%": pk / base}


y = df["needs_help"].to_numpy()
groups = df["RescuerID"].astype(str).to_numpy()
oof = {k: np.zeros(len(df)) for k in ["prior", "age_only", "logreg", "hgb"]}
t_fit = {}
for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(df, y, groups)):
    dtr, dte = df.iloc[tr], df.iloc[te]
    oof["prior"][te] = y[tr].mean()
    fa = Featurizer().fit(dtr)
    Xtr, Xte = fa.transform(dtr), fa.transform(dte)
    age_i = fa.names.index("age_log")
    m = LogisticRegression(max_iter=500).fit(Xtr[:, [age_i]], y[tr])
    oof["age_only"][te] = m.predict_proba(Xte[:, [age_i]])[:, 1]
    t0 = time.time()
    m = LogisticRegression(C=0.3, max_iter=2000).fit(Xtr, y[tr])
    t_fit["logreg"] = time.time() - t0
    oof["logreg"][te] = m.predict_proba(Xte)[:, 1]
    t0 = time.time()
    m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, random_state=SEED).fit(Xtr, y[tr])
    t_fit["hgb"] = time.time() - t0
    oof["hgb"][te] = m.predict_proba(Xte)[:, 1]

res = pd.DataFrame({k: metrics(y, v) for k, v in oof.items()}).T.round(4)
print(("SYNTHETIC DATA: do not quote\n" if SYNTHETIC else "") + res.to_string())
res

# %% [markdown]
# ### Is the gain over the age-only baseline real?
# Bootstrap over rescuers (cluster bootstrap) so the interval respects that animals of one rescuer are correlated.

# %%
def cluster_bootstrap_auc_diff(y, pa, pb, groups, n=300):
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    diffs = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug))
        ii = np.concatenate([idx_by_g[g] for g in pick])
        if len(np.unique(y[ii])) < 2:
            continue
        diffs.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    return np.percentile(diffs, [2.5, 50, 97.5])


ci_lr = cluster_bootstrap_auc_diff(y, oof["logreg"], oof["age_only"], groups)
ci_hgb = cluster_bootstrap_auc_diff(y, oof["hgb"], oof["logreg"], groups)
print("AUC(logreg) - AUC(age_only) 95%% CI: [%.4f, %.4f], median %.4f" % (ci_lr[0], ci_lr[2], ci_lr[1]))
print("AUC(hgb) - AUC(logreg)      95%% CI: [%.4f, %.4f], median %.4f" % (ci_hgb[0], ci_hgb[2], ci_hgb[1]))

# %% [markdown]
# ### Calibration and error analysis
# The web app shows the probability to a human, so it must be calibrated. We also look at where the model is wrong.

# %%
bins = pd.qcut(oof["logreg"], 10, duplicates="drop")
cal = pd.DataFrame({"pred": oof["logreg"], "y": y, "bin": bins}).groupby("bin", observed=True).agg(pred=("pred", "mean"), actual=("y", "mean"), n=("y", "size"))
print(cal.round(3).to_string())
df["_p"] = oof["logreg"]
seg = []
for f in ["Type", "Health", "Sterilized"]:
    for v, g in df.groupby(f):
        if len(g) >= 100 and g.needs_help.nunique() == 2:
            seg.append({"field": f, "value": int(v), "n": len(g), "auc": round(roc_auc_score(g.needs_help, g._p), 3), "base_rate": round(g.needs_help.mean(), 3)})
seg = pd.DataFrame(seg)
print("Segment AUCs (weak segments are where the spotlight should be trusted less):")
print(seg.to_string(index=False))

# %% [markdown]
# ## 4. Spotlight value (measured, held-out predictions)
# A rescuer's page has a pool of animals and only `k` spotlight slots. How many spotlight slots go to animals that really
# waited long? Baselines: random choice and the age-only model.

# %%
def spotlight_precision(p, y, pool=40, k=5, trials=4000, seed=1):
    r = np.random.default_rng(seed)
    out = []
    for _ in range(trials):
        ii = r.choice(len(y), pool, replace=False)
        top = ii[np.argsort(-p[ii])[:k]]
        out.append(y[top].mean())
    return float(np.mean(out))


spot = {"random": spotlight_precision(rng.random(len(y)), y),
        "age_only": spotlight_precision(oof["age_only"], y),
        "logreg": spotlight_precision(oof["logreg"], y),
        "hgb": spotlight_precision(oof["hgb"], y)}
print("share of spotlight slots that go to animals that really waited >= 31 days (pool 40, 5 slots):")
print(json.dumps({k: round(v, 3) for k, v in spot.items()}, indent=1), "| base rate %.3f" % y.mean())

# %% [markdown]
# ## 5. Photo tips from the Pawpularity data (optional, honest about weak signal)
# Pawpularity is a page-view score. The 12 photo flags explain little of it (this is known from that competition),
# so we only show them as **associations**, never as promises.

# %%
photo_tips = []
paw_r2 = None
if paw_path or SYNTHETIC:
    pdf = pd.read_csv(paw_path) if paw_path else synthetic_paw()
    flags = PAW_COLS[:-1]
    Xp, yp = pdf[flags].to_numpy(float), pdf["Pawpularity"].to_numpy(float)
    pr = np.zeros(len(yp))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(Xp):
        pr[te] = Ridge(alpha=10).fit(Xp[tr], yp[tr]).predict(Xp[te])
    paw_r2 = float(r2_score(yp, pr))
    base_rmse = float(np.std(yp))
    print("Pawpularity ridge CV: R2=%.4f RMSE=%.3f vs mean-baseline RMSE=%.3f%s" % (paw_r2, math.sqrt(mean_squared_error(yp, pr)), base_rmse, " (SYNTHETIC)" if not paw_path else ""))
    rr = Ridge(alpha=10).fit(Xp, yp)
    photo_tips = sorted([{"flag": f, "effect": round(float(c), 2)} for f, c in zip(flags, rr.coef_)], key=lambda d: -abs(d["effect"]))

# %% [markdown]
# ## 6. Fit final model, export JSON, parity-check the exported scorer

# %%
feat = Featurizer().fit(df)
Xall = feat.transform(df)
final = LogisticRegression(C=0.3, max_iter=2000).fit(Xall, y)
spec = export_spec(feat, final)
spec["photo_tips"] = photo_tips
spec["synthetic"] = bool(SYNTHETIC)
chk = df.sample(500, random_state=SEED)
sk = final.predict_proba(feat.transform(chk))[:, 1]
py = np.array([score_row(spec, r) for r in chk.to_dict("records")])
max_err = float(np.max(np.abs(sk - py)))
print("parity max abs error (sklearn vs exported JSON scorer): %.2e" % max_err)
assert max_err < 1e-3, "exported scorer does not match sklearn"
blob = json.dumps(spec, separators=(",", ":"))
open(os.path.join(OUT_DIR, "model.json"), "w").write(blob)
print("model.json bytes:", len(blob))
top = sorted(zip(feat.names, final.coef_[0]), key=lambda t: -abs(t[1]))[:12]
print("strongest standardised coefficients:", [(n, round(float(c), 3)) for n, c in top])

# parity cases for the JavaScript port (webapp/test_parity.js reads this file)
cases = [{"row": {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item()) for k, v in r.items() if k in ADOPT_COLS or k == "Name"}, "p": float(score_row(spec, r))} for r in chk.head(40).to_dict("records")]
json.dump(cases, open(os.path.join(OUT_DIR, "parity_cases.json"), "w"))

# %% [markdown]
# ## 7. Bot / abuse guard (SIMULATED traffic)
# No real traffic exists, so we simulate sessions to test a cheap client-side + edge guard:
# honeypot field, minimum dwell time on the pledge form, per-session rate limit. This shows the **rules behave sensibly**;
# it does not prove they stop real attackers (a determined bot can fill the honeypot correctly). A real deployment would add
# a CAPTCHA at the payment provider.

# %%
def simulate_sessions(n_h=4000, n_b=1000, seed=3):
    r = np.random.default_rng(seed)
    human = pd.DataFrame({"dwell_s": r.lognormal(np.log(22), 0.7, n_h), "honeypot": 0, "pledges_per_min": r.choice([0, 1], n_h, p=[0.9, 0.1]) + 0, "is_bot": 0})
    kind = r.random(n_b)
    bot = pd.DataFrame({"dwell_s": np.where(kind < 0.7, r.uniform(0.1, 2.5, n_b), r.lognormal(np.log(9), 0.5, n_b)),
                        "honeypot": (r.random(n_b) < 0.55).astype(int), "pledges_per_min": r.integers(1, 12, n_b), "is_bot": 1})
    return pd.concat([human, bot], ignore_index=True)


def guard(s, min_dwell=3.0, max_rate=2):
    return (s.honeypot > 0) | (s.dwell_s < min_dwell) | (s.pledges_per_min > max_rate)


sess = simulate_sessions()
blocked = guard(sess)
tp = int(((blocked) & (sess.is_bot == 1)).sum()); fp = int(((blocked) & (sess.is_bot == 0)).sum())
bot_block = tp / max(1, int((sess.is_bot == 1).sum())); human_block = fp / max(1, int((sess.is_bot == 0).sum()))
print("SIMULATED: bots blocked %.1f%%, humans wrongly blocked %.1f%%" % (100 * bot_block, 100 * human_block))

# %% [markdown]
# ## 8. Money: scenarios, not results
# Inputs below are **assumptions** (stated, not measured). The only measured quantity feeding in is spotlight precision
# from section 4. Output answers: "of the money raised, how much is directed at animals that will really wait, and how does
# hosting cost compare with it per 1,000 active users?"

# %%
def scenario(n=20000, seed=5):
    r = np.random.default_rng(seed)
    conv = r.triangular(0.004, 0.012, 0.03, n)       # ASSUMPTION: share of active users who give in a month
    gift = r.triangular(4, 9, 22, n)                 # ASSUMPTION: average gift, EUR
    funds_1000 = 1000 * conv * gift                  # EUR raised per 1,000 active users per month
    to_need_random = funds_1000 * y.mean()
    to_need_model = funds_1000 * spot["logreg"]
    return funds_1000, to_need_random, to_need_model


f1000, need_rand, need_model = scenario()
q = lambda a: [round(float(np.percentile(a, p)), 1) for p in (10, 50, 90)]
summary = {"funds_per_1000_users_eur_p10_p50_p90": q(f1000),
           "of_which_directed_to_long_waiting_animals_random_spotlight": q(need_rand),
           "of_which_directed_to_long_waiting_animals_model_spotlight": q(need_model),
           "assumptions": {"monthly_conversion": "triangular(0.4%, 1.2%, 3.0%)", "avg_gift_eur": "triangular(4, 9, 22)"},
           "label": "SIMULATION, not measured donations"}
print(json.dumps(summary, indent=1))

# %% [markdown]
# ## 9. Operating cost per 1,000 active users per month
# Inference is a dot product in the visitor's browser. Hosting is static files.

# %%
model_kb = len(blob) / 1024
html_kb = 40  # approximate size of the single-file web app; updated by tools/measure.py
infer_us = 0
t0 = time.time()
for r_ in df.head(2000).to_dict("records"):
    score_row(spec, r_)
infer_us = (time.time() - t0) / 2000 * 1e6
page_views_per_user = 6
egress_gb = 1000 * page_views_per_user * (model_kb + html_kb) / 1024 / 1024
cost = {
    "model_json_kb": round(model_kb, 1), "python_score_microseconds_per_profile": round(infer_us, 1),
    "server_cpu_cost_eur": 0.0,
    "static_hosting_eur": 0.0,
    "egress_gb_per_1000_users_month": round(egress_gb, 4),
    "egress_cost_eur_at_0_08_per_gb_if_not_free": round(egress_gb * 0.08, 4),
    "note": "Static hosting free tiers (e.g. GitHub Pages, Cloudflare Pages) cover this traffic; the egress line shows the cost even without a free tier.",
}
print(json.dumps(cost, indent=1))
json.dump({"results": res.to_dict(), "ci_logreg_vs_age": ci_lr.tolist(), "ci_hgb_vs_logreg": ci_hgb.tolist(), "spotlight": spot,
           "paw_r2": paw_r2, "bot_block": bot_block, "human_block": human_block, "scenario": summary, "cost": cost,
           "synthetic": bool(SYNTHETIC), "base_rate": float(y.mean()), "n": int(len(y))}, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=1, default=float)
print("done; files in", OUT_DIR)
