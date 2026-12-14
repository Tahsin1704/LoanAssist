"""
Builds a DEMO bundle from SYNTHETIC applications (no bank data), so the product can be run
and shown before the real bundle is exported from Colab.

The steps follow Thesis_version_4.ipynb in a shortened form (fixed Random Forest settings
instead of Optuna, one seed). The numbers it produces mean nothing about the real bank.

    python tools/make_demo_bundle.py            -> models/demo_bundle.joblib
"""
import os, sys, datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loanapp import pipeline_core as pc  # noqa: E402

SEED, M, K = 42, 5, 5
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ synthetic applications
N = 9000
inc = np.round(np.exp(rng.normal(11.0, 0.55, N)), -2)                 # monthly income (BDT)
cost = np.round(inc * 12 * np.exp(rng.normal(1.6, 0.45, N)), -3)       # property value
ltv = np.clip(rng.beta(4, 4, N) * 1.05, 0.15, 0.95)
loan = np.round(cost * ltv, -3)
term = rng.choice([60, 84, 120, 180, 240, 300], N, p=[.08, .1, .25, .27, .2, .1]).astype(float)
age = np.clip(rng.normal(39, 8, N), 21, 64).round()
outst = np.where(rng.random(N) < 0.55, np.nan, np.round(inc * np.exp(rng.normal(1.5, 1.0, N)), -3))
mart = rng.choice(["MARRIED", "SINGLE", "DIVORCED"], N, p=[.72, .25, .03])
emp = rng.choice(["SALARIED", "BUSINESS", "SELF EMPLOYED", "PROFESSIONAL"], N, p=[.55, .25, .12, .08])
pti = (loan / term) / inc
z = (2.2 - 3.2 * (ltv - 0.55) - 5.0 * (pti - 0.35) - 0.04 * (age + term / 12 - 60).clip(0)
     - 1.2 * np.nan_to_num(outst / (inc * 12), nan=0.3) + 0.3 * (emp == "SALARIED") + rng.normal(0, 1.1, N))
y = (rng.random(N) < 1 / (1 + np.exp(-z))).astype(int)
loan_missing = rng.random(N) < 0.08                                    # missing loan amount -> almost always rejected
loan[loan_missing] = np.nan
y[loan_missing & (rng.random(N) < 0.95)] = 0
cost[rng.random(N) < 0.02] = np.nan
raw = pd.DataFrame(dict(APPLICANT_INCOME=inc, LOAN_AMOUNT=loan, TERM=term, AGE=age, OUTST_LOAN=outst,
                        SUM_OF_COST=cost, MARTIAL_STATUS=mart, EMP_TYPE=emp))

C = dict(INCOME="APPLICANT_INCOME", LOAN="LOAN_AMOUNT", TERM="TERM", AGE="AGE", OUTST="OUTST_LOAN", COST="SUM_OF_COST",
         num_cols=["APPLICANT_INCOME", "LOAN_AMOUNT", "TERM", "AGE", "OUTST_LOAN", "SUM_OF_COST"],
         cat_cols=["MARTIAL_STATUS", "EMP_TYPE"], FLAG_SRC=["OUTST_LOAN", "LOAN_AMOUNT", "SUM_OF_COST"], MIN_LEGAL_AGE=18)
C["FEATURES"] = C["num_cols"] + C["cat_cols"]
C["XF"] = C["num_cols"] + ["LTV", "PAYMENT_TO_INCOME", "EXISTING_DEBT_RATIO", "LOAN_TO_ANNUAL_INCOME",
                           "OUTST_LOAN_missing", "LOAN_AMOUNT_missing", "SUM_OF_COST_missing", "MISSING_COUNT"] + C["cat_cols"]
NUMERIC = [f for f in C["XF"] if f not in C["cat_cols"]]
C["nf"] = NUMERIC

X_all, _, _ = pc.clean_input(raw, C)
part = rng.choice(["train", "valA", "valB"], N, p=[.8, .1, .1])
X = {p: X_all[part == p].reset_index(drop=True) for p in ["train", "valA", "valB"]}
Y = {p: y[part == p] for p in X}
y_tr = Y["train"]


def fit_imputers(Xr, seeds):
    lo, hi = Xr[C["num_cols"]].min().values, Xr[C["num_cols"]].max().values
    return [IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=10, skip_complete=True,
                             min_value=lo, max_value=hi, random_state=int(s)).fit(Xr[C["num_cols"]]) for s in seeds]


def make_model():
    pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C["cat_cols"])],
                            verbose_feature_names_out=False)
    return Pipeline([("pre", pre), ("model", RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5,
                                                                    max_features="sqrt", class_weight="balanced_subsample",
                                                                    n_jobs=-1, random_state=SEED))])


def make_det_pre():
    return ColumnTransformer([("num", make_pipeline(FunctionTransformer(pc.log1p_clip, feature_names_out="one-to-one"),
                                                    StandardScaler()), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), C["cat_cols"])],
                             verbose_feature_names_out=False)


def miss_of(Xr):
    return Xr.isna().any(axis=1).values.astype(int), Xr[C["num_cols"]].isna().sum(axis=1).values.astype(float)


print("imputers + preparation ...")
IMPS = fit_imputers(X["train"], [SEED + m for m in range(M)])
PREP = {p: [pc.prepare(X[p], IMPS[m], C) for m in (range(M) if p != "train" else [0])] for p in X}

print("out-of-fold predictions (fold-wise imputation) ...")
folds = list(StratifiedKFold(K, shuffle=True, random_state=SEED).split(X["train"], y_tr))
FOLD_OF = np.empty(len(y_tr), int)
oof_raw = np.zeros((M, len(y_tr)))
ood_score_tr = np.zeros(len(y_tr)); ood_hard_tr = np.zeros(len(y_tr), bool)
Xd_tr = np.zeros((len(y_tr), len(NUMERIC)))
for k, (a, b) in enumerate(folds):
    FOLD_OF[b] = k
    imps = fit_imputers(X["train"].iloc[a], [1000 + k * 10 + m for m in range(M)])
    Xa = pc.prepare(X["train"].iloc[a], imps[0], C)
    Xb = [pc.prepare(X["train"].iloc[b], imp, C) for imp in imps]
    mdl = make_model().fit(Xa[C["XF"]], y_tr[a])
    for m in range(M):
        oof_raw[m, b] = mdl.predict_proba(Xb[m][C["XF"]])[:, 1]
    Xd_tr[b] = Xb[0][NUMERIC].values
    kn = {c: set(X["train"].iloc[a][c].dropna().astype(str)) for c in C["cat_cols"]}
    ood_hard_tr[b] = pc.hard_ood(X["train"].iloc[b], kn, X["train"].iloc[a][C["num_cols"]].min(),
                                 X["train"].iloc[a][C["num_cols"]].max(), C)[0]
    dp = make_det_pre().fit(Xa[C["XF"]])
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(dp.transform(Xa[C["XF"]]))
    ood_score_tr[b] = -iso.score_samples(dp.transform(Xb[0][C["XF"]]))

print("final model, calibration, OOD, conformal ...")
cal = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof_raw[0], y_tr)
oof = np.zeros_like(oof_raw)
for k in range(K):
    te = FOLD_OF == k
    oof[:, te] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof_raw[0][~te], y_tr[~te]).predict(
        oof_raw[:, te].ravel()).reshape(M, -1)
MODEL = make_model().fit(PREP["train"][0][C["XF"]], y_tr)
P = {p: np.vstack([cal.predict(MODEL.predict_proba(x[C["XF"]])[:, 1]) for x in PREP[p]]) for p in ["valA", "valB"]}

known = {c: sorted(set(X["train"][c].dropna().astype(str))) for c in C["cat_cols"]}
nmin, nmax = X["train"][C["num_cols"]].min(), X["train"][C["num_cols"]].max()
det_pre = make_det_pre().fit(PREP["train"][0][C["XF"]])
det_iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(det_pre.transform(PREP["train"][0][C["XF"]]))
anom = lambda Xp: -det_iso.score_samples(det_pre.transform(Xp[C["XF"]]))  # noqa: E731
REF_B = anom(PREP["valB"][0])

missB, _ = miss_of(X["valB"])
cref = pc.conf_ref(P["valB"].mean(0), Y["valB"], missB)

c_fa = y_tr.mean() / (1 - y_tr.mean())
pA = P["valA"].mean(0)
cands_t = np.unique(pA)
costs = [c_fa * ((pA >= t) & (Y["valA"] == 0)).sum() + ((pA < t) & (Y["valA"] == 1)).sum() for t in cands_t]
t_star = float(cands_t[int(np.argmin(costs))])

# deferral training data: Train OOF signals
missT, mcT = miss_of(X["train"])
pT, sT = oof.mean(0), oof.std(0)
pvT = [np.zeros(len(pT)), np.zeros(len(pT))]
oodpT, extT = np.zeros(len(pT)), np.zeros(len(pT), bool)
for k in range(K):
    te = FOLD_OF == k
    a_, r_ = pc.conf_pvals(pT[te], missT[te], pc.conf_ref(pT[~te], y_tr[~te], missT[~te]))
    pvT[0][te], pvT[1][te] = a_, r_
    oodpT[te] = pc.ood_pval(ood_score_tr[te], ood_score_tr[~te]); extT[te] = ood_score_tr[te] > ood_score_tr[~te].max()
ST, _ = pc.signals(pT, sT, missT, mcT, pvT, oodpT, t_star, c_fa)
predT = (pT >= t_star).astype(int); eT = (predT != y_tr).astype(int); cT = np.where(predT == 1, c_fa, 1.0)
fT = ood_hard_tr | extT

# Validation-A signals
missA, mcA = miss_of(X["valA"])
sA = P["valA"].std(0)
pvA = pc.conf_pvals(pA, missA, cref)
scA = anom(PREP["valA"][0])
hardA = pc.hard_ood(X["valA"], known, nmin, nmax, C)[0]
SA, _ = pc.signals(pA, sA, missA, mcA, pvA, pc.ood_pval(scA, REF_B), t_star, c_fa)
predA = (pA >= t_star).astype(int); eA = (predA != Y["valA"]).astype(int); cA = np.where(predA == 1, c_fa, 1.0)
fA = hardA | (scA > REF_B.max())
XdA = PREP["valA"][0][NUMERIC].values

print("deferral model ...")
best = None
for nm, mdl, use_x in [("LR (uncertainty signals)", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), False),
                       ("GBM (signals + applicant features)", HistGradientBoostingClassifier(
                           random_state=SEED, max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                           min_samples_leaf=20), True)]:
    FTm = np.column_stack([ST, Xd_tr]) if use_x else ST
    FAm = np.column_stack([SA, XdA]) if use_x else SA
    fitted = clone(mdl).fit(FTm[~fT], eT[~fT])
    riskA = fitted.predict_proba(FAm)[:, 1] * cA
    score = pc.aurc(riskA[~fA], (eA * cA)[~fA])
    print(f"  {nm}: Val-A AURC {score:.4f}")
    if best is None or score < best[0]:
        best = (score, nm, fitted, use_x, riskA)
_, variant, defer, use_x, riskA = best
modes = pc.operating_modes(riskA, predA, eA, fA, eA * cA, X["valA"][C["LOAN"]].isna().values)
print("t* =", round(t_star, 3), "| modes:", modes)

act = {"LOAN_AMOUNT": "decrease", "TERM": "increase", "OUTST_LOAN": "decrease"}
bundle = dict(
    meta=dict(source="SYNTHETIC DEMO DATA (not the bank's data)", final_model="Random Forest", calibration="isotonic",
              is_demo=True, created=datetime.datetime.now().isoformat(timespec="seconds"), n_train=int(len(y_tr)),
              train_approval_rate=float(y_tr.mean())),
    cols=C, imputers=IMPS, model=MODEL, calibrator=dict(method="isotonic", obj=cal),
    ood=dict(known=known, nmin=nmin.to_dict(), nmax=nmax.to_dict(), det_pre=det_pre, det_iso=det_iso, ref_b=REF_B),
    conformal_ref=cref,
    layer=dict(t_star=t_star, c_fa=float(c_fa), defer=defer, use_x=use_x, variant=variant, modes=modes),
    valA_stats=dict(median_margin=float(np.median(np.abs(pA - t_star))), sigma_p75=float(np.percentile(sA, 75))),
    counterfactual=dict(actionable=act,
                        grid={c: np.unique(np.nanpercentile(X["train"][c], np.arange(5, 100, 5))) for c in act},
                        iqr={c: float(np.subtract(*np.nanpercentile(X["train"][c], [75, 25]))) or 1.0 for c in act}),
    form_hints={c: dict(p5=float(np.nanpercentile(X["train"][c], 5)), median=float(np.nanmedian(X["train"][c])),
                        p95=float(np.nanpercentile(X["train"][c], 95))) for c in C["num_cols"]},
)
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(out_dir, exist_ok=True)
joblib.dump(bundle, os.path.join(out_dir, "demo_bundle.joblib"), compress=3)
raw.sample(40, random_state=1).to_csv(os.path.join(out_dir, "..", "sample_data", "sample_applications.csv"), index=False)
print("saved models/demo_bundle.joblib and sample_data/sample_applications.csv")
