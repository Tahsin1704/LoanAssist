# =====================================================================================
# EXPORT CELL: works in ANY of the thesis notebooks
#   Thesis_1, Thesis_version_1, _2, _3, _4  (Home_Loan data)
#
# 1. Run the notebook from the top. Checkpoints load from Drive and nothing is retrained.
#    It must have run at least up to Step 12 (Test).
# 2. Unzip LoanAssist_app.zip so that /content/loan_app exists:
#        !unzip -q LoanAssist_app.zip -d /content/
# 3. Paste this whole cell at the END of the notebook and run it.
#
# Output: <OUT>/loan_model_bundle.joblib, which you copy to loan_app/models/ on your PC.
# The bundle holds no applicant rows, only fitted models, reference numbers, and Train
# category lists and ranges. It was learned from confidential bank data: keep it private.
# =====================================================================================
import sys, os, joblib, datetime, numpy as np
APP_DIR = "/content/loan_app"                  # change if you unzipped somewhere else
sys.path.insert(0, APP_DIR)
from loanapp import pipeline_core as pc
from loanapp.engine import LoanEngine, MODE_INFO

# --- review thresholds of every version, learned on Validation-A (same rules as the notebooks)
_predA = (P_CAL["valA"].mean(0) >= LAYER["t_star"]).astype(int)
MODES = pc.operating_modes(LAYER["riskA"], _predA, LAYER["errA"], LAYER["forcedA"], LAYER["errcostA"],
                           X_raw["valA"][LOAN].isna().values)
N_FEAT = len(FW.feats)
print(f"Model: {BEST} with {N_FEAT} features")
for k, m in MODES.items():
    print(f"  {k:9s}", {a: round(b, 4) for a, b in m.items() if a != 'rule'})
print("Thesis values to compare: V2 t_A 0.4481 / t_R 0.1860 · V3 t_A 0.5008 / t_R 0.3823 · V4 t_A 0.4879 / t_R 0.1448")

_cal = FW.calibrator
BUNDLE = dict(
    meta=dict(source=f"thesis notebook ({N_FEAT}-feature model)", final_model=BEST, calibration=CAL_METHOD, is_demo=False,
              created=datetime.datetime.now().isoformat(timespec="seconds"), n_train=int(len(y_tr)),
              train_approval_rate=float(y_tr.mean()), fingerprint=FINGERPRINT),
    cols=dict(INCOME=INCOME, LOAN=LOAN, TERM=TERM, AGE=AGE, OUTST=OUTST, COST=COST,
              num_cols=list(num_cols), cat_cols=list(cat_cols), FEATURES=list(FEATURES), FLAG_SRC=list(FLAG_SRC),
              XF=list(FW.feats), nf=[f for f in FW.feats if f in NUMERIC_ALL], MIN_LEGAL_AGE=CONFIG["MIN_LEGAL_AGE"]),
    imputers=list(IMPS_FULL),
    model=FW.member,
    calibrator=dict(method=_cal.method if _cal is not None else "none", obj=getattr(_cal, "m", None)),
    ood=dict(known={c: sorted(v) for c, v in KNOWN.items()}, nmin=NMIN.to_dict(), nmax=NMAX.to_dict(),
             det_pre=DET[0], det_iso=DET[1], ref_b=np.asarray(REF_B)),
    conformal_ref=LAYER["cref"],
    layer=dict(t_star=float(LAYER["t_star"]), c_fa=float(LAYER["c_fa"]), defer=LAYER["defer"], use_x=bool(LAYER["use_x"]),
               variant=LAYER["variant"], modes=MODES),
    valA_stats=dict(median_margin=float(np.median(np.abs(P_CAL["valA"].mean(0) - LAYER["t_star"]))),
                    sigma_p75=float(np.percentile(P_CAL["valA"].std(0), 75))),
    counterfactual=dict(actionable=dict(ACTIONABLE), grid={c: np.asarray(v) for c, v in GRID.items()}, iqr=dict(IQR)),
    form_hints={c: dict(p5=float(np.nanpercentile(X_raw["train"][c], 5)), median=float(np.nanmedian(X_raw["train"][c])),
                        p95=float(np.nanpercentile(X_raw["train"][c], 95))) for c in num_cols},
)
_path = f"{OUT}/loan_model_bundle.joblib"
joblib.dump(BUNDLE, _path, compress=3)
print(f"\nSaved: {_path}  ({os.path.getsize(_path) / 1e6:.1f} MB)")
import sklearn; print("scikit-learn version (install the same on your PC):", sklearn.__version__)

# --- self-check: the app must reproduce this notebook's own recommendations on Test --------
_eng = LoanEngine(_path)
_n = 300
_Xt = X_raw["test"].iloc[:_n]
_comp = ~_Xt[num_cols].isna().any(axis=1).values
print(f"\nSelf-check on {_n} Test applicants ({_comp.sum()} complete, {(~_comp).sum()} with missing values)")
for _m in _eng.available_modes:
    _res = _eng.assess(_Xt, mode=_m, explain=False, with_counterfactual=False)
    _same = np.array([r["decision"] == d for r, d in zip(_res, R["decision"][:_n])])
    _dp = np.abs(np.array([r["p"] for r in _res]) - R["p"][:_n])
    print(f"  mode {MODE_INFO[_m]['short']:10s}: complete rows same {_same[_comp].mean():6.1%} (max |Δp̄| {_dp[_comp].max():.0e})"
          f" · rows with missing values same {_same[~_comp].mean():6.1%}")
print("The mode of THIS notebook must show 100% on complete rows. Rows with missing values differ a little because")
print("the 5 imputations are new random draws (fixed per applicant in the app).")
