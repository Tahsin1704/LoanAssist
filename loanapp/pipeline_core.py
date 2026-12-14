"""
Pipeline functions copied from Thesis_version_4.ipynb (same logic, same order of signals).

Nothing here learns anything. These functions are used to score a NEW application with
the objects that were fitted in the notebook (imputers, Random Forest, calibrator,
OOD detector, conformal references, deferral model, thresholds).
"""
import re
import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "nan", "<na>", "na", "n/a", "null", "none", "?", "-", "nat"}


def log1p_clip(a):
    """Same function as in the notebook (used inside the OOD detector's preprocessing)."""
    return np.log1p(np.clip(a, 0, None))


# --------------------------------------------------------------------------- cleaning (Step 1)
def clean_numeric(s):
    s = pd.Series(s)
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(object).where(s.notna(), np.nan).astype(str).str.strip()
    t = t.where(~t.str.lower().isin(MISSING_TOKENS), np.nan)
    return pd.to_numeric(t.str.replace(r"[,\s৳$]", "", regex=True), errors="coerce").astype(float)


def clean_category(s):
    s = pd.Series(s)
    t = s.astype(object).where(s.notna(), np.nan).astype(str).str.strip()
    t = t.where(~t.str.lower().isin(MISSING_TOKENS), np.nan)
    return t.str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()


def clean_input(df, C):
    """Row-wise cleaning exactly as in Step 1: types, impossible values -> NaN, legal age check."""
    out = pd.DataFrame(index=df.index)
    for c in C["num_cols"]:
        out[c] = clean_numeric(df[c]) if c in df else np.nan
    for c in C["cat_cols"]:
        out[c] = clean_category(df[c]) if c in df else np.nan
    impossible = {C["INCOME"]: lambda v: v <= 0, C["AGE"]: lambda v: v <= 0, C["TERM"]: lambda v: v <= 0,
                  C["LOAN"]: lambda v: v <= 0, C["COST"]: lambda v: v <= 0, C["OUTST"]: lambda v: v < 0}
    notes = [[] for _ in range(len(out))]
    for c, rule in impossible.items():
        if c not in out:
            continue
        bad = (rule(out[c]) & out[c].notna()).values
        for i in np.where(bad)[0]:
            notes[i].append(f"{c} = {out[c].iloc[i]:,.0f} is not possible, treated as missing")
        out.loc[bad, c] = np.nan
    age = out[C["AGE"]]
    under_age = (age.notna() & (age < C["MIN_LEGAL_AGE"])).values
    return out[C["FEATURES"]].reset_index(drop=True), under_age, notes


# --------------------------------------------------------------------------- features (Step 4)
def engineer(Xi, C):
    out = Xi.copy()
    L, K, T, I, A, O = C["LOAN"], C["COST"], C["TERM"], C["INCOME"], C["AGE"], C["OUTST"]
    out["LTV"] = Xi[L] / Xi[K]
    out["PAYMENT_TO_INCOME"] = (Xi[L] / Xi[T]) / Xi[I]
    if O in Xi:
        out["EXISTING_DEBT_RATIO"] = Xi[O] / (Xi[I] * 12)
        out["TOTAL_DEBT_BURDEN"] = (Xi[O] + Xi[L]) / (Xi[I] * 12)
    out["LOAN_TO_ANNUAL_INCOME"] = Xi[L] / (Xi[I] * 12)
    out["AGE_AT_MATURITY"] = Xi[A] + Xi[T] / 12
    out["PROPERTY_TO_INCOME"] = Xi[K] / (Xi[I] * 12)
    return out


def missing_flags(Xr, C):
    f = {f"{c}_missing": Xr[c].isna().astype(float).values for c in C["FLAG_SRC"] if c in C["num_cols"]}
    f["MISSING_COUNT"] = Xr[C["num_cols"]].isna().sum(axis=1).astype(float).values
    return f


def prepare(Xr, imp, C):
    """flags (before imputation) -> impute numeric -> 'MISSING' category -> ratio features"""
    flags = missing_flags(Xr, C)
    Xi = Xr.copy()
    Xi[C["num_cols"]] = imp.transform(Xr[C["num_cols"]])
    for c in C["cat_cols"]:
        Xi[c] = Xr[c].fillna("MISSING").astype(str)
    Xi = engineer(Xi, C)
    for k, v in flags.items():
        Xi[k] = v
    return Xi.reset_index(drop=True)


# --------------------------------------------------------------------------- OOD (Step 9)
def hard_ood(Xr, known, lo, hi, C):
    reasons = [[] for _ in range(len(Xr))]
    for c in C["cat_cols"]:
        bad = Xr[c].notna() & ~Xr[c].astype(str).isin(known[c])
        for i in np.where(bad.values)[0]:
            reasons[i].append(f"{c} = '{Xr[c].iloc[i]}' not seen in training data")
    for c in C["num_cols"]:
        for i in np.where((Xr[c] > hi[c]).values)[0]:
            reasons[i].append(f"{c} = {Xr[c].iloc[i]:,.0f} above training maximum {hi[c]:,.0f}")
        for i in np.where((Xr[c] < lo[c]).values)[0]:
            reasons[i].append(f"{c} = {Xr[c].iloc[i]:,.0f} below training minimum {lo[c]:,.0f}")
    return np.array([len(r) > 0 for r in reasons]), reasons


def ood_pval(s, ref):
    ref = np.sort(ref)
    return (1 + len(ref) - np.searchsorted(ref, s, side="left")) / (len(ref) + 1)


# --------------------------------------------------------------------------- conformal (Step 10)
def conf_ref(p, y, miss):
    s = 1 - np.where(y == 1, p, 1 - p)
    ref = {c: np.sort(s[y == c]) for c in (0, 1)}
    for c in (0, 1):
        for g in (0, 1):
            ref[(c, g)] = np.sort(s[(y == c) & (miss == g)])
    return ref


def conf_pvals(p, miss, ref, min_group=20):
    out = []
    for c in (1, 0):                                   # (p-value of Approve, p-value of Reject)
        s = 1 - (p if c == 1 else 1 - p)
        pv = np.zeros(len(p))
        for g in (0, 1):
            mk = miss == g
            arr = ref[(c, g)] if len(ref[(c, g)]) >= min_group else ref[c]
            pv[mk] = (1 + len(arr) - np.searchsorted(arr, s[mk], side="left")) / (len(arr) + 1)
        out.append(pv)
    return out[0], out[1]


# --------------------------------------------------------------------------- deferral (Step 11)
def signals(p, s, miss, mcount, pv, ood_p, t_star, c_fa):
    """Same columns, same order as signals() in the notebook with the default options."""
    exp_cost = np.where(p >= t_star, (1 - p) * c_fa, p)
    cols = [p, np.abs(p - t_star), exp_cost, miss, mcount, s, pv[0], pv[1], ood_p]
    return np.column_stack(cols), exp_cost


def knee_threshold(risk, errcost):
    if len(risk) == 0 or errcost.sum() == 0:
        return np.inf
    o = np.argsort(-risk)
    r, e = risk[o], errcost[o]
    x = np.arange(len(r) + 1) / len(r)
    y_ = np.concatenate([[0], np.cumsum(e)]) / e.sum()
    k = int(np.argmax(y_ - x))
    if k == 0:
        return np.inf
    return float((r[k - 1] + r[k]) / 2) if k < len(r) else float(r[-1] - 1e-12)


def two_thresholds(risk, pred, err, forced, target, extra=()):
    cand = np.append(np.unique(np.concatenate([np.quantile(risk[~forced], np.linspace(0, 1, 201)),
                                               [e for e in extra if np.isfinite(e)]])), np.inf)
    best = None
    for a in cand:
        rev_a = (pred == 1) & (risk > a)
        for r in cand:
            auto = ~(forced | rev_a | ((pred == 0) & (risk > r)))
            if not auto.any():
                continue
            acc, cov = 1 - err[auto].mean(), auto.mean()
            if acc >= target and (best is None or cov > best[0]):
                best = (cov, float(a), float(r))
    return None if best is None else (best[1], best[2])


def aurc(risk, err):
    o = np.argsort(risk)
    e = err[o]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def operating_modes(riskA, predA, errA, forcedA, errcostA, loan_missing_A):
    """Review thresholds of every version, learned on Validation-A exactly as in the notebooks.

    baseline : one knee t_defer                                              (Thesis_1)
    v1       : class-wise knees t_A / t_R                                    (Thesis_version_1, 21 features)
    v2 / v3  : class-wise knees without loan-missing applicants, then tau
               search (tau = the knees' own Val-A accuracy)                  (Thesis_version_2 / _3)
    v4       : tau = accuracy of the one-knee rule, then the largest
               coverage; the knees are extra candidates                      (Thesis_version_4)
    Which ones apply depends on the model: v1 / v2 belong to the 21-feature model, baseline / v3 / v4 to the
    16-feature model. The app shows only the ones that belong to the exported model.
    """
    nf = ~forcedA
    mA = predA == 1
    t_defer = knee_threshold(riskA[nf], errcostA[nf])
    modes = {"baseline": dict(rule="single", t=float(t_defer))}
    # Version 1: class-wise knees
    tA1 = knee_threshold(riskA[nf & mA], errcostA[nf & mA])
    tR1 = knee_threshold(riskA[nf & ~mA], errcostA[nf & ~mA])
    modes["v1"] = dict(rule="classwise", t_A=float(tA1), t_R=float(tR1))
    # Versions 2 / 3: A (knees without loan-missing) + B (tau search, no extra candidates)
    base = nf & ~loan_missing_A
    tA = knee_threshold(riskA[base & mA], errcostA[base & mA])
    tR = knee_threshold(riskA[base & ~mA], errcostA[base & ~mA])
    if np.isfinite(t_defer):
        auto = ~(forcedA | np.where(mA, riskA > tA, riskA > tR))
        if auto.any():
            tt = two_thresholds(riskA, predA, errA, forcedA, 1 - errA[auto].mean())
            if tt is not None:
                tA, tR = tt
    modes["v2"] = modes["v3"] = dict(rule="classwise", t_A=float(tA), t_R=float(tR))
    # Version 4: tau from the one-knee rule, knees as extra candidates
    tA4, tR4 = tA1, tR1
    if np.isfinite(t_defer):
        auto = ~(forcedA | (riskA > t_defer))
        if auto.any():
            tt = two_thresholds(riskA, predA, errA, forcedA, 1 - errA[auto].mean(), extra=(t_defer, tA1, tR1))
            if tt is not None:
                tA4, tR4 = tt
    modes["v4"] = dict(rule="classwise", t_A=float(tA4), t_R=float(tR4))
    return modes
