"""
LoanEngine: scores applications with the trained bundle exported from the thesis notebook.

For each application it returns the framework's recommendation (APPROVE / REJECT / REVIEW)
and everything a loan officer needs to see: p̄ ± σ, conformal p-values, error risk, the
OOD reasons, the top SHAP factors and a realistic counterfactual suggestion.
"""
import __main__
import zlib
import threading
import numpy as np
import pandas as pd
import joblib

from . import pipeline_core as pc

# The OOD detector's preprocessing was pickled in Colab with a function that lived in
# the notebook's __main__. Make the same function available before loading.
if not hasattr(__main__, "log1p_clip"):
    __main__.log1p_clip = pc.log1p_clip

MODE_INFO = {
    # 16-feature model (Thesis_1, Version 3, Version 4 share it)
    "baseline": dict(name="Baseline (one review threshold)", short="Baseline", features=16,
                     thesis=dict(accuracy=90.28, coverage=53.1, review=46.9, error_capture=None)),
    "v3": dict(name="Version 3 (most applications decided)", short="Version 3", features=16,
               thesis=dict(accuracy=89.42, coverage=58.2, review=41.8, error_capture=69.5)),
    "v4": dict(name="Version 4 (Baseline accuracy, more coverage)", short="Version 4", features=16,
               thesis=dict(accuracy=90.20, coverage=54.0, review=46.0, error_capture=73.8)),
    # 21-feature model with the text fields (Version 1 and Version 2 share it)
    "v1": dict(name="Version 1 (highest accuracy, most reviews)", short="Version 1", features=21,
               thesis=dict(accuracy=92.88, coverage=44.8, review=55.2, error_capture=84.3)),
    "v2": dict(name="Version 2 (high accuracy, fewer reviews)", short="Version 2", features=21,
               thesis=dict(accuracy=91.46, coverage=51.9, review=48.1, error_capture=78.2)),
}


READABLE = {
    "APPLICANT_INCOME": "Monthly income", "LOAN_AMOUNT": "Loan amount", "TERM": "Term (months)",
    "AGE": "Age", "OUTST_LOAN": "Outstanding loan", "SUM_OF_COST": "Property value",
    "LTV": "Loan-to-value", "PAYMENT_TO_INCOME": "Payment-to-income", "EXISTING_DEBT_RATIO": "Existing debt ratio",
    "LOAN_TO_ANNUAL_INCOME": "Loan-to-annual-income", "OUTST_LOAN_missing": "Outstanding loan missing",
    "LOAN_AMOUNT_missing": "Loan amount missing", "SUM_OF_COST_missing": "Property value missing",
    "MISSING_COUNT": "Number of missing values", "MARTIAL_STATUS": "Marital status", "EMP_TYPE": "Employment type",
    "AGE_AT_MATURITY": "Age at maturity", "PROPERTY_TO_INCOME": "Property-to-income",
    "TOTAL_DEBT_BURDEN": "Total debt burden",
}


def readable(feat, cat_cols=()):
    if feat in READABLE:
        return READABLE[feat]
    for c in cat_cols:                                    # one-hot names, e.g. EMP_TYPE_SALARIED
        if feat.startswith(c + "_"):
            return f"{READABLE.get(c, c)} = {feat[len(c) + 1:].title()}"
    return feat


class LoanEngine:
    def __init__(self, bundle_path):
        self.B = joblib.load(bundle_path)
        self.C = self.B["cols"]
        self.L = self.B["layer"]
        self.meta = self.B.get("meta", {})
        pre = self.B["model"].named_steps["pre"]
        self.model_pre, self.model_est = pre, self.B["model"].named_steps["model"]
        self.feat_names = list(pre.get_feature_names_out())
        self._lock = threading.Lock()
        self._shap = None
        try:
            import shap  # noqa: F401
            self._shap = shap.TreeExplainer(self.model_est)
        except Exception:
            self._shap = None

    # ------------------------------------------------------------------ helpers
    @property
    def available_modes(self):
        """Modes that belong to this model (16 features: Baseline / V3 / V4; 21 features: V1 / V2)."""
        nfeat = 21 if len(self.C["XF"]) > 16 else 16
        return [k for k, v in MODE_INFO.items() if v["features"] == nfeat and k in self.L["modes"]]

    @property
    def is_demo(self):
        return bool(self.meta.get("is_demo"))

    def categories(self):
        return {c: sorted(v) for c, v in self.B["ood"]["known"].items()}

    def _calibrate(self, raw):
        cal = self.B["calibrator"]
        raw = np.asarray(raw, float)
        if cal["method"] == "isotonic":
            return cal["obj"].predict(raw)
        if cal["method"] == "sigmoid":
            z = np.log(np.clip(raw, 1e-6, 1 - 1e-6) / (1 - np.clip(raw, 1e-6, 1 - 1e-6)))
            return cal["obj"].predict_proba(z.reshape(-1, 1))[:, 1]
        return raw

    def _prepare_all(self, Xr):
        """The M = 5 prepared versions of every application.

        IterativeImputer(sample_posterior=True) draws random values, and its random state moves on with every
        call. So that the same application always gets the same five draws (and the same recommendation), the
        random state is reset from the application's own values before each row with missing data is imputed.
        Complete rows are not touched by the imputer, so they are handled together.
        """
        C = self.C
        num = C["num_cols"]
        has_na = Xr[num].isna().any(axis=1).values
        preps = []
        for m, imp in enumerate(self.B["imputers"]):
            parts = []
            if (~has_na).any():
                idx = np.where(~has_na)[0]
                parts.append(pc.prepare(Xr.iloc[idx], imp, C).set_index(pd.Index(idx)))
            for i in np.where(has_na)[0]:
                key = "|".join("nan" if pd.isna(v) else f"{float(v):.6g}" for v in Xr[num].iloc[i].values)
                imp.random_state_ = np.random.RandomState(zlib.crc32(f"{key}#{m}".encode()))
                parts.append(pc.prepare(Xr.iloc[[i]], imp, C).set_index(pd.Index([i])))
            preps.append(pd.concat(parts).sort_index().reset_index(drop=True))
        return preps

    def _core(self, Xr, miss=None, mcount=None):
        """p̄, σ, conformal p-values, OOD, risk and prediction for cleaned rows Xr."""
        C, L, O = self.C, self.L, self.B["ood"]
        XF = C["XF"]
        with self._lock:                      # imputers' random state is shared
            preps = self._prepare_all(Xr)
        P = np.vstack([self._calibrate(self.B["model"].predict_proba(x[XF])[:, 1]) for x in preps])
        p, s = P.mean(0), P.std(0)
        if miss is None:
            miss = Xr.isna().any(axis=1).values.astype(int)
        if mcount is None:
            mcount = Xr[C["num_cols"]].isna().sum(axis=1).values.astype(float)
        pv = pc.conf_pvals(p, miss, self.B["conformal_ref"])
        hard, reasons = pc.hard_ood(Xr, O["known"], O["nmin"], O["nmax"], C)
        score = -O["det_iso"].score_samples(O["det_pre"].transform(preps[0][XF]))
        ood_p = pc.ood_pval(score, O["ref_b"])
        extreme = score > O["ref_b"].max()
        S, exp_cost = pc.signals(p, s, miss, mcount, pv, ood_p, L["t_star"], L["c_fa"])
        pred = (p >= L["t_star"]).astype(int)
        if L["defer"] is None:
            risk = exp_cost
        else:
            F = np.column_stack([S, preps[0][C["nf"]].values]) if L["use_x"] else S
            risk = L["defer"].predict_proba(F)[:, 1] * np.where(pred == 1, L["c_fa"], 1.0)
        return dict(preps=preps, p=p, sigma=s, pv_app=pv[0], pv_rej=pv[1], ood_hard=hard, ood_reasons=reasons,
                    ood_extreme=extreme, ood_p=ood_p, ood=hard | extreme, risk=risk, pred=pred, miss=miss, mcount=mcount)

    def _decide(self, r, mode):
        m = self.L["modes"][mode]
        if m["rule"] == "single":
            high = r["risk"] > m["t"]
            thr = np.full(len(r["p"]), m["t"])
        else:
            high = np.where(r["pred"] == 1, r["risk"] > m["t_A"], r["risk"] > m["t_R"])
            thr = np.where(r["pred"] == 1, m["t_A"], m["t_R"])
        review = r["ood"] | high
        decision = np.where(review, "Review", np.where(r["pred"] == 1, "Approve", "Reject"))
        reason = np.where(r["ood"], "out-of-distribution", np.where(high, "high error risk", ""))
        return decision, reason, thr

    # ------------------------------------------------------------------ explanations
    def shap_factors(self, prep_row, k=5):
        Z = pd.DataFrame(self.model_pre.transform(prep_row[self.C["XF"]]), columns=self.feat_names)
        if self._shap is not None:
            v = self._shap.shap_values(Z)
            v = np.asarray(v[1] if isinstance(v, list) else v)
            if v.ndim == 3:
                v = v[..., 1]
            vals, method = v[0], "SHAP (TreeExplainer)"
        else:
            vals, method = self._path_contributions(Z.values[0]), "tree path contributions (install 'shap' for exact SHAP)"
        sr = pd.Series(vals, index=self.feat_names)
        top = sr.reindex(sr.abs().sort_values(ascending=False).index).head(k)
        row = Z.iloc[0]
        out = []
        for f, v in top.items():
            lab = readable(f, self.C["cat_cols"])
            if f.endswith("_missing"):                    # 0/1 flags: say what the applicant actually has
                base = READABLE.get(f[:-len("_missing")], f[:-len("_missing")])
                lab = f"{base} missing" if row[f] > 0.5 else f"{base} given"
            elif f not in self.C["XF"] and " = " in lab and row[f] < 0.5:   # one-hot column that is 0
                lab = lab.replace(" = ", " not ")
            out.append(dict(feature=f, label=lab, value=float(v)))
        return out, method

    def _path_contributions(self, z):
        """Fallback when shap is not installed: Saabas path contributions of the Random Forest."""
        est = self.model_est
        trees = getattr(est, "estimators_", [est])
        contrib = np.zeros(len(z))
        for t in trees:
            tr = t.tree_
            val = tr.value[:, 0, :]
            val = val[:, 1] / val.sum(1)
            node = 0
            while tr.children_left[node] != -1:
                f = tr.feature[node]
                nxt = tr.children_left[node] if z[f] <= tr.threshold[node] else tr.children_right[node]
                contrib[f] += val[nxt] - val[node]
                node = nxt
        return contrib / len(trees)

    def counterfactual(self, Xr_row, miss, mcount, mode):
        """Smallest realistic change (loan ↓, term ↑, outstanding loan ↓) that turns the recommendation into APPROVE."""
        CF = self.B["counterfactual"]
        x = Xr_row.iloc[0]
        act, grid, iqr = CF["actionable"], CF["grid"], CF["iqr"]

        def allowed(c, v):
            return grid[c][grid[c] < v][::-1] if act[c] == "decrease" else grid[c][grid[c] > v]

        keys = [c for c in act if pd.notna(x[c])]
        cands = [{c: float(v)} for c in keys for v in allowed(c, x[c])]
        cands += [{a: float(u), b: float(w)} for ai, a in enumerate(keys) for b in keys[ai + 1:]
                  for u in allowed(a, x[a])[:6] for w in allowed(b, x[b])[:6]]
        if not cands:
            return None
        Xc = Xr_row.iloc[[0] * len(cands)].reset_index(drop=True)
        Xc[list(act)] = Xc[list(act)].astype(float)
        for j, ch in enumerate(cands):
            for c, v in ch.items():
                Xc.loc[j, c] = v
        r = self._core(Xc, miss=np.full(len(Xc), miss), mcount=np.full(len(Xc), mcount))
        dec, _, _ = self._decide(r, mode)
        plausible = ~(r["ood_hard"] | r["ood_extreme"])
        dist = np.array([sum(abs(v - x[c]) / iqr[c] for c, v in ch.items()) for ch in cands])
        good = (dec == "Approve") & plausible
        if not good.any():
            return dict(valid=False)
        j = int(np.argmin(np.where(good, dist, np.inf)))
        return dict(valid=True, new_p=float(r["p"][j]),
                    changes=[dict(field=c, label=READABLE.get(c, c), old=float(x[c]), new=v) for c, v in cands[j].items()])

    # ------------------------------------------------------------------ public API
    def assess(self, df, mode="v4", explain=True, with_counterfactual=True):
        """Score a DataFrame of raw applications. Returns a list of dicts (one per row)."""
        C = self.C
        Xr, under_age, notes = pc.clean_input(df, C)
        results = [None] * len(Xr)
        ok = np.where(~under_age)[0]
        for i in np.where(under_age)[0]:
            results[i] = dict(decision="Not eligible", reason=f"age below {C['MIN_LEGAL_AGE']} — cannot sign a loan contract",
                              notes=notes[i], eligible=False)
        if len(ok) == 0:
            return results
        Xo = Xr.iloc[ok].reset_index(drop=True)
        r = self._core(Xo)
        dec, reason, thr = self._decide(r, mode)
        V = self.B["valA_stats"]
        for j, i in enumerate(ok):
            missing = [c for c in C["num_cols"] if pd.isna(Xo[c].iloc[j])]
            why = []
            if dec[j] == "Approve":
                why.append(f"Approval probability is above the approval threshold t* = {self.L['t_star']:.3f} and the error risk is low.")
            elif dec[j] == "Reject":
                why.append(f"Approval probability is below the approval threshold t* = {self.L['t_star']:.3f} and the error risk is low.")
            elif r["ood"][j]:
                why.append("The application is unlike the applications the model was trained on, so the model does not decide it.")
            else:
                why.append("The learned deferral model expects a high chance that the model's own answer is wrong.")
                if abs(r["p"][j] - self.L["t_star"]) < V["median_margin"]:
                    why.append("The approval probability is close to the threshold.")
                if r["sigma"][j] > V["sigma_p75"]:
                    why.append("Missing values make the probability unstable (high σ).")
                if min(r["pv_app"][j], r["pv_rej"][j]) > 0.1 * max(r["pv_app"][j], r["pv_rej"][j]):
                    why.append("Conformal evidence: both Approve and Reject are plausible.")
            if missing:
                why.append("Missing (filled by multiple imputation): " + ", ".join(READABLE.get(c, c) for c in missing) + ".")
            ood_reasons = list(r["ood_reasons"][j]) + (["more unusual than every reference application"] if r["ood_extreme"][j] else [])
            res = dict(eligible=True, decision=str(dec[j]), reason=str(reason[j]), p=float(r["p"][j]), sigma=float(r["sigma"][j]),
                       pv_app=float(r["pv_app"][j]), pv_rej=float(r["pv_rej"][j]), risk=float(r["risk"][j]),
                       risk_threshold=float(thr[j]), model_would_say="Approve" if r["pred"][j] == 1 else "Reject",
                       ood=bool(r["ood"][j]), ood_reasons=ood_reasons, ood_p=float(r["ood_p"][j]), missing=missing,
                       why=why, notes=notes[i], t_star=float(self.L["t_star"]), mode=mode)
            if explain:
                res["factors"], res["factor_method"] = self.shap_factors(r["preps"][0].iloc[[j]])
            if with_counterfactual and dec[j] != "Approve" and not r["ood"][j]:
                res["counterfactual"] = self.counterfactual(Xo.iloc[[j]], r["miss"][j], r["mcount"][j], mode)
            results[i] = res
        return results
