# LoanAssist: home loan decision support

LoanAssist is a web application built on the thesis *"An Uncertainty-Aware Explainable Machine Learning Framework
for Home Loan Approval Prediction"* (Tahsin Zaman, Yeasin Morshed Joy, Shahria Amin, UAP, 2026).

For every application it recommends **APPROVE**, **REJECT** or **REVIEW**. The loan officer always records the final
decision. The app runs the thesis pipeline unchanged:

| Step in the app | Thesis step |
|---|---|
| Cleaning: impossible values become missing, applicants under 18 are not eligible | Step 1 |
| Missing flags, 5 imputations, ratio features (LTV, payment-to-income, ...) | Step 4 |
| Tuned Random Forest + isotonic calibration, giving p̄ ± σ over the 5 imputations | Steps 6–8 |
| OOD check: new category, out of Train range, or rarer than every Validation-B application | Step 9 |
| Mondrian conformal p-values (Approve / Reject) | Step 10 |
| Cost-aware learned deferral: risk = P(error) × cost; t*, t_A, t_R | Step 11 |
| SHAP factors, counterfactual suggestion, AI assessment report | Step 13 |
| Review queue sorted by risk (OOD first) | Step 14 |

**Operating modes** (Settings) follow the exported model:
- 16-feature model (exported from Thesis_1, Version 3 or Version 4; all three share it): Baseline, Version 3, Version 4
- 21-feature model with the text fields (exported from Version 1 or Version 2): Version 1, Version 2

Only the review thresholds differ between the modes of one model. The bank can switch modes at any time.

## Run it (demo model)

```bash
pip install -r requirements.txt
python tools/make_demo_bundle.py      # builds models/demo_bundle.joblib from SYNTHETIC data (about 15 s)
python app.py                         # open http://127.0.0.1:5000
```

The demo model is trained on synthetic data, and the app shows a banner saying so.

## Use the real thesis model

1. Open any of the thesis notebooks (Thesis_1 or Version 1–4) in Colab and run it from the top. Checkpoints load
   from Drive, so nothing is retrained.
2. Upload `LoanAssist_app.zip` and run `!unzip -q LoanAssist_app.zip -d /content/`.
3. Paste `export/export_cell.py` as the last cell and run it. It writes `loan_model_bundle.joblib` to the outputs
   folder and checks, for each mode, that the app gives the same recommendations as the notebook on 300 test
   applicants.
4. Copy the bundle to `models/loan_model_bundle.joblib`. The app uses it automatically. You can also set
   `LOAN_BUNDLE=/path/to/bundle`.
5. Install the **same scikit-learn version** that Colab used (`import sklearn; sklearn.__version__`). A pickled
   model may not load under a different version.

The bundle holds no applicant rows. It was still learned from the bank's confidential data, so do not put it on
GitHub (`.gitignore` already excludes it).

## Pages

- **New application**: a form; empty fields are allowed. Opens the AI assessment report.
- **AI assessment report**: the recommendation, why it was given, p̄ ± σ against t*, the conformal p-values, the error
  risk against its threshold, OOD reasons, the main factors, and the smallest realistic change that leads to Approve.
  The officer records the final decision. A reason is required for review cases and overrides.
- **Batch upload**: a CSV or Excel file with columns `APPLICANT_INCOME, LOAN_AMOUNT, TERM, AGE, OUTST_LOAN,
  SUM_OF_COST, MARTIAL_STATUS, EMP_TYPE` (optional `CST_NO`). Returns the review queue and a CSV download.
- **Decision log**: an audit trail of every recommendation and final decision (SQLite, `data/loanassist.db`).
- **Settings**: choose the operating mode.
- **API**: `POST /api/assess` with `{"applications": [{...}], "mode": "v4"}` returns JSON.

## Deploy for several users

`python run_server.py` starts the app with waitress on port 8000. Put it behind the bank's login (for example a
reverse proxy with SSO) before real use, because this version has no user accounts of its own.

## Project layout

```
app.py                    Flask web app (pages, decision log, API)
run_server.py             production start (waitress)
loanapp/pipeline_core.py  the notebook's functions (cleaning, features, OOD, conformal, deferral, thresholds)
loanapp/engine.py         LoanEngine: loads the bundle, scores applications, explanations, counterfactuals
export/export_cell.py     Colab cell that exports the trained bundle from any thesis notebook
tools/make_demo_bundle.py synthetic demo bundle
templates/, static/       user interface
sample_data/              synthetic sample file for the batch upload
```
