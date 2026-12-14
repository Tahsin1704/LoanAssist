"""
Finds example applications (made-up numbers, no real customer) that the model recommends
APPROVE, REJECT and REVIEW, and saves them to sample_data/examples.csv.

    python tools/find_examples.py
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from loanapp.engine import LoanEngine  # noqa: E402

real = os.path.join(HERE, "models", "loan_model_bundle.joblib")
eng = LoanEngine(real if os.path.exists(real) else os.path.join(HERE, "models", "demo_bundle.joblib"))
C, H = eng.C, eng.B["form_hints"]
cats = {c: [v for v in vals if v != "MISSING"] for c, vals in eng.categories().items()}
rng = np.random.default_rng(7)

# made-up applicants inside the usual Train range (5th-95th percentile)
n = 400
rows = []
for _ in range(n):
    r = {}
    for c in C["num_cols"]:
        lo, hi = H[c]["p5"], H[c]["p95"]
        v = np.exp(rng.uniform(np.log(max(lo, 1)), np.log(max(hi, 2)))) if hi > 10 * max(lo, 1) else rng.uniform(lo, hi)
        r[c] = round(float(v), -3) if v > 10000 else round(float(v))
    for c in C["cat_cols"]:
        r[c] = rng.choice(cats[c])
    rows.append(r)
df = pd.DataFrame(rows)
res = eng.assess(df, mode="v4", explain=False, with_counterfactual=False)
df["recommendation"] = [x["decision"] for x in res]
df["approval_probability"] = [round(x.get("p", np.nan), 3) for x in res]
df["error_risk"] = [round(x.get("risk", np.nan), 3) for x in res]
df["reason"] = [x.get("reason", "") for x in res]

picked = []
for dec, key, asc in [("Approve", "error_risk", True), ("Reject", "error_risk", True), ("Review", "error_risk", False)]:
    sub = df[df.recommendation == dec].sort_values(key, ascending=asc)
    picked.append(sub.head(2))
out = pd.concat(picked)
os.makedirs(os.path.join(HERE, "sample_data"), exist_ok=True)
out.to_csv(os.path.join(HERE, "sample_data", "examples.csv"), index=False)
print(df.recommendation.value_counts().to_string(), "\n")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(out.to_string(index=False))
print("\nSaved: sample_data/examples.csv  (enter these values in 'New application', or upload the file in 'Batch upload')")