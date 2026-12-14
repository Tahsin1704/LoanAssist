"""
LoanAssist — decision-support web app for loan officers.

Built on the thesis pipeline ("An Uncertainty-Aware Explainable Machine Learning Framework
for Home Loan Approval Prediction"). The model recommends APPROVE / REJECT / REVIEW;
the loan officer always makes and records the final decision.

Run:   python app.py            then open http://127.0.0.1:5000
Model: set LOAN_BUNDLE=/path/to/loan_model_bundle.joblib (exported from Colab);
       without it the synthetic demo bundle in models/ is used.
"""
import io
import json
import os
import sqlite3
import uuid
import datetime as dt

import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, g, flash, send_file, jsonify, abort

from loanapp.engine import LoanEngine, MODE_INFO, READABLE

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "models", "loan_model_bundle.joblib")
DEMO = os.path.join(HERE, "models", "demo_bundle.joblib")
BUNDLE = os.environ.get("LOAN_BUNDLE") or (REAL if os.path.exists(REAL) else DEMO)
DB_PATH = os.environ.get("LOAN_DB", os.path.join(HERE, "data", "loanassist.db"))

app = Flask(__name__)
app.secret_key = os.environ.get("LOAN_SECRET", "change-this-secret-key")
ENGINE = LoanEngine(BUNDLE)
C = ENGINE.C


# ------------------------------------------------------------------ database
def db():
    if "db" not in g:
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def _close(_):
    d = g.pop("db", None)
    if d is not None:
        d.close()


def init_db():
    with app.app_context():
        db().executescript("""
        CREATE TABLE IF NOT EXISTS cases (
            id TEXT PRIMARY KEY, batch_id TEXT, created TEXT, officer TEXT, applicant_ref TEXT,
            inputs TEXT, result TEXT, recommendation TEXT, mode TEXT, risk REAL, ood INTEGER,
            final_decision TEXT, final_reason TEXT, decided_by TEXT, decided_at TEXT);
        CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
        """)
        db().commit()


def get_mode():
    row = db().execute("SELECT value FROM settings WHERE key='mode'").fetchone()
    avail = ENGINE.available_modes
    if row and row["value"] in avail:
        return row["value"]
    return "v4" if "v4" in avail else avail[-1]


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def to_json(obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    return json.dumps(obj, default=conv)


def save_case(inputs, result, mode, officer, ref, batch_id=None):
    cid = uuid.uuid4().hex[:10]
    db().execute("INSERT INTO cases (id, batch_id, created, officer, applicant_ref, inputs, result, recommendation, mode, risk, ood)"
                 " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                 (cid, batch_id, now(), officer, ref, to_json(inputs), to_json(result), result["decision"], mode,
                  result.get("risk"), int(bool(result.get("ood")))))
    return cid


@app.context_processor
def _globals():
    return dict(engine=ENGINE, MODE_INFO=MODE_INFO, current_mode=get_mode(), READABLE=READABLE, C=C)


@app.template_filter("money")
def _money(v):
    try:
        return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{float(v):,.0f}"
    except (TypeError, ValueError):
        return v


# ------------------------------------------------------------------ pages
FORM_FIELDS = [
    ("APPLICANT_INCOME", "Monthly income (BDT)"), ("LOAN_AMOUNT", "Requested loan amount (BDT)"),
    ("TERM", "Term (months)"), ("AGE", "Age (years)"), ("OUTST_LOAN", "Outstanding loan (BDT)"),
    ("SUM_OF_COST", "Property value (BDT)"),
]


@app.route("/")
def index():
    rows = db().execute("SELECT recommendation, final_decision FROM cases").fetchall()
    stats = dict(total=len(rows), approve=sum(r[0] == "Approve" for r in rows), reject=sum(r[0] == "Reject" for r in rows),
                 review=sum(r[0] == "Review" for r in rows), pending=sum(r[1] is None and r[0] != "Not eligible" for r in rows),
                 overridden=sum(r[1] is not None and r[0] in ("Approve", "Reject") and r[1] != r[0] for r in rows))
    pending = db().execute("SELECT * FROM cases WHERE final_decision IS NULL AND recommendation='Review' "
                           "ORDER BY ood DESC, risk DESC LIMIT 8").fetchall()
    return render_template("index.html", stats=stats, pending=pending)


@app.route("/assess", methods=["GET", "POST"])
def assess():
    if request.method == "GET":
        return render_template("assess.html", fields=FORM_FIELDS, cats=ENGINE.categories(),
                               hints=ENGINE.B.get("form_hints", {}), values={})
    f = request.form
    inputs = {k: (f.get(k) or None) for k, _ in FORM_FIELDS}
    for c in C["cat_cols"]:
        inputs[c] = f.get(c) or None
    mode = get_mode()
    result = ENGINE.assess(pd.DataFrame([inputs]), mode=mode)[0]
    cid = save_case(inputs, result, mode, f.get("officer", "").strip(), f.get("applicant_ref", "").strip())
    db().commit()
    return redirect(url_for("case", cid=cid))


@app.route("/case/<cid>")
def case(cid):
    row = db().execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone()
    if row is None:
        abort(404)
    result = json.loads(row["result"])
    if result.get("eligible") and "factors" not in result:          # batch rows: explain on first view
        result = ENGINE.assess(pd.DataFrame([json.loads(row["inputs"])]), mode=row["mode"])[0]
        db().execute("UPDATE cases SET result=? WHERE id=?", (to_json(result), cid))
        db().commit()
    return render_template("case.html", row=row, r=result, inputs=json.loads(row["inputs"]), fields=FORM_FIELDS)


@app.route("/case/<cid>/decide", methods=["POST"])
def decide(cid):
    row = db().execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone()
    if row is None:
        abort(404)
    final, reason, officer = request.form.get("final_decision"), request.form.get("final_reason", "").strip(), \
        request.form.get("officer", "").strip()
    if final not in ("Approve", "Reject"):
        flash("Choose Approve or Reject.", "error")
        return redirect(url_for("case", cid=cid))
    if not officer:
        flash("Enter the name of the officer who makes the decision.", "error")
        return redirect(url_for("case", cid=cid))
    if final != row["recommendation"] and not reason:
        flash("A reason is required when the final decision differs from the recommendation (or the case was sent to review).", "error")
        return redirect(url_for("case", cid=cid))
    db().execute("UPDATE cases SET final_decision=?, final_reason=?, decided_by=?, decided_at=? WHERE id=?",
                 (final, reason, officer, now(), cid))
    db().commit()
    flash(f"Final decision recorded: {final}.", "ok")
    return redirect(url_for("case", cid=cid))


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template("batch.html", required=C["FEATURES"])
    up = request.files.get("file")
    if not up or not up.filename:
        flash("Choose a CSV or Excel file.", "error")
        return redirect(url_for("batch"))
    try:
        df = pd.read_csv(up) if up.filename.lower().endswith(".csv") else pd.read_excel(up)
    except Exception as ex:
        flash(f"Could not read the file: {ex}", "error")
        return redirect(url_for("batch"))
    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in C["FEATURES"] if c not in df.columns]
    if missing_cols:
        flash("These columns are missing in the file: " + ", ".join(missing_cols), "error")
        return redirect(url_for("batch"))
    if len(df) > 5000:
        flash("Please upload at most 5,000 applications at a time.", "error")
        return redirect(url_for("batch"))
    mode, bid = get_mode(), uuid.uuid4().hex[:8]
    ref_col = next((c for c in ["CST_NO", "APPLICANT_ID", "ID"] if c in df.columns), None)
    results = ENGINE.assess(df, mode=mode, explain=False, with_counterfactual=False)
    officer = request.form.get("officer", "").strip()
    for i, res in enumerate(results):
        inputs = {c: (None if pd.isna(df[c].iloc[i]) else df[c].iloc[i].item() if hasattr(df[c].iloc[i], "item")
                      else df[c].iloc[i]) for c in C["FEATURES"]}
        save_case(inputs, res, mode, officer, str(df[ref_col].iloc[i]) if ref_col else f"row {i + 2}", batch_id=bid)
    db().commit()
    return redirect(url_for("queue", bid=bid))


def queue_rows(bid):
    rows = db().execute("SELECT * FROM cases WHERE batch_id=?", (bid,)).fetchall()
    order = {"Review": 0, "Reject": 1, "Approve": 2, "Not eligible": 3}
    return sorted(rows, key=lambda r: (order.get(r["recommendation"], 4), -(r["ood"] or 0), -(r["risk"] or 0)))


@app.route("/batch/<bid>")
def queue(bid):
    rows = queue_rows(bid)
    if not rows:
        abort(404)
    parsed = [(r, json.loads(r["result"])) for r in rows]
    counts = {k: sum(r["recommendation"] == k for r in rows) for k in ["Approve", "Reject", "Review", "Not eligible"]}
    return render_template("queue.html", bid=bid, parsed=parsed, counts=counts, total=len(rows))


@app.route("/batch/<bid>/download")
def download(bid):
    out = []
    for r in queue_rows(bid):
        res = json.loads(r["result"])
        out.append(dict(applicant=r["applicant_ref"], recommendation=r["recommendation"], review_reason=res.get("reason", ""),
                        approval_probability=res.get("p"), sigma=res.get("sigma"), error_risk=res.get("risk"),
                        model_would_say=res.get("model_would_say"), p_value_approve=res.get("pv_app"),
                        p_value_reject=res.get("pv_rej"), missing_values=", ".join(res.get("missing", [])),
                        ood_reasons="; ".join(res.get("ood_reasons", [])), final_decision=r["final_decision"],
                        decided_by=r["decided_by"], final_reason=r["final_reason"]))
    buf = io.BytesIO(pd.DataFrame(out).to_csv(index=False).encode("utf-8"))
    return send_file(buf, mimetype="text/csv", as_attachment=True, download_name=f"recommendations_{bid}.csv")


@app.route("/log")
def log():
    status = request.args.get("status", "all")
    q = "SELECT * FROM cases"
    if status == "pending":
        q += " WHERE final_decision IS NULL AND recommendation != 'Not eligible'"
    elif status == "decided":
        q += " WHERE final_decision IS NOT NULL"
    rows = db().execute(q + " ORDER BY created DESC LIMIT 500").fetchall()
    return render_template("log.html", rows=rows, status=status)


@app.route("/settings", methods=["GET", "POST"])
def settings():
    if request.method == "POST":
        m = request.form.get("mode")
        if m in ENGINE.available_modes:
            db().execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('mode', ?)", (m,))
            db().commit()
            flash(f"Operating mode changed to {MODE_INFO[m]['short']}. New assessments use it.", "ok")
        return redirect(url_for("settings"))
    return render_template("settings.html", modes=ENGINE.L["modes"], avail=ENGINE.available_modes)


@app.route("/api/assess", methods=["POST"])
def api_assess():
    """JSON API: {"applications": [{...}, ...], "mode": "v4"} -> list of recommendations."""
    body = request.get_json(force=True, silent=True) or {}
    apps = body.get("applications") or ([body] if body else [])
    if not apps:
        return jsonify(error="send {'applications': [...]}"), 400
    mode = body.get("mode") if body.get("mode") in ENGINE.available_modes else get_mode()
    res = ENGINE.assess(pd.DataFrame(apps), mode=mode, explain=bool(body.get("explain", True)),
                        with_counterfactual=bool(body.get("counterfactual", False)))
    return app.response_class(to_json(dict(mode=mode, results=res)), mimetype="application/json")


init_db()

if __name__ == "__main__":
    print(f"Model bundle: {BUNDLE}{'  (DEMO — synthetic data)' if ENGINE.is_demo else ''}")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
