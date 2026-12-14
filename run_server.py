"""Production-style start (multi-user, no Flask debug server): python run_server.py"""
import os
from waitress import serve
from app import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"LoanAssist on http://0.0.0.0:{port}")
    serve(app, host="0.0.0.0", port=port, threads=4)
