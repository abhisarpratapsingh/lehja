"""Entry point for Vercel (and any host that looks for an `app` in app.py).

The same FastAPI app as Docker: it serves the API and the web app. On serverless hosts no
two requests share memory or disk, so lehja is stateless there: the browser keeps each
call's state and the speaker's voice profile and sends them with every request.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "core"))
os.environ.setdefault("LEHJA_DATA_DIR", "/tmp/lehja")            # the only writable place on serverless
os.environ.setdefault("LEHJA_WEB_DIR", os.path.join(HERE, "web"))
os.environ.setdefault("LEHJA_BENCH_RESULTS", os.path.join(HERE, "bench", "results.json"))
# Vercel sets this header itself from the real connection, so the rate limiter can trust it
os.environ.setdefault("LEHJA_IP_HEADER", "x-vercel-forwarded-for")

from lehja.api import app  # noqa: E402,F401
