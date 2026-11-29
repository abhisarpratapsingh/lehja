"""Test-wide settings: the suite makes hundreds of heavy calls a minute from one address,
so the per-address demo limit is switched off here. test_access.py turns it back on."""
import os

os.environ.setdefault("LEHJA_RATE_DEMO", "0")
os.environ.pop("LEHJA_API_KEYS", None)
