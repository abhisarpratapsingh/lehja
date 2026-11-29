"""Who may call the hosted API, how often, and how long each call took.

Self-hosted (docker compose up, no settings): the API is open, as it should be on your own box,
with a generous per-address limit on the endpoints that do real work.

Hosted, with LEHJA_API_KEYS set: other apps must send a key, so nobody builds a product on top of
the public demo for free, and every key has its own budget.

  LEHJA_API_KEYS      "name:key,name2:key2". Unset: open API. Keys are compared in constant time
                      and never logged; only the name appears in headers and logs.
  LEHJA_SITE_ORIGINS  origins whose pages may call without a key (the site itself), e.g.
                      "https://lehja-beryl.vercel.app". Those calls get the per-address demo budget.
                      Origin headers can be faked by a script, which is why the demo budget is small.
  LEHJA_RATE_DEMO     heavy calls per minute per address without a key (default 40, 0 = no limit)
  LEHJA_RATE_KEY      heavy calls per minute per key (default 600, 0 = no limit)
  LEHJA_IP_HEADER     the header your own proxy sets with the caller's address (unset: use the
                      connection address; never trust a header a client can write)

The limiter is in memory: exact on one server (Docker), best effort on serverless hosts, where each
instance counts on its own. For a hosted product, put the same limits in the platform's firewall
(for example Vercel's rate-limit rules) or a shared store; the headers and status codes stay the same.
"""

from __future__ import annotations

import hmac
import os
import time
from collections import deque

# endpoints that decode audio or run the analysis: these are what costs money and time
HEAVY = ("/api/analyze", "/api/check", "/api/transcribe", "/api/calibrate", "/api/scenario/turn", "/api/lml/wrap")
# always open: health, discovery, docs, the web app itself
OPEN = ("/api/health", "/api/integrations", "/api/scenarios", "/api/calibration/prompts", "/api/lml/hint", "/api/bench")


def _keys() -> dict[str, str]:
    out = {}
    for part in os.environ.get("LEHJA_API_KEYS", "").split(","):
        if ":" in part:
            name, key = part.split(":", 1)
            if name.strip() and key.strip():
                out[key.strip()] = name.strip()
    return out


def _origins() -> set[str]:
    return {o.strip().rstrip("/") for o in os.environ.get("LEHJA_SITE_ORIGINS", "").split(",") if o.strip()}


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except ValueError:
        return default


class Window:
    """Sliding one-minute window per caller. Small and exact on a single process."""

    def __init__(self, max_callers: int = 5000):
        self.hits: dict[str, deque] = {}
        self.max_callers = max_callers

    def take(self, who: str, per_minute: int, now: float | None = None) -> tuple[bool, int, float]:
        """(allowed, remaining, seconds until a slot frees)."""
        if per_minute <= 0:
            return True, -1, 0.0
        now = time.monotonic() if now is None else now
        q = self.hits.get(who)
        if q is None:
            if len(self.hits) >= self.max_callers:  # forget the quietest callers first
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > 60][: self.max_callers // 2] or list(self.hits)[:1]:
                    self.hits.pop(k, None)
            q = self.hits[who] = deque()
        while q and now - q[0] >= 60:
            q.popleft()
        if len(q) >= per_minute:
            return False, 0, max(0.0, 60 - (now - q[0]))
        q.append(now)
        return True, per_minute - len(q), 0.0


window = Window()


def caller_key(headers) -> str | None:
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return headers.get("x-lehja-key") or None


def client_ip(request) -> str:
    """The caller's address for rate limiting. A client can write any X-Forwarded-For it likes,
    so a forwarded header is trusted only when the host names one in LEHJA_IP_HEADER, the header
    its own proxy sets (app.py names Vercel's). Otherwise the connection's own address is used."""
    name = os.environ.get("LEHJA_IP_HEADER", "").strip().lower()
    if name:
        val = request.headers.get(name, "")
        if val:
            # the right-most entry is the one the trusted proxy appended itself
            return val.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def _key_name(given: str | None, keys: dict[str, str]) -> str | None:
    if not given:
        return None
    for k, n in keys.items():
        if hmac.compare_digest(given.encode(), k.encode()):
            return n
    return None


def _budget(name: str | None, conn) -> tuple[str, int]:
    """(who, calls per minute): per key when a valid key came, else per address."""
    if name:
        return f"key:{name}", _limit("LEHJA_RATE_KEY", 600)
    return f"ip:{client_ip(conn)}", _limit("LEHJA_RATE_DEMO", 40)


def socket_gate(ws) -> dict:
    """The same rules as decide(), for the streaming socket /ws/listen.
    {"ok", "code", "who", "per", "reason"}; close codes follow HTTP: 4401 no or unknown key,
    4429 over budget. Opening the socket costs one heavy call and so does every utterance
    analysed on it (see take_socket), so a socket held open is not a way around the limit.
    A keyless caller admitted by its Origin header gets the small per-address budget, exactly
    like the site's HTTP calls: a script can fake the header, it cannot fake its address."""
    keys = _keys()
    given = caller_key(ws.headers) or ws.query_params.get("key")
    name = _key_name(given, keys)
    if keys and name is None:
        if given:
            return {"ok": False, "code": 4401, "reason": "unknown API key"}
        origin = (ws.headers.get("origin") or "").rstrip("/")
        scheme = "https" if ws.url.scheme == "wss" else "http"
        same = origin and origin == f"{scheme}://{ws.url.netloc}"
        if not (same or origin in _origins()):
            return {"ok": False, "code": 4401, "reason": "this API needs a key"}
    who, per = _budget(name, ws)
    d = {"ok": True, "code": 0, "who": who, "per": per}
    return take_socket(d)


def take_socket(d: dict) -> dict:
    """Spend one heavy call from the budget socket_gate chose."""
    ok, _, retry = window.take(d["who"], d["per"])
    if ok:
        return d
    return {**d, "ok": False, "code": 4429, "reason": "too many requests: slow down", "retry": retry}


def decide(request) -> dict:
    """{"ok", "status", "who", "limit", "remaining", "retry", "reason"} for one request."""
    path = request.url.path
    if not path.startswith("/api/") or path.startswith(OPEN) or request.method == "OPTIONS":
        return {"ok": True, "who": "open"}
    keys = _keys()
    given = caller_key(request.headers)
    name = None
    if given:
        for k, n in keys.items():
            if hmac.compare_digest(given.encode(), k.encode()):
                name = n
                break
        if keys and name is None:
            return {"ok": False, "status": 401, "reason": "unknown API key"}
    heavy = path.startswith(HEAVY)
    if keys and name is None:
        origin = (request.headers.get("origin") or "").rstrip("/")
        referer = request.headers.get("referer") or ""
        site = _origins()
        same = origin and origin == f"{request.url.scheme}://{request.url.netloc}"
        from_site = same or (origin in site) or any(referer.startswith(o + "/") for o in site)
        if not from_site:
            return {"ok": False, "status": 401,
                    "reason": "this API needs a key: send 'Authorization: Bearer <key>'. Self-host with docker compose for open access."}
    if not heavy:
        return {"ok": True, "who": name or "site"}
    who = f"key:{name}" if name else f"ip:{client_ip(request)}"
    per = _limit("LEHJA_RATE_KEY", 600) if name else _limit("LEHJA_RATE_DEMO", 40)
    ok, remaining, retry = window.take(who, per)
    if not ok:
        return {"ok": False, "status": 429, "reason": "too many requests: slow down", "limit": per, "remaining": 0, "retry": retry, "who": who}
    return {"ok": True, "who": name or "demo", "limit": per, "remaining": remaining}
