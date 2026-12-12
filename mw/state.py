"""Persistent state management, locking, cancellation, logging, pruning, and HMAC tokens."""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
from datetime import datetime

from .config import CFG, STATE_VERSION

TOKEN_TTL_DAYS = 7

_state_lock = threading.Lock()
_run_lock = threading.Lock()     # one run or one adoption at a time
_cancel_event = threading.Event()
_progress = {}                   # current phase, for the interface

_VERDICTS = {"recommandé": "recommended", "rejeté": "rejected", "en place": "current"}


def log(msg):
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    run = _progress.get("run")
    if run is not None:
        run.setdefault("log", []).append(line[11:])
        del run["log"][:-200]


def _set_phase(phase, detail=""):
    _progress["phase"] = phase
    _progress["detail"] = detail
    log(f"{phase}{': ' + detail if detail else ''}")


def _migrate_result(res):
    """model-watch (home-server) results -> v4: "apps" became "suites", verdicts are codes."""
    if not isinstance(res, dict):
        return
    if "apps" in res and "suites" not in res:
        res["suites"] = res.pop("apps")
    if res.get("verdict") in _VERDICTS:
        res["verdict"] = _VERDICTS[res["verdict"]]
    cmp = res.get("compare")
    if isinstance(cmp, dict) and "apps" in cmp and "suites" not in cmp:
        cmp["suites"] = cmp.pop("apps")


def migrate_state(state):
    for key in ("results", "intrinsic", "ignored", "used", "pulled"):
        state.setdefault(key, {})
    for key in ("runs", "adoptions"):
        state.setdefault(key, [])
    # Before v2 the VRAM was measured with the current model still loaded:
    # "X % on the GPU" rejections of that time are wrong. v3: the unload
    # was not awaited, the measured VRAM was wrong.
    if state.get("fit_version", 1) < 3:
        for k in [k for k, v in state["intrinsic"].items()
                  if "sur le GPU" in v.get("reason", "") or "on the GPU" in v.get("reason", "")]:
            del state["intrinsic"][k]
        state["results"] = {}
        state.pop("vram_ceiling_gb", None)
        state["fit_version"] = 3
    if state.get("version", 0) < STATE_VERSION:
        for res in state["results"].values():
            _migrate_result(res)
        for run in state["runs"]:
            _migrate_result(run.get("incumbent_result"))
            for cand in run.get("candidates") or []:
                _migrate_result(cand)
        state["version"] = STATE_VERSION
    return state


def load_state():
    try:
        with open(CFG["state_file"]) as f:
            state = json.load(f)
    except (OSError, ValueError):
        state = {}
    return migrate_state(state if isinstance(state, dict) else {})


def save_state(state):
    path = CFG["state_file"]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True, ensure_ascii=False)
    os.replace(tmp, path)


def update_state(fn):
    with _state_lock:
        state = load_state()
        out = fn(state)
        save_state(state)
        return out


def _ver_tuple(text):
    m = re.search(r"([0-9]+(?:\.[0-9]+)*)", str(text or ""))
    return tuple(int(x) for x in m[1].split(".")) if m else ()


def prune_state(state, max_age_days=None, now=None):
    """Remove expired tokens, satisfied Ollama version blocks, and stale cached results."""
    now = time.time() if now is None else float(now)
    state["used"] = {n: e for n, e in (state.get("used") or {}).items() if e > now}
    have = _ver_tuple(state.get("ollama_version"))
    if have and isinstance(state.get("needs_ollama"), dict):
        state["needs_ollama"] = {k: v for k, v in state["needs_ollama"].items()
                                 if (req := _ver_tuple(v)) and have < req}
    days = CFG.get("state_retention_days", 180) if max_age_days is None else float(max_age_days)
    if days <= 0:
        return state
    cutoff = now - days * 86400
    protected = set()
    rec = state.get("recommendation") or {}
    if rec.get("status") == "pending" and rec.get("model") and rec.get("digest"):
        m = str(rec["model"]).strip()
        mfull = m if ":" in m.rsplit("/", 1)[-1] else m + ":latest"
        protected.update({f"{m}@{rec['digest']}", f"{mfull}@{rec['digest']}"})
    results = state.get("results") or {}
    state["results"] = {
        k: v for k, v in results.items()
        if k in protected or not isinstance(v, dict)
        or v.get("evaluated_at") is None or v.get("evaluated_at", 0) >= cutoff
    }
    intrinsic = state.get("intrinsic") or {}
    state["intrinsic"] = {
        k: v for k, v in intrinsic.items()
        if not isinstance(v, dict) or v.get("at") is None or v.get("at", 0) >= cutoff
    }
    return state


def current_schedule(state=None):
    """The schedule chosen in the web interface, else the configured one."""
    state = state if state is not None else load_state()
    return state.get("schedule") or CFG["schedule"]


# --- signed links (same as updock) -----------------------------------------------------

def _b64(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(body):
    return _b64(hmac.new(CFG["secret"].encode(), body.encode(), hashlib.sha256).digest())


def make_token(action, model, extra="", ttl_days=TOKEN_TTL_DAYS):
    """Single-use token, signed with CFG['secret'], valid ``ttl_days`` days."""
    payload = {"a": action, "m": model, "x": extra,
               "e": int(time.time()) + int(float(ttl_days) * 86400), "n": secrets.token_hex(6)}
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    return f"{body}.{_sign(body)}"


def check_token(token, state):
    """Token payload if the signature is valid, not expired and unused, else None."""
    try:
        body, sig = token.split(".", 1)
        if not hmac.compare_digest(sig, _sign(body)):
            return None
        data = json.loads(_unb64(body))
    except (ValueError, UnicodeDecodeError):
        return None
    if data.get("e", 0) < time.time() or data.get("n") in state["used"]:
        return None
    return data


def public_url():
    return CFG["ui"]["public_url"] or f"http://localhost:{CFG['port']}"


def action_url(action, model, extra="", ttl_days=TOKEN_TTL_DAYS):
    token = urllib.parse.quote(make_token(action, model, extra, ttl_days=ttl_days), safe="._-")
    return f"{public_url()}/{action}/{token}"
