"""Web UI HTTP server, REST API, signed action handlers, and daemon scheduler."""

import base64
import hmac
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import docker_env, engine, ollama
from .config import (CFG, HERE, VERSION, _, adopt_enabled, lang, next_run_after,
                     on_configure, parse_schedule, schedule_label, suite_list)
from .state import (_cancel_event, _progress, _run_lock, _state_lock, check_token,
                    current_schedule, load_state, log, save_state)

UI_FILE = os.path.join(HERE, "ui.html")

_ollama_cache = {"t": 0, "up": False}
on_configure(lambda: _ollama_cache.__setitem__("t", 0))


def ollama_status():
    if time.time() - _ollama_cache["t"] > 30:
        _ollama_cache.update(t=time.time(), up=ollama.ollama_up())
    return _ollama_cache["up"]


def api_state():
    state = load_state()
    schedule = current_schedule(state)
    try:
        nxt = next_run_after(parse_schedule(schedule), datetime.now())
        next_run = nxt.timestamp() if nxt else None
    except ValueError:
        next_run = None
    models = docker_env.target_models()
    inc = docker_env.incumbent_model(models)
    inc_result = None
    for run in state["runs"]:
        if run.get("incumbent_result") and docker_env.full_name(run.get("incumbent")) == docker_env.full_name(inc):
            inc_result = run["incumbent_result"]
            break
        # Adopted since: its candidate scores stand for now.
        cand = next((c for c in run.get("candidates") or []
                     if docker_env.full_name(c.get("model")) == docker_env.full_name(inc) and c.get("suites")), None)
        if cand:
            inc_result = cand
            break
    rec = state.get("recommendation")
    if rec and rec.get("status") == "pending" and (
        not inc or docker_env.full_name(rec.get("incumbent")) != docker_env.full_name(inc)
        or docker_env.full_name(rec.get("model")) == docker_env.full_name(inc)
    ):
        rec = None
    prog = dict(_progress)
    running = None
    if prog:
        running = {"phase": prog.get("phase"), "detail": prog.get("detail"),
                   "started": (prog.get("run") or {}).get("started"),
                   "cancelling": _cancel_event.is_set(),
                   "log": ((prog.get("run") or {}).get("log") or [])[-8:]}
    dc, d = CFG["decision"], CFG["discovery"]
    return {
        "version": VERSION, "lang": lang(), "schedule": schedule, "schedule_default": CFG["schedule"],
        "schedule_label": schedule_label(schedule), "next_run": next_run,
        "last_run": state.get("last_run"), "ollama_up": ollama_status(), "ollama_url": ollama.ollama_url(),
        "running": running, "site_warning": state.get("site_warning"),
        "vram_ceiling_gb": state.get("vram_ceiling_gb"),
        "ram_free_gb": state.get("ram_free_gb"),
        "incumbent": {"model": inc, "result": inc_result},
        "models": models, "divergence": docker_env.divergences(models, inc) if inc else [],
        "recommendation": rec if rec and rec.get("status") == "pending" else None,
        "rollback_to": engine.rollback_target(state, inc) if adopt_enabled() else None,
        "adoptions": state["adoptions"][:5],
        "runs": [{k: r.get(k) for k in ("id", "trigger", "started", "finished", "status", "message", "incumbent",
                                        "recommendation", "cases", "candidates", "discovery", "divergence",
                                        "log", "dry", "only_models")} for r in state["runs"][:10]],
        "ignored": state["ignored"],
        "config": {"vram_budget_gb": d["vram_budget_gb"], "max_candidates": d["max_candidates"],
                   "max_download_gb": d["max_download_gb"], "offload_ram_gb": d["offload_ram_gb"],
                   "ram_reserve_gb": d["ram_reserve_gb"], "min_improvement": dc["min_improvement"],
                   "max_regression": dc["max_regression"], "min_speed_ratio": dc["min_speed_ratio"],
                   "min_prompt_speed_ratio": dc.get("min_prompt_speed_ratio", 0.0),
                   "max_avg_seconds": dc.get("max_avg_seconds", 0.0),
                   "confirm_close": dc.get("confirm_close", False),
                   "require_full_gpu": dc["require_full_gpu"], "rollback_days": CFG["adopt"]["rollback_days"],
                   "state_retention_days": CFG["state_retention_days"],
                   "num_ctx": CFG["ollama"]["num_ctx"], "think": CFG["ollama"]["think"],
                   "concurrency": d["concurrency"],
                   "required_capabilities": d["required_capabilities"],
                   "suites": [{"name": s["name"], "label": s["label"], "weight": s["weight"], "type": s["type"],
                               "task_labels": s.get("task_labels") or {}} for s in suite_list()],
                   "adopt": {"enabled": adopt_enabled(), "targets": docker_env.target_names()}},
    }


def _spawn_locked(target, *args, phase="starting", detail="", kw=None):
    _progress.clear()
    _progress.update(phase=phase, detail=detail)
    try:
        threading.Thread(target=target, args=args, kwargs={**(kw or {}), "_locked": True}, daemon=True).start()
    except Exception:
        _progress.clear()
        _run_lock.release()
        raise


def _start(target, *args, phase="starting", detail="", kw=None):
    if not _run_lock.acquire(blocking=False):
        return False
    _spawn_locked(target, *args, phase=phase, detail=detail, kw=kw)
    return True


_schedule_changed = threading.Event()


class Handler(BaseHTTPRequestHandler):
    server_version = "modelwatch"

    def log_message(self, fmt_, *args):
        pass

    def _reply(self, code, body, ctype="text/plain; charset=utf-8", headers=()):
        if not isinstance(body, bytes):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, data):
        self._reply(code, json.dumps(data, ensure_ascii=False), "application/json; charset=utf-8")

    def _authorized(self):
        """Optional password (ui.password), HTTP Basic."""
        password = CFG["ui"]["password"]
        if not password:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Basic "):
            try:
                pwd = base64.b64decode(auth[6:]).decode().split(":", 1)[1]
                if hmac.compare_digest(pwd.encode(), password.encode()):
                    return True
            except (ValueError, IndexError, UnicodeDecodeError):
                pass
        self._reply(401, _("http.password"), headers=[("WWW-Authenticate", 'Basic realm="modelwatch"')])
        return False

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/health":
            return self._reply(200, "ok")
        if path not in ("/", "/api/state"):
            return self._reply(404, "not found")
        if not self._authorized():
            return
        if path == "/":
            with open(UI_FILE, "rb") as f:
                page = f.read().replace(b"__MW_LANG__", lang().encode())
            return self._reply(200, page, "text/html; charset=utf-8")
        try:
            self._json(200, api_state())
        except Exception as exc:  # the page must answer, whatever happens
            self._json(500, {"error": str(exc)})

    def do_POST(self):
        parts = self.path.split("?", 1)[0].strip("/").split("/")
        if parts[0] == "api":
            return self._api(parts[1:])
        if len(parts) != 2 or parts[0] not in ("adopt", "ignore", "rollback"):
            return self._reply(404, "not found")
        self._button(*parts)

    def do_DELETE(self):
        if not self._authorized():
            return
        if self.headers.get("X-Modelwatch") != "1":
            return self._json(403, {"error": _("api.header")})
        parts = self.path.split("?", 1)[0].strip("/").split("/")
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "ignore":
            model = urllib.parse.unquote(parts[2])
            if model:
                engine.unignore_model(model)
                return self._json(200, {"ok": True})
        return self._json(404, {"error": _("api.unknown")})

    def _api(self, parts):
        if not self._authorized():
            return
        # A custom header cannot be sent cross-site without a CORS preflight,
        # which this server never grants.
        if self.headers.get("X-Modelwatch") != "1":
            return self._json(403, {"error": _("api.header")})
        action = parts[0] if parts else ""
        model = urllib.parse.unquote(parts[1]) if len(parts) == 2 else ""
        if action == "schedule" and len(parts) == 1:
            return self._set_schedule()
        if action == "cancel" and len(parts) == 1:
            if not _run_lock.locked():
                return self._json(409, {"error": _("api.not_running")})
            _cancel_event.set()
            log("cancellation requested")
            return self._json(200, {"ok": True})
        if action == "test" and len(parts) == 1:
            try:
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(size, 1024)) or b"{}")
                mref = str(body.get("model") or "").strip() if isinstance(body, dict) else ""
            except ValueError:
                mref = ""
            if not mref or re.search(r"\s", mref):
                return self._json(400, {"error": _("api.bad_model")})
            ok = _start(engine.run_watch, "manual", kw={"only_models": [mref]}, phase="starting", detail=mref)
        elif action == "run" and len(parts) == 1:
            ok = _start(engine.run_watch, "manual", phase="starting")
        elif action == "adopt" and model:
            if not adopt_enabled():
                return self._json(404, {"error": _("api.no_adopt")})
            ok = _start(engine.run_adopt, model, "ui", phase="adopt", detail=model)
        elif action == "rollback" and len(parts) == 1:
            target = (engine.rollback_target(load_state(), docker_env.incumbent_model(docker_env.target_models()))
                      if adopt_enabled() else None)
            if not target:
                return self._json(404, {"error": _("api.no_rollback")})
            ok = _start(engine.run_adopt, target, "ui", True, phase="rollback", detail=target)
        elif action == "ignore" and model:
            engine.ignore_model(model)
            return self._json(200, {"ok": True})
        elif action == "unignore" and model:
            engine.unignore_model(model)
            return self._json(200, {"ok": True})
        else:
            return self._json(404, {"error": _("api.unknown")})
        if not ok:
            return self._json(409, {"error": _("api.busy")})
        return self._json(202, {"ok": True})

    def _set_schedule(self):
        """{"schedule": "1 04:00"} -- empty string = back to the configured schedule."""
        try:
            size = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(size, 2048)) or b"{}")
            spec = body.get("schedule", "") if isinstance(body, dict) else ""
            spec = ", ".join(p.strip() for p in str(spec).split(",") if p.strip())
            if spec:
                parse_schedule(spec)
        except ValueError as exc:  # also covers bad JSON
            log(f"rejected schedule: {exc}")
            return self._json(400, {"error": _("api.bad_schedule")})
        with _state_lock:
            state = load_state()
            if spec and spec != CFG["schedule"]:
                state["schedule"] = spec
            else:
                state.pop("schedule", None)
            save_state(state)
        _schedule_changed.set()
        log(f"schedule set to {current_schedule()}")
        return self._json(200, {"ok": True, "schedule": current_schedule()})

    def _button(self, action, token):
        with _state_lock:
            state = load_state()
            data = check_token(token, state)
            if not data or data["a"] != action:
                return self._reply(403, _("link.invalid"))
            if action != "ignore" and not adopt_enabled():
                return self._reply(404, _("api.no_adopt"))
            model = data["m"]
            if action == "rollback" and data.get("x"):
                inc = docker_env.incumbent_model(docker_env.target_models())
                if inc and docker_env.full_name(inc) != docker_env.full_name(data["x"]):
                    return self._reply(409, _("link.stale"))
            if action != "ignore" and not _run_lock.acquire(blocking=False):
                return self._reply(409, _("api.busy"))   # the link stays usable
            state["used"][data["n"]] = data["e"]
            state["used"] = {n: e for n, e in state["used"].items() if e > time.time()}
            try:
                save_state(state)
            except Exception:
                if action != "ignore":
                    _run_lock.release()
                raise
        if action == "ignore":
            engine.ignore_model(model, data.get("x") or "")
            return self._reply(200, _("link.ignored", model=model))
        if action == "adopt":
            _spawn_locked(engine.run_adopt, model, "ntfy", phase="adopt", detail=model)
            return self._reply(202, _("link.adopt", model=model))
        _spawn_locked(engine.run_adopt, model, "ntfy", True, phase="rollback", detail=model)
        return self._reply(202, _("link.rollback", model=model))


def serve():
    if not CFG["secret"]:
        sys.exit("a secret is required to sign the notification buttons: set MODELWATCH_SECRET "
                 "(openssl rand -hex 32) or `secret` in the configuration")
    parse_schedule(CFG["schedule"])
    server = ThreadingHTTPServer(("0.0.0.0", CFG["port"]), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"modelwatch {VERSION} listening on :{CFG['port']}, runs: {schedule_label(current_schedule())} "
        f"({time.tzname[0]}), config: {CFG['_path'] or 'none (defaults + environment)'}")
    if not ollama.ollama_up():
        log(f"Ollama unreachable ({ollama.ollama_url()}): runs will wait for it")
    if CFG["run_on_start"]:
        engine.run_watch("start")
    while True:
        try:
            slots = parse_schedule(current_schedule())
        except ValueError as exc:
            log(f"{exc} -- falling back to the configured schedule")
            slots = parse_schedule(CFG["schedule"])
        nxt = next_run_after(slots, datetime.now())
        wait = (nxt - datetime.now()).total_seconds() if nxt else 86400
        log(f"next run: {nxt:%Y-%m-%d %H:%M}" if nxt else "no run scheduled")
        # Wake up every 6 h at most: a jumping clock (sleep, DST) never
        # delays a run by days. A schedule changed in the interface wakes too.
        if _schedule_changed.wait(max(1, min(wait, 6 * 3600))):
            _schedule_changed.clear()
            continue
        if nxt and datetime.now() >= nxt:
            if engine.run_watch("schedule") is None:
                log("scheduled run skipped: another one is in progress")
