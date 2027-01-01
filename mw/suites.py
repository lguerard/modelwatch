"""Suite runners (HTTP, exec, declarative cases, and plugins)."""

import base64
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.parse

from . import config, docker_env, net, ollama, scorers, state
from .config import CFG, ConfigError, _, expand_env
from .yaml_parser import load_data_file

_PH = re.compile(r"\{(model|max_cases|dry)\}")


def placeholder_values(suite, model, dry):
    return {"model": model, "max_cases": int(suite.get("max_cases") or CFG["max_cases"]),
            "dry": "true" if dry else "false"}


def fill_str(s, values, json_escape=False):
    def repl(m):
        v = str(values[m[1]])
        return json.dumps(v)[1:-1] if json_escape else v
    return _PH.sub(repl, str(s))


def fill_obj(obj, values):
    """Placeholders in a structure; a value that is exactly "{max_cases}" or "{dry}" becomes a number / boolean."""
    if isinstance(obj, dict):
        return {k: fill_obj(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill_obj(v, values) for v in obj]
    if isinstance(obj, str):
        if obj == "{max_cases}":
            return values["max_cases"]
        if obj == "{dry}":
            return values["dry"] == "true"
        return fill_str(obj, values)
    return obj


def supports_dry(suite):
    if suite["type"] == "exec":
        return bool(suite.get("dry_args")) or any("{dry}" in c for c in suite["command"])
    if suite["type"] == "http":
        if "{dry}" in suite["url"]:
            return True
        if str(suite.get("method") or "POST").upper() == "GET":
            return False
        return suite.get("body") is None or "{dry}" in json.dumps(suite.get("body"))
    return True


def normalize_result(data):
    """Check and clean a suite result; raises ValueError when it breaks the contract."""
    tasks = {}
    for name, t in data["tasks"].items():
        if not isinstance(t, dict) or not isinstance(t.get("score"), (int, float)) or isinstance(t["score"], bool):
            raise ValueError(f"task {name}: score must be a number")
        n = int(t.get("n", 1))
        tasks[str(name)] = dict(t, score=round(max(0.0, min(100.0, float(t["score"]))), 1), n=n,
                                failed=int(t.get("failed", 0)),
                                notes=[str(x)[:300] for x in (t.get("notes") or [])][:20])
    return dict(data, tasks=tasks)


def suite_outcome(suite, data, code, text, dry=False):
    if dry and isinstance(data, dict) and isinstance(data.get("tasks"), dict):
        # A dry run only counts the cases: {"tasks": {"t": {"n": 4}}, "cases_hash": "..."}.
        try:
            return {"tasks": {str(t): {"n": int((v or {}).get("n") or 0)} for t, v in data["tasks"].items()},
                    "cases_hash": data.get("cases_hash")}
        except (TypeError, ValueError, AttributeError):
            pass
    if isinstance(data, dict) and isinstance(data.get("tasks"), dict):
        try:
            return normalize_result(data)
        except (ValueError, TypeError) as exc:
            return {"error": _("suite.unreadable", suite=suite["label"], code=code, tail=str(exc))}
    if isinstance(data, dict) and data.get("skipped"):
        return {"skipped": str(data["skipped"])}
    blob = json.dumps(data, ensure_ascii=False) if data is not None else (text or "")
    for rule in suite.get("skip_when") or []:
        if re.search(rule["matches"], blob):
            return {"skipped": str(rule.get("reason") or rule["matches"])}
    if isinstance(data, dict) and data.get("error"):
        return {"error": f"{suite['label']}: {str(data['error'])[:300]}"}
    return {"error": _("suite.unreadable", suite=suite["label"], code=code, tail=(text or "").strip()[-300:])}


def run_exec_suite(suite, model, dry=False):
    cid = docker_env.find_container(suite["container"])
    if not cid:
        return {"skipped": _("suite.no_container", sel=docker_env.describe(suite["container"]))}
    values = placeholder_values(suite, model, dry)
    cmd = [fill_str(c, values) for c in suite["command"]]
    if dry:
        cmd += [fill_str(c, values) for c in suite.get("dry_args") or []]
    args = ["exec"]
    for k, v in (suite.get("env") or {}).items():
        args += ["-e", f"{k}={fill_str(v, values)}"]
    if suite.get("workdir"):
        args += ["-w", str(suite["workdir"])]
    code, out, err = docker_env.docker(*args, cid, *cmd, timeout=float(suite.get("timeout") or 3 * 3600))
    return suite_outcome(suite, docker_env.last_json(out), code, err or out, dry)


def run_http_suite(suite, model, dry=False):
    values = placeholder_values(suite, model, dry)
    body = suite.get("body")
    if body is None:
        body = {"model": "{model}", "max_cases": "{max_cases}", "dry": "{dry}"}
    data = (fill_str(body, values, json_escape=True) if isinstance(body, str)
            else json.dumps(fill_obj(body, values), ensure_ascii=False)).encode()
    method = str(suite.get("method") or "POST").upper()
    headers = {"Content-Type": "application/json", **{str(k): fill_str(v, values)
                                                      for k, v in (suite.get("headers") or {}).items()}}
    url = fill_str(suite["url"], {k: urllib.parse.quote(str(v), safe="") for k, v in values.items()})
    status, _h, raw = net.http_req(url, headers, None if method == "GET" else data, method,
                                   float(suite.get("timeout") or 3 * 3600))
    text = raw.decode(errors="replace")
    if status == 0:
        if _h.get("X-Timeout"):
            return {"error": f"{suite['label']}: timeout ({text[:120]})"}
        return {"skipped": _("suite.unreachable", url=url.split("?")[0]) + f" ({text[:120]})"}
    return suite_outcome(suite, docker_env.last_json(text), status, text, dry)


def _resolve(path, base):
    return path if os.path.isabs(path) else os.path.join(base, path)


def load_cases(suite):
    """Normalized cases of a ``cases`` suite (inline and/or from its file); raises ConfigError."""
    raw = list(suite.get("cases") or [])
    base = suite["_dir"]
    defaults = {}
    if suite.get("file"):
        try:
            data = load_data_file(suite["file"])
        except OSError as exc:
            raise ConfigError(f"suite {suite['name']}: {exc}") from exc
        data = expand_env(data)
        if isinstance(data, dict):
            defaults = data.get("defaults") or {}
            data = data.get("cases")
        if not isinstance(data, list):
            raise ConfigError(f"{suite['file']}: expected a list of cases (or {{cases: [...]}})")
        raw += data
    for key in ("system", "task", "scorer", "num_predict", "schema", "format", "options", "think", "tools"):
        if key in suite and key not in defaults:
            defaults[key] = suite[key]
    cases, ids = [], set()
    for i, c in enumerate(raw):
        where = f"suite {suite['name']}, case {i + 1}"
        if not isinstance(c, dict) or not c.get("prompt"):
            raise ConfigError(f"{where}: needs a prompt")
        c = {**defaults, **c}
        cid = str(c.get("id") or f"case-{i + 1}")
        if cid in ids:
            raise ConfigError(f"{where}: duplicate id {cid!r}")
        ids.add(cid)
        scorer = c.get("scorer") or ("json_fields" if c.get("fields") else "similarity")
        scorer = dict(scorer) if isinstance(scorer, dict) else {"type": str(scorer)}
        for key in ("expect", "fields", "tolerance", "tolerance_pct", "ignore_case", "normalize", "threshold",
                    "field"):
            if key in c and key not in scorer:
                scorer[key] = c[key]
        if scorer.get("type") not in scorers.SCORERS:
            raise ConfigError(f"{where}: scorer must be one of {', '.join(scorers.SCORERS)}")
        if scorer["type"] == "json_fields":
            if not isinstance(scorer.get("fields"), dict) or not scorer["fields"]:
                raise ConfigError(f"{where}: json_fields needs fields: {{name: expected}}")
            for f, spec in scorer["fields"].items():
                if isinstance(spec, dict) and spec.get("match") and spec["match"] not in (
                        "exact", "contains", "regex", "similarity", "numeric", "set"):
                    raise ConfigError(f"{where}: field {f}: unknown match {spec['match']!r}")
        elif "expect" not in scorer:
            raise ConfigError(f"{where}: the {scorer['type']} scorer needs expect")
        images = []
        for p in scorers._listify(c.get("images") or []):
            path = _resolve(str(p), base)
            try:
                with open(path, "rb") as f:
                    images.append(base64.b64encode(f.read()).decode())
            except OSError as exc:
                raise ConfigError(f"{where}: image {path}: {exc.strerror}") from exc
        item = {"id": cid, "task": str(c.get("task") or suite.get("task") or "cases"),
                "weight": float(c.get("weight", 1)), "system": c.get("system"),
                "prompt": str(c["prompt"]), "images": images, "schema": c.get("schema") or c.get("format"),
                "num_predict": int(c.get("num_predict") or 1024), "options": c.get("options") or {},
                "scorer": scorer}
        if "think" in c and c["think"] is not None:
            item["think"] = config._check_think(c["think"], f"{where}.think")
        if c.get("tools") is not None:
            if not isinstance(c["tools"], list):
                raise ConfigError(f"{where}.tools: expected a list")
            item["tools"] = c["tools"]
        cases.append(item)
    return cases


def prepare_cases_suite(suite):
    try:
        cases = load_cases(suite)
    except ConfigError as exc:
        return {"error": str(exc)}
    limit = int(suite.get("max_cases") or len(cases))
    if suite.get("max_cases") and limit < len(cases):
        by_task = {}
        for c in cases:
            by_task.setdefault(c["task"], []).append(c)
        picked = []
        while len(picked) < limit and any(by_task.values()):
            for items in by_task.values():
                if items and len(picked) < limit:
                    picked.append(items.pop(0))
        cases = picked
    blob = json.dumps(cases, sort_keys=True, ensure_ascii=False)
    counts = {}
    for c in cases:
        counts[c["task"]] = counts.get(c["task"], 0) + 1
    return {"cases": cases, "hash": hashlib.sha256(blob.encode()).hexdigest()[:16], "counts": counts}


def run_cases_suite(suite, model, ctx):
    tokens = ns = ptokens = pns = 0
    by_task = {}
    for case in ctx["cases"]:
        ollama._check_cancelled()
        started = time.monotonic()
        msgs = [{"role": "system", "content": case["system"]}] if case["system"] else []
        user = {"role": "user", "content": case["prompt"]}
        if case["images"]:
            user["images"] = case["images"]
        msgs.append(user)
        extra = {}
        if "think" in case:
            extra["think"] = case["think"]
        if case.get("tools"):
            extra["tools"] = case["tools"]
        try:
            resp = ollama.chat(model, msgs, case["num_predict"], case["schema"], options=case["options"],
                               timeout=float(suite.get("timeout") or 600), **extra)
            msg = resp.get("message") or {}
            text = msg.get("content") or ""
            if case["scorer"]["type"] == "tool_call":
                score, notes, failed = scorers.score_tool_call(msg.get("tool_calls") or [], case["scorer"], reply_text=text)
            else:
                score, notes, failed = scorers.score_reply(text, case["scorer"])
            tokens += int(resp.get("eval_count") or 0)
            ns += int(resp.get("eval_duration") or 0)
            ptokens += int(resp.get("prompt_eval_count") or 0)
            pns += int(resp.get("prompt_eval_duration") or 0)
        except ollama.CancelledError:
            raise
        except (ollama.OllamaError, ValueError, re.error) as exc:
            score, notes, failed = 0.0, [_("why.error", err=str(exc)[:160])], True
        by_task.setdefault(case["task"], []).append(
            {"id": case["id"], "score": score, "notes": notes, "failed": failed, "weight": case["weight"],
             "seconds": time.monotonic() - started})
    tasks = {t: scorers.summarize(rs) for t, rs in by_task.items()}
    return {"tasks": tasks, "cases_hash": ctx["hash"],
            "eval_tokens_per_s": round(tokens / (ns / 1e9), 1) if ns else None,
            "prompt_tokens_per_s": round(ptokens / (pns / 1e9), 1) if pns else None}


_plugins = {}


def plugin_module(suite):
    path = suite["module"]
    if path not in _plugins:
        spec = importlib.util.spec_from_file_location(f"modelwatch_plugin_{suite['type']}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not callable(getattr(mod, "run", None)):
            raise ConfigError(f"{path}: a plugin needs a run(model, suite, api, ctx) function")
        _plugins[path] = mod
    return _plugins[path]


class _PluginAPI:
    """Dynamic proxy across mw submodules so monkeypatches in tests take effect live."""

    def __getattr__(self, name):
        for mod in (docker_env, ollama, scorers, sys.modules[__name__], state, config, net):
            if hasattr(mod, name):
                return getattr(mod, name)
        raise AttributeError(name)


def plugin_api():
    """The ``api`` object handed to plugins (see docs/integration.md for the stable part)."""
    return _PluginAPI()


def prepare_suite(suite, incumbent):
    """Once per run: case counts and hash (dry run for http/exec, file for cases, prepare() for plugins)."""
    kind = suite["type"]
    try:
        if kind in ("http", "exec"):
            if not supports_dry(suite):
                blob = json.dumps({k: v for k, v in suite.items() if not k.startswith("_")}, sort_keys=True,
                                  default=str)
                return {"hash": hashlib.sha256(blob.encode()).hexdigest()[:16], "counts": {"_": _("cases.no_dry")}}
            data = (run_http_suite if kind == "http" else run_exec_suite)(suite, incumbent, dry=True)
            counts = ({t: v.get("n", 0) for t, v in data["tasks"].items()} if "tasks" in data
                      else {"_": data.get("skipped") or data.get("error")})
            return {"hash": data.get("cases_hash"), "counts": counts}
        if kind == "cases":
            ctx = prepare_cases_suite(suite)
            if "error" in ctx:
                return dict(ctx, hash=None, counts={"_": ctx["error"]})
            return ctx
        mod = plugin_module(suite)
        ctx = mod.prepare(suite, plugin_api()) if callable(getattr(mod, "prepare", None)) else {}
        ctx = ctx or {}
        ctx.setdefault("hash", None)
        ctx.setdefault("counts", {"_": ctx.get("skipped") or ctx.get("error") or "—"})
        return ctx
    except Exception as exc:  # a broken plugin or config must not stop the run
        return {"error": _("suite.crashed", suite=suite["label"], err=exc), "hash": None,
                "counts": {"_": str(exc)[:200]}}


def run_suite(suite, model, ctx):
    kind = suite["type"]
    ctx = ctx or {}
    try:
        if kind == "http":
            return run_http_suite(suite, model)
        if kind == "exec":
            return run_exec_suite(suite, model)
        if ctx.get("skipped"):
            return {"skipped": ctx["skipped"]}
        if ctx.get("error"):
            return {"error": ctx["error"]}
        if kind == "cases":
            return run_cases_suite(suite, model, ctx)
        out = plugin_module(suite).run(model, suite, plugin_api(), ctx)
        return normalize_result(out) if isinstance(out, dict) and "tasks" in out else out
    except Exception as exc:
        return {"error": _("suite.crashed", suite=suite["label"], err=f"{type(exc).__name__}: {exc}")}
