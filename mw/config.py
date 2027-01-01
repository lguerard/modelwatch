"""Configuration schema, validation, i18n messages, and scheduling."""

import json
import os
import re
from datetime import timedelta

from .yaml_parser import ConfigError, load_data_file

VERSION = os.environ.get("MODELWATCH_VERSION", "dev")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 1024 ** 3
USER_AGENT = "modelwatch (+https://github.com/lguerard/modelwatch)"
STATE_VERSION = 4

# Followed even when ollama.com discovery fails: general text + image models,
# or families that recently were. A family missing from the registry is
# simply skipped.
DEFAULT_FAMILIES = [
    "gemma5", "gemma4", "qwen4", "qwen4-vl", "qwen3.8", "qwen3.8-flash-next",
    "qwen3.6", "qwen3.5", "qwen3-vl",
    "bonsai-2", "molmo3", "nemotron-3.5-bolt", "glm-5.3-flash",
    "mistral-5-nano", "mistral-small3.2", "ministral-3", "lfm3", "lfm2.5",
    "mimo-v2.6", "muse-glimmer-1.5", "inkling-2-mini", "nemotron-3.5-lightning",
    "llama4", "phi4-multimodal",
    "glm-4.5v", "glm-4.1v", "internvl3.5", "kimi-vl", "deepseek-vl2",
    "minicpm-v4.5", "granite3.3-vision", "aya-vision", "pixtral",
    "gemma3", "gemma3-qat", "qwen2.5vl", "mistral-small3.1",
    "minicpm-v", "internvl3", "glm4v", "nemotron-nano-vl", "olmocr",
]

DEFAULTS = {
    "schedule": "1 04:00",
    "port": 8097,
    "state_file": "/data/state.json",
    "state_retention_days": 180,
    "secret": "",
    "run_on_start": False,
    "current_model": "",
    "max_cases": 12,
    "ollama": {
        "url": "http://ollama:11434",
        "num_ctx": 8192,
        "think": False,
        "embed_models": ["nomic-embed-text"],
        "gpu_memory": {"mode": "auto", "container": None, "devices": None},
        "speed_prompt": "Describe, step by step and in one paragraph, how to make pancake batter.",
    },
    "idle": {"retry_minutes": 15, "max_hours": 3, "probes": []},
    "discovery": {
        "families": DEFAULT_FAMILIES,
        "search_pages": None,          # None = derived from required_capabilities
        "site": "https://ollama.com",
        "registry": "https://registry.ollama.ai",
        "hf_registry": "https://hf.co",
        "search_page_count": 4,        # pages read per ollama.com list
        "min_pulls": 2000,
        "concurrency": 6,
        # GGUF repositories on Hugging Face, most downloaded first (0 = off).
        "hf_search": 60,
        "hf_api": "https://huggingface.co",
        "hf_min_downloads": 1000,
        "hf_authors": ["unsloth", "ggml-org", "bartowski", "lmstudio-community"],
        "hf_token": "",
        # In order of preference; highest-precision quantization that fits is used.
        "hf_quants": ["Q8_0", "UD-Q6_K_XL", "Q6_K", "UD-Q5_K_XL", "Q5_K_M", "Q5_K_S",
                      "Q4_K_M", "UD-Q4_K_XL", "Q4_K_L", "Q4_K_S", "IQ4_NL", "IQ4_XS", "Q4_0",
                      "UD-Q3_K_XL", "Q3_K_L", "Q3_K_M", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "UD-Q2_K_XL",
                      "UD-Q2_K_L", "Q2_K_L", "Q2_K", "UD-IQ2_M", "IQ2_M", "TQ2_0", "TQ1_0"],
        "extra_models": [],
        "vram_budget_gb": 9.5,
        "max_download_gb": 12,
        # RAM a mixture of experts (35b-a3b, 16x17b...) may spill into when it
        # does not fit the VRAM budget; 0 = never.
        "offload_ram_gb": 0,
        "ram_reserve_gb": 4.0,
        "max_candidates": 20,
        "per_family": 3,               # biggest fitting sizes tried per family
        "required_capabilities": ["completion", "vision"],
        "size_tags": ["1.5b", "1.7b", "2b", "e2b", "2.5b", "3b", "3.8b", "4b", "e4b", "5b", "6b", "7b", "8b",
                      "8b-a1b", "9b", "10b", "11b", "12b", "13b", "14b", "15b", "16b", "20b", "22b", "24b",
                      "26b", "26b-a4b", "27b", "30b", "30b-a3b", "31b", "32b", "35b-a3b"],
        "tag_suffixes": ["", "-it-qat", "-qat", "-instruct", "-it-q4_K_M", "-q4_K_M"],
    },
    "suites": [],
    "decision": {"min_improvement": 5, "max_regression": 3, "min_speed_ratio": 0.6,
                 "min_prompt_speed_ratio": 0.0, "max_avg_seconds": 0.0,
                 "confirm_close": False, "confirm_margin": 3.0, "require_full_gpu": True},
    "adopt": {"targets": [], "rollback_days": 7, "health_timeout": 180, "settle_seconds": 10,
              "rollback_on_failure": True},
    "notify": {"on_failure": False,
               "ntfy": {"url": "https://ntfy.sh", "topic": "", "token": ""},
               "webhook": {"url": "", "headers": {}, "format": "json"}},
    "ui": {"password": "", "language": "en", "public_url": "http://localhost:8097"},
}

# MODELWATCH_<NAME> -> config path. An empty variable is ignored.
ENV_OVERRIDES = [
    ("SCHEDULE", ("schedule",), str), ("PORT", ("port",), int), ("STATE_FILE", ("state_file",), str),
    ("STATE_RETENTION_DAYS", ("state_retention_days",), float),
    ("SECRET", ("secret",), str), ("RUN_ON_START", ("run_on_start",), bool),
    ("CURRENT_MODEL", ("current_model",), str), ("MAX_CASES", ("max_cases",), int),
    ("OLLAMA_URL", ("ollama", "url"), str), ("NUM_CTX", ("ollama", "num_ctx"), int),
    ("THINK", ("ollama", "think"), str), ("EMBED_MODELS", ("ollama", "embed_models"), list),
    ("IDLE_RETRY_MIN", ("idle", "retry_minutes"), float), ("IDLE_MAX_HOURS", ("idle", "max_hours"), float),
    ("FAMILIES", ("discovery", "families"), list), ("EXTRA_MODELS", ("discovery", "extra_models"), list),
    ("MIN_PULLS", ("discovery", "min_pulls"), float), ("DISCOVERY_CONCURRENCY", ("discovery", "concurrency"), int),
    ("VRAM_BUDGET_GB", ("discovery", "vram_budget_gb"), float),
    ("MAX_DOWNLOAD_GB", ("discovery", "max_download_gb"), float),
    ("OFFLOAD_RAM_GB", ("discovery", "offload_ram_gb"), float),
    ("RAM_RESERVE_GB", ("discovery", "ram_reserve_gb"), float),
    ("MAX_CANDIDATES", ("discovery", "max_candidates"), int),
    ("PER_FAMILY", ("discovery", "per_family"), int),
    ("REQUIRED_CAPABILITIES", ("discovery", "required_capabilities"), list),
    ("OLLAMA_SITE", ("discovery", "site"), str), ("REGISTRY", ("discovery", "registry"), str),
    ("HF_REGISTRY", ("discovery", "hf_registry"), str),
    ("HF_SEARCH", ("discovery", "hf_search"), int), ("HF_AUTHORS", ("discovery", "hf_authors"), list),
    ("HF_TOKEN", ("discovery", "hf_token"), str),
    ("MIN_IMPROVEMENT", ("decision", "min_improvement"), float),
    ("MAX_REGRESSION", ("decision", "max_regression"), float),
    ("MIN_SPEED_RATIO", ("decision", "min_speed_ratio"), float),
    ("MIN_PROMPT_SPEED_RATIO", ("decision", "min_prompt_speed_ratio"), float),
    ("MAX_AVG_SECONDS", ("decision", "max_avg_seconds"), float),
    ("CONFIRM_CLOSE", ("decision", "confirm_close"), bool),
    ("CONFIRM_MARGIN", ("decision", "confirm_margin"), float),
    ("REQUIRE_FULL_GPU", ("decision", "require_full_gpu"), bool),
    ("ROLLBACK_ON_FAILURE", ("adopt", "rollback_on_failure"), bool),
    ("NOTIFY_ON_FAILURE", ("notify", "on_failure"), bool),
    ("NTFY_URL", ("notify", "ntfy", "url"), str), ("NTFY_TOPIC", ("notify", "ntfy", "topic"), str),
    ("NTFY_TOKEN", ("notify", "ntfy", "token"), str), ("WEBHOOK_URL", ("notify", "webhook", "url"), str),
    ("WEBHOOK_FORMAT", ("notify", "webhook", "format"), str),
    ("UI_PASSWORD", ("ui", "password"), str), ("LANG", ("ui", "language"), str),
    ("PUBLIC_URL", ("ui", "public_url"), str),
]
CONFIG_CANDIDATES = ["/config/modelwatch.yml", "/config/modelwatch.yaml", "/config/modelwatch.json"]
SUITE_TYPES = ("http", "exec", "cases")
_ENV_REF = re.compile(r"\$\$|\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?-)([^}]*))?\}")
_BUSY_KEYS = {"exit_code", "status", "number_above", "matches", "json_field", "equals"}
_SECRET_KEY = re.compile(r"auth|token|secret|key|pass|cookie", re.I)


def expand_env(value, environ=None, missing=None):
    """${VAR}, ${VAR:-default} (unset or empty), ${VAR-default} (unset), $$ = $."""
    environ = os.environ if environ is None else environ
    if isinstance(value, dict):
        return {k: expand_env(v, environ, missing) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v, environ, missing) for v in value]
    if not isinstance(value, str):
        return value

    def repl(m):
        if m[0] == "$$":
            return "$"
        name, op, default = m[1], m[2], m[3]
        val = environ.get(name)
        if op == ":-" and not val:
            return default
        if op == "-" and val is None:
            return default
        if val is None:
            if missing is not None:
                missing.add(name)
            return ""
        return val
    return _ENV_REF.sub(repl, value)


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def _to_bool(text):
    if isinstance(text, bool):
        return text
    return str(text).strip().lower() in ("1", "true", "yes", "on", "y")


def _known(section, value, defaults, where, warnings):
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: expected a mapping")
    for k in value:
        if k not in defaults and not k.startswith("_"):
            warnings.append(f"{where}.{k}: unknown setting, ignored")


def _number(cfg, path, kind=float, minimum=None):
    node = cfg
    for p in path[:-1]:
        node = node[p]
    try:
        node[path[-1]] = kind(node[path[-1]])
    except (TypeError, ValueError):
        raise ConfigError(f"{'.'.join(path)}: expected a number, got {node[path[-1]]!r}") from None
    if minimum is not None and node[path[-1]] < minimum:
        raise ConfigError(f"{'.'.join(path)}: must be at least {minimum}")


def _str_list(value, where):
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, list) or not all(isinstance(v, (str, int, float)) for v in value):
        raise ConfigError(f"{where}: expected a list of strings")
    return [str(v) for v in value]


def _check_selector(sel, where):
    if isinstance(sel, str) and sel:
        return {"name": sel}
    if isinstance(sel, dict) and any(sel.get(k) for k in ("name", "project", "service", "labels")):
        if sel.get("labels") is not None and not isinstance(sel["labels"], dict):
            raise ConfigError(f"{where}.labels: expected a mapping")
        return sel
    raise ConfigError(f"{where}: expected a container name, or {{project, service}} / {{labels}}")


def _check_command(cmd, where):
    if isinstance(cmd, str):
        raise ConfigError(f"{where}: expected a list (one item per argument), not a string")
    if not isinstance(cmd, list) or not cmd:
        raise ConfigError(f"{where}: expected a non-empty list")
    return [str(c) for c in cmd]


# --- schedule -------------------------------------------------------------------------

DAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6,
        "lun": 0, "mar": 1, "mer": 2, "jeu": 3, "ven": 4, "sam": 5, "dim": 6}
EVERY = re.compile(r"(?:every\s+|toutes\s+les\s+)?(\d{1,2})\s*h", re.I)


def parse_schedule(spec):
    """Schedule -> sorted [(kind, value, hour, minute)], local time.

    Comma-separated items:
      04:00        every day at 04:00                 ("day", None, 4, 0)
      sun 04:00    every Sunday (mon..sun, lun..dim)  ("dow", 6, 4, 0)
      1 04:00      the 1st of every month (1 to 31)   ("dom", 1, 4, 0)
      every 6h     every 6 hours from 04:00 (1, 2, 3, 4, 6, 8 or 12)
    A missing day of month (31 in April) is skipped.
    """
    slots = []
    for part in (spec or "").split(","):
        part = part.strip().lower()
        m = EVERY.fullmatch(part)
        if m:
            n = int(m[1])
            if n not in (1, 2, 3, 4, 6, 8, 12):
                raise ValueError(f"schedule: every {n}h does not divide a day (1, 2, 3, 4, 6, 8 or 12)")
            slots += [("day", None, (4 + k * n) % 24, 0) for k in range(24 // n)]
            continue
        m = re.fullmatch(r"(?:([a-z]{3})\s+|(\d{1,2})\s+)?(\d{1,2}):(\d{2})", part)
        if not m or int(m[3]) > 23 or int(m[4]) > 59:
            raise ValueError(f"schedule: invalid item {part!r} (HH:MM, 'sun HH:MM', '1 HH:MM' or 'every 6h')")
        h, mi = int(m[3]), int(m[4])
        if m[2]:
            if not 1 <= int(m[2]) <= 31:
                raise ValueError(f"schedule: invalid day of month {m[2]}")
            slots.append(("dom", int(m[2]), h, mi))
        elif m[1]:
            if m[1] not in DAYS:
                raise ValueError(f"schedule: unknown day {m[1]!r}")
            slots.append(("dow", DAYS[m[1]], h, mi))
        else:
            slots.append(("day", None, h, mi))
    if not slots:
        raise ValueError("schedule: empty")
    return sorted(set(slots), key=lambda s: (s[2], s[3], s[0], s[1] or 0))


def next_run_after(slots, now):
    """Next slot strictly after ``now`` (a local datetime), or None."""
    base = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for day in range(0, 63):
        date = base + timedelta(days=day)
        for kind, value, h, m in sorted(slots, key=lambda s: (s[2], s[3])):
            if kind == "dow" and date.weekday() != value:
                continue
            if kind == "dom" and date.day != value:
                continue
            at = date.replace(hour=h, minute=m)
            if at > now:
                return at
    return None


def _check_think(val, where="ollama.think"):
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("low", "medium", "high"):
            return low
        if low in ("1", "true", "yes", "on", "y", "0", "false", "no", "off", "n"):
            return low in ("1", "true", "yes", "on", "y")
    raise ConfigError(f"{where}: expected boolean or low/medium/high")


def validate_config(cfg, base_dir):
    """Coerce and check ``cfg`` in place; returns the warnings."""
    w = []
    _known("", cfg, DEFAULTS, "config", w)
    for sec in ("ollama", "idle", "discovery", "decision", "adopt", "notify", "ui"):
        _known(sec, cfg[sec], DEFAULTS[sec], sec, w)
    for sub in ("ntfy", "webhook"):
        _known(sub, cfg["notify"][sub], DEFAULTS["notify"][sub], f"notify.{sub}", w)
    try:
        parse_schedule(str(cfg["schedule"]))
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    cfg["schedule"] = str(cfg["schedule"])
    for path, kind, minimum in [(("port",), int, 1), (("max_cases",), int, 1),
                                (("state_retention_days",), float, 0), (("ollama", "num_ctx"), int, 256),
                                (("idle", "retry_minutes"), float, 0), (("idle", "max_hours"), float, 0),
                                (("discovery", "min_pulls"), float, 0), (("discovery", "concurrency"), int, 1),
                                (("discovery", "search_page_count"), int, 1), (("discovery", "hf_search"), int, 0),
                                (("discovery", "hf_min_downloads"), float, 0), (("discovery", "vram_budget_gb"), float, 0),
                                (("discovery", "max_download_gb"), float, 0),
                                (("discovery", "offload_ram_gb"), float, 0),
                                (("discovery", "ram_reserve_gb"), float, 0),
                                (("discovery", "max_candidates"), int, 0), (("discovery", "per_family"), int, 1),
                                (("decision", "min_improvement"), float, None),
                                (("decision", "max_regression"), float, 0),
                                (("decision", "min_speed_ratio"), float, 0),
                                (("decision", "min_prompt_speed_ratio"), float, 0),
                                (("decision", "max_avg_seconds"), float, 0),
                                (("decision", "confirm_margin"), float, 0),
                                (("adopt", "rollback_days"), float, 0), (("adopt", "health_timeout"), float, 1),
                                (("adopt", "settle_seconds"), float, 0)]:
        _number(cfg, path, kind, minimum)
    for path in (("run_on_start",), ("decision", "require_full_gpu"), ("decision", "confirm_close"),
                 ("adopt", "rollback_on_failure"), ("notify", "on_failure")):
        node = cfg
        for p in path[:-1]:
            node = node[p]
        node[path[-1]] = _to_bool(node[path[-1]])
    for key in ("secret", "current_model", "state_file"):
        cfg[key] = str(cfg[key] or "")
    ol = cfg["ollama"]
    ol["url"] = str(ol["url"]).rstrip("/")
    ol["think"] = _check_think(ol.get("think", False), "ollama.think")
    ol["embed_models"] = _str_list(ol["embed_models"], "ollama.embed_models")
    gm = ol["gpu_memory"]
    if isinstance(gm, str):
        gm = ol["gpu_memory"] = {"mode": gm}
    if not isinstance(gm, dict) or gm.get("mode", "auto") not in ("auto", "docker", "local", "none"):
        raise ConfigError("ollama.gpu_memory.mode: auto, docker, local or none")
    gm.setdefault("mode", "auto")
    if gm["mode"] == "docker" or gm.get("container") is not None:
        gm["container"] = _check_selector(gm.get("container"), "ollama.gpu_memory.container")
    dev = gm.get("devices")
    if dev is not None:
        if isinstance(dev, str):
            s = dev.strip().lower()
            if s == "all":
                gm["devices"] = "all"
            elif "," in s:
                parts = [p.strip() for p in s.split(",") if p.strip()]
                if not parts or not all(p.isdigit() for p in parts):
                    raise ConfigError("ollama.gpu_memory.devices: expected 'all', integer, or list of integers")
                gm["devices"] = [int(p) for p in parts]
            elif s.isdigit():
                gm["devices"] = int(s)
            else:
                raise ConfigError("ollama.gpu_memory.devices: expected 'all', integer, or list of integers")
        elif isinstance(dev, bool):
            raise ConfigError("ollama.gpu_memory.devices: expected 'all', integer, or list of integers")
        elif isinstance(dev, int):
            if dev < 0:
                raise ConfigError("ollama.gpu_memory.devices: must be >= 0")
        elif isinstance(dev, list):
            if not dev or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in dev):
                raise ConfigError("ollama.gpu_memory.devices: expected non-empty list of non-negative integers")
        else:
            raise ConfigError("ollama.gpu_memory.devices: expected 'all', integer, or list of integers")
    d = cfg["discovery"]
    d["hf_token"] = str(d.get("hf_token") or "")
    for key in ("families", "extra_models", "required_capabilities", "size_tags", "tag_suffixes", "hf_quants", "hf_authors"):
        d[key] = _str_list(d[key], f"discovery.{key}") if key != "tag_suffixes" else [
            str(x) for x in (d[key] or [""])]
    for key in ("site", "registry", "hf_registry", "hf_api"):
        d[key] = str(d[key]).rstrip("/")
    if d["search_pages"] is None:
        req = set(d["required_capabilities"])
        cat = ("vision" if "vision" in req else
               "tools" if "tools" in req else
               "thinking" if "thinking" in req else None)
        q = f"c={cat}&" if cat else ""
        d["search_pages"] = [f"{d['site']}/search?{q}o=newest", f"{d['site']}/search?{q}o=popular"]
    d["search_pages"] = _str_list(d["search_pages"], "discovery.search_pages")
    # idle probes
    probes = cfg["idle"]["probes"] or []
    if not isinstance(probes, list):
        raise ConfigError("idle.probes: expected a list")
    for i, p in enumerate(probes):
        where = f"idle.probes[{i}]"
        if not isinstance(p, dict) or p.get("type") not in ("exec", "http"):
            raise ConfigError(f"{where}: expected a mapping with type exec or http")
        p.setdefault("name", f"probe-{i + 1}")
        if p["type"] == "exec":
            p["container"] = _check_selector(p.get("container"), f"{where}.container")
            if not p.get("processes"):
                p["command"] = _check_command(p.get("command"), f"{where}.command")
        elif not p.get("url"):
            raise ConfigError(f"{where}.url: required")
        bw = p.get("busy_when")
        if bw is not None:
            if not isinstance(bw, dict):
                raise ConfigError(f"{where}.busy_when: expected a mapping")
            unknown = set(bw) - _BUSY_KEYS
            if unknown:
                raise ConfigError(f"{where}.busy_when: unknown key(s) {', '.join(sorted(unknown))}")
            if not any(k in bw for k in _BUSY_KEYS - {"equals"}):
                raise ConfigError(f"{where}.busy_when: expected a condition (exit_code, status, number_above, matches or json_field)")
            if "equals" in bw and "json_field" not in bw:
                raise ConfigError(f"{where}.busy_when.equals: requires json_field")
    cfg["idle"]["probes"] = probes
    # suites
    suites = cfg["suites"] or []
    if not isinstance(suites, list):
        raise ConfigError("suites: expected a list")
    names = set()
    for i, s in enumerate(suites):
        where = f"suites[{i}]"
        if not isinstance(s, dict) or not s.get("name") or not s.get("type"):
            raise ConfigError(f"{where}: needs at least a name and a type")
        s["name"] = str(s["name"])
        if "/" in s["name"] or s["name"] in names:
            raise ConfigError(f"{where}.name: must be unique and contain no '/'")
        names.add(s["name"])
        where = f"suite {s['name']}"
        s.setdefault("label", s["name"])
        try:
            s["weight"] = float(s.get("weight", 1))
        except (TypeError, ValueError):
            raise ConfigError(f"{where}.weight: expected a number") from None
        if s["weight"] < 0:
            raise ConfigError(f"{where}.weight: must be >= 0")
        if s.get("max_cases") is not None:
            s["max_cases"] = int(s["max_cases"])
        if s.get("timeout") is not None:
            s["timeout"] = float(s["timeout"])
        if s["type"] == "http":
            if not s.get("url"):
                raise ConfigError(f"{where}.url: required")
            if s.get("headers") is not None and not isinstance(s["headers"], dict):
                raise ConfigError(f"{where}.headers: expected a mapping")
        elif s["type"] == "exec":
            s["container"] = _check_selector(s.get("container"), f"{where}.container")
            s["command"] = _check_command(s.get("command"), f"{where}.command")
            if s.get("dry_args") is not None:
                s["dry_args"] = _check_command(s["dry_args"], f"{where}.dry_args")
            if s.get("env") is not None and not isinstance(s["env"], dict):
                raise ConfigError(f"{where}.env: expected a mapping")
        elif s["type"] == "cases":
            if not s.get("cases") and not s.get("file"):
                raise ConfigError(f"{where}: needs cases (inline) or file")
            if s.get("file") and not os.path.isabs(s["file"]):
                s["file"] = os.path.join(base_dir, s["file"])
            s["_dir"] = os.path.dirname(s["file"]) if s.get("file") else base_dir
        else:
            path = s.get("module") or os.path.join(HERE, "plugins", f"{s['type']}.py")
            if not os.path.isabs(path):
                path = os.path.join(base_dir, path)
            if not re.fullmatch(r"[A-Za-z0-9_]+", str(s["type"])) or not os.path.exists(path):
                raise ConfigError(f"{where}.type: {s['type']!r} is neither http, exec, cases nor a plugin "
                                  f"(no {path})")
            s["module"] = path
        for rule in s.get("skip_when") or []:
            if not isinstance(rule, dict) or not rule.get("matches"):
                raise ConfigError(f"{where}.skip_when: a list of {{matches, reason}}")
    if not suites:
        w.append("suites: none configured -- candidates can never beat the current model")
    cfg["suites"] = suites
    # adopt
    ad = cfg["adopt"]
    targets = ad["targets"] or []
    if not isinstance(targets, list):
        raise ConfigError("adopt.targets: expected a list")
    tnames = set()
    for i, t in enumerate(targets):
        where = f"adopt.targets[{i}]"
        if not isinstance(t, dict) or not t.get("env_file") or not t.get("keys"):
            raise ConfigError(f"{where}: needs env_file and keys")
        t.setdefault("name", os.path.basename(os.path.dirname(t["env_file"])) or f"target-{i + 1}")
        t["name"] = str(t["name"])
        if t["name"] in tnames:
            raise ConfigError(f"{where}.name: must be unique")
        tnames.add(t["name"])
        if not os.path.isabs(t["env_file"]):
            t["env_file"] = os.path.join(base_dir, t["env_file"])
        t["keys"] = _str_list(t["keys"], f"{where}.keys")
        t["services"] = [_check_selector(sel, f"{where}.services[{j}]") for j, sel in enumerate(t.get("services") or [])]
        health = t.get("health")
        if health is not None and (not isinstance(health, dict) or not health.get("url")):
            raise ConfigError(f"{where}.health: expected {{url, status, timeout}}")
    ad["targets"] = targets
    # notify / ui
    n = cfg["notify"]
    n["ntfy"]["url"] = str(n["ntfy"]["url"] or "https://ntfy.sh").rstrip("/")
    for k in ("topic", "token"):
        n["ntfy"][k] = str(n["ntfy"][k] or "")
    n["webhook"]["url"] = str(n["webhook"]["url"] or "")
    if not isinstance(n["webhook"].get("headers") or {}, dict):
        raise ConfigError("notify.webhook.headers: expected a mapping")
    fmt_w = str(n["webhook"].get("format") or "json").lower()
    if fmt_w not in ("json", "discord", "slack", "gotify"):
        raise ConfigError("notify.webhook.format: expected json, discord, slack or gotify")
    n["webhook"]["format"] = fmt_w
    ui = cfg["ui"]
    ui["language"] = str(ui["language"] or "en").lower()[:2]
    if ui["language"] not in ("en", "fr"):
        w.append(f"ui.language: {ui['language']!r} unknown, using en")
        ui["language"] = "en"
    ui["public_url"] = str(ui["public_url"] or "").rstrip("/")
    ui["password"] = str(ui["password"] or "")
    return w


def build_config(raw=None, environ=None, path=None):
    """Defaults <- file content (``raw``, ${ENV} expanded) <- MODELWATCH_* variables."""
    environ = os.environ if environ is None else environ
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError("the configuration must be a mapping at the top level")
    missing = set()
    raw = expand_env(raw, environ, missing)
    cfg = _merge(json.loads(json.dumps(DEFAULTS)), raw)
    for name, keys, kind in ENV_OVERRIDES:
        val = environ.get("MODELWATCH_" + name, "").strip()
        if not val:
            continue
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = _to_bool(val) if kind is bool else _str_list(val, name) if kind is list else val
    base_dir = os.path.dirname(os.path.abspath(path)) if path else os.getcwd()
    warnings = validate_config(cfg, base_dir)
    warnings += [f"${{{m}}} is not set: replaced by an empty string" for m in sorted(missing)]
    cfg["_path"], cfg["_dir"], cfg["_warnings"] = path, base_dir, warnings
    return cfg


def load_config(path=None, environ=None):
    environ = os.environ if environ is None else environ
    path = path or environ.get("MODELWATCH_CONFIG", "").strip() or None
    if path is None:
        path = next((p for p in CONFIG_CANDIDATES if os.path.exists(p)), None)
    raw = {}
    if path:
        try:
            raw = load_data_file(path) or {}
        except OSError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
    return build_config(raw, environ, path)


CFG = {}
_configure_hooks = []


def on_configure(fn):
    _configure_hooks.append(fn)
    return fn


def configure(cfg):
    CFG.clear()
    CFG.update(cfg)
    for fn in _configure_hooks:
        fn()
    return CFG


def lang():
    return CFG["ui"]["language"]


def adopt_enabled():
    return bool(CFG["adopt"]["targets"])


def suite_list():
    return CFG["suites"]


def suite_label(name):
    return next((s.get("label") or name for s in suite_list() if s["name"] == name), name)


def _redact_secrets(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if v and _SECRET_KEY.search(str(k)):
                node[k] = "***"
            elif isinstance(v, (dict, list)):
                _redact_secrets(v)
    elif isinstance(node, list):
        for item in node:
            _redact_secrets(item)


MESSAGES = {
    # key: (English, French)
    "rec.title": ("Model recommended: {model}", "Modèle recommandé : {model}"),
    "rec.line": ("{model} beats {inc}: {total} vs {inc_total} ({delta}).",
                 "{model} fait mieux que {inc} : {total} contre {inc_total} ({delta})."),
    "rec.speed": ("Speed {tps} tok/s ({inc}: {inc_tps}) · VRAM {vram} GB · {gpu} % on GPU",
                  "Vitesse {tps} tok/s ({inc} : {inc_tps}) · VRAM {vram} Go · {gpu} % sur le GPU"),
    "rec.adopt": ("Adopt switches {targets} to it.", "Adopter le met en place pour {targets}."),
    "rec.manual": ("Switch your apps to it yourself, then update current_model.",
                   "Passe tes applications dessus toi-même, puis mets à jour current_model."),
    "attn.title": ("modelwatch: needs a look", "Veille des modèles : à vérifier"),
    "attn.diverge": ("Different models: {detail}", "Modèles différents : {detail}"),
    "attn.all_failed": ("Every suite failed for {model}.", "Toutes les évaluations ont échoué pour {model}."),
    "attn.site_empty": ("ollama.com search pages returned no recognized models (page markup may have changed).",
                        "Les pages de recherche ollama.com n'ont retourné aucun modèle reconnu (le HTML a peut-être changé ?)."),
    "btn.adopt": ("Adopt", "Adopter"), "btn.details": ("Details", "Détails"),
    "btn.ignore": ("Ignore", "Ignorer"), "btn.rollback": ("Revert", "Revenir"),
    "adopted.title": ("Model switched to {model} ✅", "Modèle adopté : {model} ✅"),
    "adopted.body": ("{targets} now use {model} (before: {old}). The old model stays downloaded: "
                     "nothing is deleted automatically.",
                     "{targets} utilisent maintenant {model} (avant : {old}). L'ancien modèle reste "
                     "téléchargé : rien n'est supprimé automatiquement."),
    "reverted.title": ("Back to {model} ✅", "Retour à {model} ✅"),
    "reverted.body": ("{old} stays ignored from now on.", "{old} est désormais ignoré."),
    "failed.title": ("Model switch to {model} failed ❌", "Échec du passage à {model} ❌"),
    "link.invalid": ("invalid, expired or already used link", "lien invalide, expiré ou déjà utilisé"),
    "link.stale": ("model has changed since this notification", "le modèle a changé depuis cette notification"),
    "link.adopt": ("switching to {model}…", "passage à {model} lancé…"),
    "link.rollback": ("going back to {model}…", "retour à {model} lancé…"),
    "link.ignored": ("{model}: ignored", "{model} : ignoré"),
    "api.header": ("missing X-Modelwatch header", "en-tête X-Modelwatch manquant"),
    "api.busy": ("a run or an adoption is already in progress", "un passage ou une adoption est déjà en cours"),
    "api.not_running": ("no run in progress", "aucun passage en cours"),
    "api.bad_model": ("invalid model reference", "référence de modèle invalide"),
    "api.unknown": ("unknown action", "action inconnue"),
    "api.no_rollback": ("nothing to go back to", "rien à annuler"),
    "api.no_adopt": ("no adopt target is configured", "aucune cible d'adoption n'est configurée"),
    "api.bad_schedule": ("Invalid schedule. Examples: 1 04:00 · sun 04:00 · 04:00 · every 6h.",
                         "Fréquence invalide. Exemples : 1 04:00 · dim 04:00 · 04:00 · every 6h."),
    "http.password": ("password required", "mot de passe requis"),
    "why.no_completion": ("not a text generation model", "pas un modèle de génération de texte"),
    "why.no_vision": ("does not read images", "ne lit pas les images"),
    "why.missing_caps": ("missing capabilities: {caps}", "capacités manquantes : {caps}"),
    "why.offload": ("only {pct} % on the GPU ({on} GB of {size} GB{free})",
                    "{pct} % sur le GPU seulement ({on} Go sur {size} Go{free})"),
    "why.offload_free": (", {free} GB free before loading", ", {free} Go libres avant chargement"),
    "why.vram": ("{vram} GB of VRAM, budget {budget} GB", "{vram} Go de VRAM, budget {budget} Go"),
    "why.ram_offload": ("RAM spill {ram} GB exceeds available RAM limit {limit} GB",
                        "débordement RAM {ram} Go supérieur à la limite disponible {limit} Go"),
    "why.error": ("error: {err}", "erreur : {err}"),
    "why.no_common": ("no task evaluated on both it and the current model",
                      "aucune tâche évaluée à la fois sur lui et sur le modèle en place"),
    "why.failed_tasks": ("failed on {tasks}", "échec sur {tasks}"),
    "why.gain": ("gain {delta} pts, needs {min}", "gain {delta} pts, il en faut {min}"),
    "why.regress": ("drops on {tasks}", "recule sur {tasks}"),
    "why.slow": ("too slow ({tps} tok/s vs {inc})", "trop lent ({tps} tok/s contre {inc})"),
    "why.slow_prompt": ("too slow on prompts ({tps} tok/s vs {inc})", "trop lent sur le prompt ({tps} tok/s contre {inc})"),
    "why.slow_latency": ("too slow on {tasks} ({sec} s > {max} s)", "trop lent sur {tasks} ({sec} s > {max} s)"),
    "why.ok": ("{delta} pts overall", "{delta} pts au total"),
    "skip.too_big_free": ("too big for the free VRAM (~{gb} GB)", "trop gros pour la VRAM libre (~{gb} Go)"),
    "skip.too_big": ("too big ({gb} GB)", "trop gros ({gb} Go)"),
    "skip.gpu_busy": ("GPU needed by something else, left for the next run",
                      "GPU pris par autre chose, laissé pour le prochain passage"),
    "skip.ignored": ("ignored", "ignoré"),
    "skip.done": ("already evaluated on these cases", "déjà évalué sur ces cas"),
    "skip.ollama": ("needs Ollama {need} or newer (you have {have})",
                    "demande Ollama {need} ou plus récent (vous avez {have})"),
    "attn.ollama": ("Update Ollama to test {models}: they need Ollama {need} or newer (you have {have}).",
                    "Mettez à jour Ollama pour tester {models} : il faut Ollama {need} ou plus récent (vous avez {have})."),
    "skip.no_tag": ("not in the registry", "absent du registre"),
    "skip.no_fit": ("no size under the budget ({gb} GB)", "aucune taille sous le budget ({gb} Go)"),
    "skip.same": ("same model as {other}", "même modèle que {other}"),
    "note.http": ("{url}: HTTP {status}", "{url} : HTTP {status}"),
    "note.no_models": ("{url}: no model recognised (page changed?)", "{url} : aucun modèle reconnu (page changée ?)"),
    "note.pulls": ("{name}: {pulls} pulls, skipped (< {min})", "{name} : {pulls} téléchargements, ignoré (< {min})"),
    "note.not_found": ("{model}: not found in the registry (name or quantization?)",
                       "{model} : introuvable dans le registre (nom ou quantification ?)"),
    "run.ollama_down": ("Ollama unreachable ({url})", "Ollama injoignable ({url})"),
    "run.gpu_busy": ("GPU busy for {hours} h: run skipped", "GPU occupé pendant {hours} h : passage sauté"),
    "run.cancelled": ("cancelled", "annulé"),
    "run.failed_title": ("modelwatch run failed ❌", "Échec du passage modelwatch ❌"),
    "run.dry": ("discovery and case count only (nothing downloaded)",
                "découverte et comptage seulement (aucun téléchargement)"),
    "run.recommended": ("{model} recommended ({delta} pts)", "{model} recommandé ({delta} pts)"),
    "run.no_winner": ("no clearly better candidate", "aucun candidat nettement meilleur"),
    "run.no_candidate": ("no new candidate", "aucun nouveau candidat"),
    "run.no_current": ("no current model: set current_model, or an adopt target whose env file exists",
                       "aucun modèle en place : renseigne current_model, ou une cible d'adoption dont le .env existe"),
    "suite.no_container": ("container {sel} stopped or missing", "conteneur {sel} arrêté ou absent"),
    "suite.unreachable": ("{url} unreachable", "{url} injoignable"),
    "suite.unreadable": ("unreadable result from {suite} (code {code}): {tail}",
                         "résultat illisible de {suite} (code {code}) : {tail}"),
    "suite.crashed": ("{suite} crashed: {err}", "{suite} a planté : {err}"),
    "cases.no_dry": ("count unknown (no dry run configured)", "nombre inconnu (pas de passage à blanc configuré)"),
    "gpu.loaded": ("model loaded in Ollama: {models}", "modèle chargé dans Ollama : {models}"),
    "and": ("and", "et"),
}


def _(key, **kw):
    text = MESSAGES[key][1 if lang() == "fr" else 0]
    return text.format(**kw) if kw else text


def fmt(x, digits=1):
    """74.1, or 74,1 in French."""
    if x is None:
        return "—"
    text = f"{x:.{digits}f}"
    return text.replace(".", ",") if lang() == "fr" else text


def signed(x):
    return ("+" if x >= 0 else "−") + fmt(abs(x))


def schedule_label(spec):
    """Readable schedule, for the interface and the logs."""
    fr = lang() == "fr"
    names = (["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"] if fr else
             ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    try:
        slots = parse_schedule(spec)
    except ValueError:
        return spec
    out = []
    for kind, value, h, m in slots:
        hm = f"{h:02d}:{m:02d}"
        if kind == "dom":
            out.append(f"le {value}{'er' if value == 1 else ''} du mois à {hm}" if fr
                       else f"day {value} of each month at {hm}")
        elif kind == "dow":
            out.append(f"chaque {names[value]} à {hm}" if fr else f"every {names[value]} at {hm}")
        else:
            out.append(f"chaque jour à {hm}" if fr else f"every day at {hm}")
    return ", ".join(out)


configure(build_config({}, environ={}))
