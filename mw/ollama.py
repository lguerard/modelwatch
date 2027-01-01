"""Ollama HTTP client, idle probes, VRAM/fit measurement, and speed checks."""

import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request

from . import docker_env, net
from .config import _BUSY_KEYS, CFG, GIB, _, fmt
from .state import _cancel_event, _progress, _set_phase, load_state, log, update_state


class OllamaError(RuntimeError):
    pass


class CancelledError(RuntimeError):
    pass


def _check_cancelled():
    if _cancel_event.is_set():
        raise CancelledError(_("run.cancelled"))


_NEEDS_OLLAMA = re.compile(r"requires ollama version v?([0-9]+(?:\.[0-9]+)*)", re.I)


def version_tuple(text):
    """"v0.40.13" -> (0, 40, 13); () if unreadable."""
    m = re.search(r"([0-9]+(?:\.[0-9]+)*)", str(text or ""))
    return tuple(int(x) for x in m[1].split(".")) if m else ()


def needs_newer(required, current):
    """True when ``current`` is known and older than ``required``."""
    req, cur = version_tuple(required), version_tuple(current)
    return bool(req and cur and cur < req)


def required_ollama(error):
    """The Ollama version an error says a model needs, else None."""
    m = _NEEDS_OLLAMA.search(str(error or ""))
    return m[1] if m else None


_UNLOADABLE = re.compile(r"unknown (?:model )?architecture|unsupported (?:model )?architecture|"
                         r"not compatible with llama\.cpp|unable to load model", re.I)


def unloadable(error):
    """This Ollama cannot run the file at all: pointless to download it again before an update."""
    return bool(_UNLOADABLE.search(str(error or "")))


def ollama_version():
    try:
        return str(ollama("/api/version", timeout=10).get("version") or "") or None
    except OllamaError:
        return None


def ollama_url():
    return CFG["ollama"]["url"]


def ollama(path, body=None, method=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    status, _h, raw = net.http_req(ollama_url() + path, {"Content-Type": "application/json"} if data else {},
                                   data, method or ("POST" if data else "GET"), timeout)
    if status == 0:
        raise OllamaError(f"Ollama unreachable ({ollama_url()}): {raw.decode(errors='replace')[:120]}")
    try:
        payload = json.loads(raw or b"{}")
    except ValueError:
        payload = {"raw": raw[:300].decode(errors="replace")}
    if status >= 300:
        raise OllamaError(f"Ollama {path}: HTTP {status} {payload.get('error') or payload}")
    return payload


def ollama_up():
    try:
        ollama("/api/version", timeout=10)
        return True
    except OllamaError:
        return False


def norm_digest(digest):
    """Digest without prefix: the registry says "sha256:...", /api/tags does not."""
    return (digest or "").removeprefix("sha256:")


def local_models():
    """{full name: digest} of the models present in Ollama."""
    return {docker_env.full_name(m.get("name") or m.get("model")): norm_digest(m.get("digest"))
            for m in ollama("/api/tags").get("models", [])}


def is_embed_model(name):
    base = docker_env.split_ref(docker_env.full_name(name))[0]
    return "embed" in base or any(base == docker_env.split_ref(docker_env.full_name(e))[0]
                                  for e in CFG["ollama"]["embed_models"])


def pull(model, progress=None):
    """Streamed pull; ``progress(percent)`` along the way."""
    _check_cancelled()
    req = urllib.request.Request(ollama_url() + "/api/pull", method="POST",
                                 data=json.dumps({"model": model, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    last = -1
    try:
        with urllib.request.urlopen(req, timeout=4 * 3600) as resp:
            for raw in resp:
                _check_cancelled()
                try:
                    line = json.loads(raw)
                except ValueError:
                    continue
                if line.get("error"):
                    raise OllamaError(line["error"])
                total, done = line.get("total"), line.get("completed")
                if total and done is not None and progress:
                    pct = int(100 * done / total)
                    if pct // 10 != last // 10:
                        last = pct
                        progress(pct)
                if line.get("status") == "success":
                    return
    except urllib.error.HTTPError as exc:
        raise OllamaError(f"pull {model}: HTTP {exc.code} {exc.read()[:200]!r}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaError(f"pull {model}: {exc}") from exc
    raise OllamaError(f"pull {model}: interrupted")


def unload(model):
    try:
        ollama("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
    except OllamaError:
        pass


def delete_model(model):
    try:
        ollama("/api/delete", {"model": model}, method="DELETE", timeout=120)
        log(f"{model} deleted")
    except OllamaError as exc:
        if "not found" not in str(exc).lower():
            log(f"cannot delete {model}: {exc}")
            return False
    update_state(lambda st: (st.get("pulled") or {}).pop(docker_env.full_name(model), None))
    return True


def mark_pulled(model):
    """Downloaded by modelwatch: deleted once no longer needed, even after a crash."""
    update_state(lambda st: st.setdefault("pulled", {}).__setitem__(docker_env.full_name(model), time.time()))


def models_in_use(state):
    """What must stay: the models your apps use, any model currently evaluated, and a pending recommendation."""
    keep = {docker_env.full_name(m) for keys in docker_env.target_models().values() for m in keys.values() if m}
    keep |= {docker_env.full_name(m) for m in (CFG["current_model"],) if m}
    if _progress.get("active_model"):
        keep.add(docker_env.full_name(_progress["active_model"]))
    rec = state.get("recommendation") or {}
    if rec.get("status") == "pending" and rec.get("model"):
        keep.add(docker_env.full_name(rec["model"]))
    return keep


def cleanup_pulled(only=None):
    """Delete what modelwatch downloaded and no longer needs: left by a run
    that crashed, or a recommendation ignored or replaced since. Never a
    model it did not download itself, never one your apps use."""
    state = load_state()
    pulled = state.get("pulled") or {}
    if not pulled:
        return []
    try:
        installed = local_models()
    except OllamaError:
        return []
    keep, done = models_in_use(state), []
    targets = {docker_env.full_name(m) for m in only} if only is not None else None
    for model in list(pulled):
        if targets is not None and model not in targets:
            continue
        if model in keep:
            continue
        if model not in installed:
            update_state(lambda st, m=model: (st.get("pulled") or {}).pop(m, None))
        elif delete_model(model):
            done.append(model)
    return done


def chat(model, messages, num_predict, schema=None, timeout=600, options=None, think=None, tools=None):
    """One deterministic /api/chat call (temperature 0, configurable thinking)."""
    body = {"model": model, "messages": messages, "stream": False,
            "think": CFG["ollama"]["think"] if think is None else think,
            "options": {"temperature": 0, "num_ctx": CFG["ollama"]["num_ctx"], "num_predict": num_predict,
                        **(options or {})}}
    if schema:
        body["format"] = schema
    if tools:
        body["tools"] = tools
    return ollama("/api/chat", body, timeout=timeout)


# --- is the GPU idle? ------------------------------------------------------------------

_MISSING = object()


def _get_path(obj, path, default=None):
    for part in str(path).split("."):
        if isinstance(obj, dict) and part in obj:
            obj = obj[part]
        elif isinstance(obj, list) and part.isdigit() and int(part) < len(obj):
            obj = obj[int(part)]
        else:
            return default
    return obj


def busy_match(rule, code, text, http=False):
    """Does a probe's answer mean "busy"? ``rule`` is a probe's busy_when."""
    ok = 200 <= code < 300 if http else code == 0
    if not rule:
        rule = {"json_field": "busy"} if http else {"exit_code": 0}
    if any(k not in _BUSY_KEYS for k in rule) or not any(k in rule for k in _BUSY_KEYS - {"equals"}):
        return False
    check_ok = "status" not in rule and "exit_code" not in rule
    for key, want in rule.items():
        if key == "exit_code" and code != int(want):
            return False
        if key == "status" and code != int(want):
            return False
        if key == "number_above":
            m = re.search(r"[-+]?\d+(?:\.\d+)?", text or "")
            if (check_ok and not ok) or not m or float(m[0]) <= float(want):
                return False
        if key == "matches" and ((check_ok and not ok) or not re.search(str(want), text or "")):
            return False
        if key == "json_field":
            if check_ok and not ok:
                return False
            data = docker_env.last_json(text)
            val = _get_path(data, want, _MISSING) if isinstance(data, (dict, list)) else _MISSING
            if "equals" in rule:
                if val is _MISSING or val != rule["equals"]:
                    return False
            elif val is _MISSING or not val:
                return False
    return True


def run_probe(p):
    """(busy, message) of one configured probe. An absent container counts as idle."""
    if p["type"] == "exec":
        cid = docker_env.find_container(p["container"])
        if not cid:
            return False, ""
        if p.get("processes"):
            code, out, _e = docker_env.docker("top", cid, "-eo", "args", timeout=30)
            busy = code == 0 and bool(re.search(p["processes"], out or ""))
        else:
            code, out, _e = docker_env.docker("exec", cid, *p["command"], timeout=float(p.get("timeout") or 30))
            busy = busy_match(p.get("busy_when"), code, out)
    else:
        headers = {str(k): str(v) for k, v in (p.get("headers") or {}).items()}
        code, _h, raw = net.http_req(p["url"], headers, method=p.get("method") or "GET",
                                     timeout=float(p.get("timeout") or 15))
        out = raw.decode(errors="replace")
        busy = code != 0 and busy_match(p.get("busy_when"), code, out, http=True)
    if not busy:
        return False, ""
    msg = str(p.get("message") or "{name}: busy")
    return True, msg.replace("{name}", p["name"]).replace("{output}", (out or "").strip()[:80])


def gpu_busy():
    """(busy, why). A run must never fight a real use of the card."""
    loaded = [m.get("name") or m.get("model") for m in ollama("/api/ps", timeout=15).get("models", [])]
    busy = [m for m in loaded if not is_embed_model(m)]
    if busy:
        return True, _("gpu.loaded", models=", ".join(busy))
    for p in CFG["idle"]["probes"]:
        try:
            b, why = run_probe(p)
        except Exception as exc:  # a broken probe must not block runs forever
            log(f"probe {p['name']}: {exc}")
            continue
        if b:
            return True, why
    return False, ""


def wait_for_idle_gpu(sleep=time.sleep):
    """True once the card is idle; False after idle.max_hours of waiting."""
    retry, max_h = CFG["idle"]["retry_minutes"], CFG["idle"]["max_hours"]
    deadline = time.time() + max_h * 3600
    while True:
        _check_cancelled()
        busy, why = gpu_busy()
        if not busy:
            return True
        if time.time() + retry * 60 > deadline:
            log(f"GPU still busy ({why}): run abandoned")
            return False
        log(f"GPU busy ({why}): retrying in {retry:g} min")
        _set_phase("waiting_gpu", why)
        if sleep is time.sleep:
            if _cancel_event.wait(retry * 60):
                raise CancelledError(_("run.cancelled"))
        else:
            sleep(retry * 60)
            _check_cancelled()


def gpu_memory_mib():
    """(used, total) MiB from nvidia-smi (in the Ollama container, or locally), or None."""
    gm = CFG["ollama"]["gpu_memory"]
    query = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
    mode = gm["mode"]
    if mode == "auto":
        mode = "local" if shutil.which("nvidia-smi") else ("docker" if gm.get("container") else "none")
    if mode == "none":
        return None
    if mode == "docker":
        cid = docker_env.find_container(gm["container"])
        if not cid:
            return None
        code, out, _e = docker_env.docker("exec", cid, *query, timeout=30)
    else:
        try:
            proc = subprocess.run(query, capture_output=True, text=True, timeout=30)
            code, out = proc.returncode, proc.stdout
        except (OSError, subprocess.TimeoutExpired):
            return None
    if code != 0:
        return None
    try:
        rows = []
        for line in out.strip().splitlines():
            if line.strip():
                u, t = (int(x) for x in line.split(","))
                rows.append((u, t))
        if not rows:
            return None
        dev = gm.get("devices")
        if dev is None:
            picked = [rows[0]]
        elif dev == "all":
            picked = rows
        elif isinstance(dev, int) and not isinstance(dev, bool):
            picked = [rows[dev]] if 0 <= dev < len(rows) else []
        else:
            picked = [rows[i] for i in dev if 0 <= i < len(rows)]
        return (sum(u for u, _ in picked), sum(t for _, t in picked)) if picked else None
    except (ValueError, IndexError):
        return None


def is_moe_model_info(info):
    """True when /api/show model_info reports a Mixture of Experts (expert_count > 1)."""
    if not isinstance(info, dict):
        return False
    for k, v in info.items():
        if str(k).endswith(".expert_count"):
            try:
                if int(v) > 1:
                    return True
            except (TypeError, ValueError):
                pass
    return False


def _parse_meminfo_gb(text):
    """Parse MemAvailable (fallback MemFree) in kB from /proc/meminfo -> GB, or None."""
    avail, free = None, None
    for line in (text or "").splitlines():
        m = re.match(r"^(MemAvailable|MemFree):\s*(\d+)\s*kB", line, re.I)
        if not m:
            continue
        kb = int(m[2])
        if m[1].lower() == "memavailable":
            avail = kb
        elif free is None:
            free = kb
    kb = avail if avail is not None else free
    return round(kb / (1024 * 1024), 2) if kb is not None else None


def ram_available_gb():
    """Available system RAM in GB (via docker exec in the Ollama container or local /proc/meminfo), or None."""
    gm = CFG["ollama"]["gpu_memory"]
    mode = gm["mode"]
    if mode == "auto":
        mode = "local" if shutil.which("nvidia-smi") else ("docker" if gm.get("container") else "local")
    if mode == "docker" and gm.get("container"):
        cid = docker_env.find_container(gm["container"])
        if cid:
            code, out, _e = docker_env.docker("exec", cid, "cat", "/proc/meminfo", timeout=15)
            if code == 0:
                return _parse_meminfo_gb(out)
        return None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            return _parse_meminfo_gb(f.read())
    except OSError:
        return None


def unload_all(timeout=60, sleep=time.sleep):
    """Unload everything and WAIT until /api/ps is empty: Ollama unloads
    asynchronously, the VRAM is only given back after the answer."""
    deadline = time.time() + timeout
    while True:
        loaded = [m.get("name") or m.get("model") for m in ollama("/api/ps", timeout=30).get("models", [])]
        if not loaded or time.time() > deadline:
            return not loaded
        for name in loaded:
            unload(name)
        sleep(2)


def measure_fit(model, digest=None, sleep=time.sleep):
    """Load the model alone, with the apps' context window: share on the GPU
    (/api/ps) and VRAM really used (nvidia-smi before/after, when available)."""
    unload_all(sleep=sleep)
    before = gpu_memory_mib()
    before_ram = None
    if CFG["discovery"]["offload_ram_gb"] > 0 or not CFG["decision"]["require_full_gpu"]:
        before_ram = ram_available_gb()
    loaded = ollama("/api/generate", {"model": model, "prompt": "", "keep_alive": "2m",
                                      "options": {"num_ctx": CFG["ollama"]["num_ctx"]}}, timeout=1200)
    entry = None
    for _i in range(15):
        entry = None
        for e in ollama("/api/ps", timeout=30).get("models", []):
            # By name or by digest: two tags of the same file (gemma4:12b and
            # gemma4:12b-it-q4_K_M) show under a single name in /api/ps.
            if docker_env.full_name(e.get("name") or e.get("model")) == docker_env.full_name(model) \
                    or (digest and norm_digest(e.get("digest")) == norm_digest(digest)):
                entry = e
        if entry and int(entry.get("size") or 0) > 0:
            break
        sleep(2)
    if not entry or int(entry.get("size") or 0) <= 0:
        raise OllamaError(f"{model} missing from /api/ps after loading")
    after = gpu_memory_mib()
    size, vram = int(entry.get("size") or 0), int(entry.get("size_vram") or 0)
    fit = {"size": size, "size_vram": vram, "vram_gb": round(vram / GIB, 2),
           "size_gb": round(size / GIB, 2), "gpu_pct": round(100 * vram / size, 1) if size else 0,
           "load_s": round((loaded.get("load_duration") or 0) / 1e9, 1)}
    if before and after:
        fit["smi_gb"] = round(max(0, after[0] - before[0]) / 1024, 2)
        fit["free_gb"] = round((before[1] - before[0]) / 1024, 2)
        fit["vram_gb"] = max(fit["vram_gb"], fit["smi_gb"])
    if before_ram is not None:
        fit["ram_free_gb"] = before_ram
    return fit


def offload_reason(fit):
    """"89 % on the GPU (7.2 GB of 8.1 GB, 1.6 GB free)": both sizes come from
    Ollama; nvidia-smi's VRAM (context and buffers included) is not comparable."""
    free = _("why.offload_free", free=fmt(fit["free_gb"])) if fit.get("free_gb") is not None else ""
    return _("why.offload", pct=fmt(fit["gpu_pct"], 0), on=fmt(fit["size_vram"] / GIB),
             size=fmt(fit["size_gb"]), free=free)


def capability_reason(caps):
    missing = [c for c in CFG["discovery"]["required_capabilities"] if c not in caps]
    if not missing:
        return None
    if "completion" in missing:
        return _("why.no_completion")
    if missing == ["vision"]:
        return _("why.no_vision")
    return _("why.missing_caps", caps=", ".join(missing))


def measure_speed(model):
    r = ollama("/api/generate", {"model": model, "prompt": CFG["ollama"]["speed_prompt"], "stream": False,
                                 "think": CFG["ollama"]["think"], "keep_alive": "2m",
                                 "options": {"num_ctx": CFG["ollama"]["num_ctx"], "num_predict": 256,
                                             "temperature": 0, "seed": 42}},
               timeout=1200)
    count, dur = int(r.get("eval_count") or 0), int(r.get("eval_duration") or 0)
    p_cnt, p_dur = int(r.get("prompt_eval_count") or 0), int(r.get("prompt_eval_duration") or 0)
    tot = int(r.get("total_duration") or 0)
    return {"tokens_per_s": round(count / (dur / 1e9), 1) if dur else None, "tokens": count,
            "prompt_tokens_per_s": round(p_cnt / (p_dur / 1e9), 1) if p_dur else None,
            "total_s": round(tot / 1e9, 2) if tot else None}
