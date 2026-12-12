"""Env-file manipulation, model ref helpers, and Docker CLI helpers."""

import json
import os
import re
import shutil
import subprocess
import time

from .config import CFG, _

# --- .env files ---------------------------------------------------------------------

_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def _env_value(raw):
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        return raw[1:end] if end > 0 else raw[1:]
    return re.sub(r"\s+#.*$", "", raw).strip()


def read_env(path):
    """Variables of a .env file (last occurrence wins), {} if missing."""
    values = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = _ENV_LINE.match(line)
                if m:
                    values[m[1]] = _env_value(m[2])
    except OSError:
        pass
    return values


def backup_path(path):
    return path + ".modelwatch.bak"


def set_env_values(path, values, backup=True):
    """Replace (or append) ``KEY=value``; keep a ``<file>.modelwatch.bak`` copy.

    Returns the keys actually changed. The file is rewritten in place (same
    mode, same owner); comments and other lines are kept as they are.
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines(keepends=True)
    changed = []
    for key, value in values.items():
        idx = [i for i, line in enumerate(lines) if (m := _ENV_LINE.match(line)) and m[1] == key]
        new = f"{key}={value}\n"
        if idx:
            i = idx[-1]
            prefix = "export " if lines[i].lstrip().startswith("export ") else ""
            if _env_value(_ENV_LINE.match(lines[i])[2]) == value:
                continue
            lines[i] = prefix + new
        else:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] += "\n"
            lines.append(new)
        changed.append(key)
    if not changed:
        return []
    if backup:
        bak = backup_path(path)
        shutil.copy2(path, bak)
        try:
            st = os.stat(path)
            os.chown(bak, st.st_uid, st.st_gid)
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))
    return changed


def full_name(model):
    """"gemma4" and "gemma4:latest" are the same model."""
    model = (model or "").strip()
    return model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"


def split_ref(ref):
    """"name:tag" -> (name, tag); "latest" by default."""
    name, _sep, tag = ref.rpartition(":") if ":" in ref.split("/")[-1] else (ref, "", "latest")
    return name, tag or "latest"


def target_models():
    """{target: {key: model}} read from the adopt targets' env files (current_model if a key is missing)."""
    out = {}
    for t in CFG["adopt"]["targets"]:
        if not os.path.exists(t["env_file"]):
            continue
        env = read_env(t["env_file"])
        out[t["name"]] = {k: env.get(k) or CFG["current_model"] for k in t["keys"]}
    return out


def target_names():
    return [t["name"] for t in CFG["adopt"]["targets"]]


def join_names(names):
    names = list(names)
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + f" {_('and')} " + names[-1]


def incumbent_model(models):
    """First key of the first adopt target present, else current_model ("" if neither)."""
    for t in CFG["adopt"]["targets"]:
        if t["name"] in models and models[t["name"]].get(t["keys"][0]):
            return models[t["name"]][t["keys"][0]]
    return CFG["current_model"]


def divergences(models, incumbent):
    """Variables that do not name the current model."""
    return [f"{t}/{key}={value}" for t, keys in models.items()
            for key, value in keys.items() if full_name(value) != full_name(incumbent)]


# --- Docker ------------------------------------------------------------------------

def docker(*args, input=None, timeout=900, cwd=None, binary=False):
    """(code, stdout, stderr) of a docker command; never raises."""
    env = dict(os.environ, PWD=cwd) if cwd else None
    try:
        proc = subprocess.run(["docker", *args], input=input, capture_output=True,
                              timeout=timeout, cwd=cwd, env=env, text=not binary)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, b"" if binary else "", str(exc)
    err = proc.stderr.decode(errors="replace") if binary else proc.stderr
    return proc.returncode, proc.stdout, err


def describe(sel):
    if isinstance(sel, str):
        return sel
    if sel.get("name"):
        return sel["name"]
    parts = [p for p in (sel.get("project"), sel.get("service")) if p]
    parts += [f"{k}={v}" for k, v in (sel.get("labels") or {}).items()]
    return "/".join(parts)


def find_container(sel, running=True):
    """Id of the container matched by a selector (name, or compose project/service, or labels), or None."""
    if not sel:
        return None
    if isinstance(sel, str):
        sel = {"name": sel}
    args = ["ps", "--format", "{{.ID}}"]
    if not running:
        args.append("-a")
    filters = []
    if sel.get("name"):
        filters.append(f"name=^{sel['name']}$")
    if sel.get("project"):
        filters.append(f"label=com.docker.compose.project={sel['project']}")
    if sel.get("service"):
        filters.append(f"label=com.docker.compose.service={sel['service']}")
    for k, v in (sel.get("labels") or {}).items():
        filters.append(f"label={k}" if v in (None, "") else f"label={k}={v}")
    if not filters:
        return None
    for f in filters:
        args += ["--filter", f]
    code, out, _e = docker(*args, timeout=30)
    ids = out.split() if code == 0 else []
    return ids[0] if ids else None


def container_labels(cid):
    code, out, _e = docker("inspect", "--format", "{{json .Config.Labels}}", cid, timeout=30)
    try:
        return json.loads(out) if code == 0 else {}
    except ValueError:
        return {}


def container_state(cid):
    code, out, _e = docker("inspect", "--format", "{{json .State}}", cid, timeout=30)
    try:
        return json.loads(out) if code == 0 else {}
    except ValueError:
        return {}


def compose_args(labels):
    """`docker compose` arguments of the container's own project (as updock does)."""
    project = labels.get("com.docker.compose.project")
    workdir = labels.get("com.docker.compose.project.working_dir")
    files = labels.get("com.docker.compose.project.config_files")
    service = labels.get("com.docker.compose.service")
    if not (project and workdir and files and service):
        return None
    args = ["compose", "-p", project, "--project-directory", workdir]
    for f in files.split(","):
        args += ["-f", f]
    env_file = labels.get("com.docker.compose.project.environment_file")
    if env_file:
        for f in env_file.split(","):
            args += ["--env-file", f]
    return {"args": args, "service": service, "files": files.split(","), "workdir": workdir}


def wait_healthy(sel, sleep=time.sleep):
    """True once the container runs (and is healthy if it has a healthcheck), adopt.settle_seconds in a row."""
    deadline = time.time() + CFG["adopt"]["health_timeout"]
    while time.time() < deadline:
        cid = find_container(sel, running=False)
        st = container_state(cid) if cid else {}
        health = (st.get("Health") or {}).get("Status")
        if st.get("Running") and health in (None, "healthy"):
            started, pid = st.get("StartedAt"), st.get("Pid")
            sleep(CFG["adopt"]["settle_seconds"])
            st2 = container_state(cid)
            if (st2.get("Running") and (st2.get("Health") or {}).get("Status") in (None, "healthy")
                    and st2.get("StartedAt") == started and st2.get("Pid") == pid):
                return True
        if st.get("Status") in ("exited", "dead"):
            return False
        sleep(5)
    return False


def last_json(text):
    """Last JSON object of an output (log lines before it are ignored)."""
    text = text or ""
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    try:
        return json.loads(text)
    except ValueError:
        return None
