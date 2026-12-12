"""modelwatch -- is there a better local model for YOUR apps? One tap to switch.

Standard library only. Configuration: /config/modelwatch.yml (strict YAML
subset, see README) or /config/modelwatch.json; MODELWATCH_* environment
variables override the main settings.

    python3 modelwatch.py                 # web interface + scheduled runs
    python3 modelwatch.py --run           # one full run, now
    python3 modelwatch.py --dry-run       # discovery + case counts, no download
    python3 modelwatch.py --check-config  # validate the configuration and print it
    python3 modelwatch.py --selftest      # dependency-free tests
"""

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mw import config, engine, selftest, server, state  # noqa: E402


def main():
    if "--selftest" in sys.argv:
        return selftest.selftest()
    try:
        config.configure(config.load_config())
    except config.ConfigError as exc:
        sys.exit(f"configuration error: {exc}")
    for w in config.CFG["_warnings"]:
        state.log(f"config: {w}")
    if "--check-config" in sys.argv:
        shown = json.loads(json.dumps({k: v for k, v in config.CFG.items() if not k.startswith("_")}, default=str))
        for path in (("secret",), ("ui", "password"), ("notify", "ntfy", "token"), ("discovery", "hf_token")):
            node = shown
            for p in path[:-1]:
                node = node[p]
            if node.get(path[-1]):
                node[path[-1]] = "***"
        config._redact_secrets((shown.get("notify") or {}).get("webhook", {}).get("headers"))
        for s in shown.get("suites") or []:
            config._redact_secrets(s.get("headers"))
            config._redact_secrets(s.get("env"))
        for p in (shown.get("idle") or {}).get("probes") or []:
            config._redact_secrets(p.get("headers"))
        print(json.dumps(shown, indent=1, ensure_ascii=False))
        return 0
    if "--run" in sys.argv or "--dry-run" in sys.argv:
        run = engine.run_watch("cli", dry="--dry-run" in sys.argv)
        if run is None:
            sys.exit("a run is already in progress")
        print(json.dumps({k: v for k, v in run.items() if k != "log"}, ensure_ascii=False, indent=1, default=str))
        return 0 if run["status"] not in ("failed",) else 1
    return server.serve()


if __name__ == "__main__":
    sys.exit(main())
