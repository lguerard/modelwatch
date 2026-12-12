"""Outgoing HTTP requests with retry/backoff and notifications (ntfy / formatted webhooks)."""

import json
import re
import time
import urllib.error
import urllib.request

from .config import CFG, USER_AGENT
from .state import log

_RETRY_STATUS = (429, 500, 502, 503, 504)


def http_req(url, headers=None, data=None, method=None, timeout=30, retries=0, sleep=time.sleep):
    """(status, headers, body); a network error gives status 0."""
    attempt = 0
    while True:
        req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})},
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            if attempt < retries and exc.code in _RETRY_STATUS:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                delay = (min(10.0, float(ra)) if ra and re.fullmatch(r"\d+(?:\.\d+)?", str(ra).strip())
                         else min(10.0, 1.0 * (2 ** attempt)))
                sleep(delay)
                attempt += 1
                continue
            return exc.code, exc.headers, body
        except (urllib.error.URLError, OSError, ValueError) as exc:
            if attempt < retries and not isinstance(exc, ValueError):
                sleep(min(10.0, 1.0 * (2 ** attempt)))
                attempt += 1
                continue
            timed_out = isinstance(exc, TimeoutError) or (
                isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError))
            return 0, ({"X-Timeout": "1"} if timed_out else {}), str(exc).encode()


def http_button(label, url):
    return {"action": "http", "label": label, "url": url, "method": "POST", "clear": True}


def view_button(label, url):
    return {"action": "view", "label": label, "url": url}


_DISCORD_COLORS = {
    "recommendation": 0x15A34A,
    "adopted": 0x15A34A,
    "reverted": 0x2563EB,
    "attention": 0xC2700A,
    "failed": 0xD92D2D,
}


def _format_webhook_payload(fmt_kind, event, title, message, priority, tags, click, actions, extra):
    if fmt_kind == "discord":
        embed = {"title": title, "description": message, "color": _DISCORD_COLORS.get(event, 0x0D9488)}
        if click:
            embed["url"] = click
        return {"content": f"**{title}**", "embeds": [embed]}
    if fmt_kind == "slack":
        text = f"*{title}*\n{message}"
        if click:
            text += f"\n<{click}|Details>"
        return {"text": text}
    if fmt_kind == "gotify":
        out = {"title": title, "message": message, "priority": int(priority)}
        if click:
            out["extras"] = {"client::notification": {"click": {"url": click}}}
        return out
    return {"event": event, "title": title, "message": message, "priority": priority, "tags": list(tags),
            "click": click, "actions": [{"label": a["label"], "url": a["url"],
                                         "method": a.get("method", "GET")} for a in actions],
            **(extra or {})}


def notify(title, message, tags=(), priority=3, actions=(), click=None, event="info", extra=None):
    ntfy, hook = CFG["notify"]["ntfy"], CFG["notify"]["webhook"]
    if not ntfy["topic"] and not hook["url"]:
        log(f"(notifications off) {title}: {message}")
        return
    if ntfy["topic"]:
        payload = {"topic": ntfy["topic"], "title": title, "message": message,
                   "tags": list(tags), "priority": priority, "actions": list(actions)}
        if click:
            payload["click"] = click
        headers = {"Content-Type": "application/json"}
        if ntfy["token"]:
            headers["Authorization"] = f"Bearer {ntfy['token']}"
        status, _h, body = http_req(ntfy["url"], headers, json.dumps(payload).encode(), "POST")
        if not 200 <= status < 300:
            log(f"ntfy: HTTP {status} {body[:200]!r}")
    if hook["url"]:
        fmt_kind = hook.get("format") or "json"
        payload = _format_webhook_payload(fmt_kind, event, title, message, priority, tags, click, actions, extra)
        headers = {"Content-Type": "application/json", **{str(k): str(v) for k, v in
                                                          (hook.get("headers") or {}).items()}}
        status, _h, body = http_req(hook["url"], headers, json.dumps(payload, ensure_ascii=False).encode(), "POST")
        if not 200 <= status < 300:
            log(f"webhook: HTTP {status} {body[:200]!r}")
