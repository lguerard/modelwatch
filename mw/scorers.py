"""Text normalization, reply parsers, matchers, and case summarization."""

import difflib
import json
import re
import unicodedata

from .config import fmt
from .ollama import _MISSING, _get_path


def fold(text):
    """Lower case, no accents, punctuation as spaces: "Électricité !" -> "electricite"."""
    text = unicodedata.normalize("NFKD", str(text if text is not None else "").lower()
                                 .replace("œ", "oe").replace("æ", "ae").replace("ß", "ss"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def _raw_empty_equal(a, b):
    sa = str(a if a is not None else "").strip()
    sb = str(b if b is not None else "").strip()
    return 1.0 if sa == sb else 0.0


def similarity(a, b):
    fa, fb = fold(a), fold(b)
    if not fa and not fb:
        return _raw_empty_equal(a, b)
    return difflib.SequenceMatcher(None, fa, fb, autojunk=False).ratio()


def text_similarity(a, b, max_words=1500):
    """Similarity of two long texts, word by word (fast even on a full page)."""
    wa, wb = fold(a).split()[:max_words], fold(b).split()[:max_words]
    if not wa and not wb:
        return _raw_empty_equal(a, b)
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio()


def parse_json_reply(text):
    """The JSON object of a model reply (code fences and chatter around it are ignored)."""
    text = (text or "").strip()
    decoder = json.JSONDecoder()
    json_fences = re.findall(r"```json\s*([\s\S]*?)```", text, flags=re.I)
    other_fences = [m[1] for m in re.findall(r"```([a-z0-9_-]*)\s*([\s\S]*?)```", text, flags=re.I)
                    if m[0].lower() != "json"]
    for cand in json_fences + other_fences + [text]:
        idx = 0
        while True:
            pos = cand.find("{", idx)
            if pos == -1:
                break
            try:
                obj, _end = decoder.raw_decode(cand, pos)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
            idx = pos + 1
    return None


_NUM_RE = re.compile(
    r"[-+]?(?:"
    r"\d{1,3}(?: \d{3})+(?:[.,]\d+)?(?!\d)"
    r"|[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?(?!\d)"
    r"|0(?:,\d{3}){2,}(?:\.\d+)?(?!\d)"
    r"|\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?(?!\d)"
    r"|\d{1,3}\.\d{3},\d+(?!\d)"
    r"|\d+(?:[.,]\d+)?"
    r")"
)


def parse_number(value):
    """First number of a value or text; "45,20 €" -> 45.2. None if there is none."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace("\u202f", " ").replace("\xa0", " ")
    m = _NUM_RE.search(text)
    if not m:
        return None
    tok = m[0].replace(" ", "")
    if "," in tok and "." in tok:
        tok = tok.replace(".", "").replace(",", ".") if tok.rfind(",") > tok.rfind(".") else tok.replace(",", "")
    elif tok.count(",") > 1:
        tok = tok.replace(",", "")
    elif tok.count(".") > 1:
        tok = tok.replace(".", "")
    elif re.fullmatch(r"[-+]?[1-9]\d{0,2},\d{3}", tok):
        tok = tok.replace(",", "")
    else:
        tok = tok.replace(",", ".")
    return float(tok)


def _listify(x):
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _short(x, n=60):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def match_value(kind, got, params):
    """(fraction 0..1, note) of one value against ``params["expect"]`` with matcher ``kind``."""
    expect = params.get("expect")
    if kind == "exact":
        if params.get("normalize", True):
            fg = fold(got)
            if fg:
                ok = any(fg == fold(e) for e in _listify(expect))
            else:
                sg = str(got if got is not None else "").strip()
                ok = any(not fold(e) and sg == str(e if e is not None else "").strip() for e in _listify(expect))
        else:
            sg = str(got if got is not None else "").strip()
            ok = any(sg == str(e if e is not None else "").strip() for e in _listify(expect))
        return (1.0, "") if ok else (0.0, f"got {_short(got)!s}")
    if kind == "contains":
        items = _listify(expect)
        hay = fold(got) if params.get("normalize", True) else str(got)
        found = [e for e in items if (fold(e) if params.get("normalize", True) else str(e)) in hay]
        missing = [e for e in items if e not in found]
        return len(found) / len(items) if items else 1.0, (f"missing {missing}" if missing else "")
    if kind == "regex":
        pats = _listify(expect)
        flags = re.I if params.get("ignore_case", True) else 0
        hit = [p for p in pats if re.search(str(p), str(got), flags)]
        miss = [p for p in pats if p not in hit]
        return len(hit) / len(pats) if pats else 1.0, (f"no match for {miss}" if miss else "")
    if kind == "similarity":
        a, b = str(got if got is not None else ""), str(expect if expect is not None else "")
        ratio = text_similarity(a, b) if max(len(a), len(b)) > 200 else similarity(a, b)
        thr = params.get("threshold")
        frac = 1.0 if thr is not None and ratio >= float(thr) else ratio
        return frac, ("" if frac >= 1 else f"similarity {ratio:.0%}")
    if kind == "numeric":
        g, e = parse_number(got), parse_number(expect)
        if g is None or e is None:
            return 0.0, f"no number in {_short(got)}"
        tol = float(params.get("tolerance") or 0)
        if params.get("tolerance_pct") is not None:
            tol = max(tol, abs(e) * float(params["tolerance_pct"]) / 100)
        return (1.0, "") if abs(g - e) <= tol + 1e-9 else (0.0, f"{fmt(g, 2)} instead of {fmt(e, 2)}")
    if kind == "set":
        want = {fold(x) for x in _listify(expect or [])}
        items = got if isinstance(got, list) else [x for x in re.split(r"[,;\n]", str(got or "")) if x.strip()]
        have = {fold(x) for x in items if isinstance(x, (str, int, float))}
        if not want and not have:
            return 1.0, ""
        frac = len(want & have) / len(want | have)
        return frac, ("" if frac >= 1 else f"got {sorted(have)}")
    raise ValueError(f"unknown matcher {kind!r}")


def _default_matcher(expect):
    if isinstance(expect, list):
        return "set"
    if isinstance(expect, (int, float)) and not isinstance(expect, bool):
        return "numeric"
    return "exact"


def score_json_fields(obj, params):
    """(fraction, notes) of a JSON reply against per-field expectations."""
    if not isinstance(obj, dict):
        return 0.0, ["unreadable JSON"]
    total = got_w = 0.0
    notes = []
    for path, spec in (params.get("fields") or {}).items():
        spec = spec if isinstance(spec, dict) and "expect" in spec else {"expect": spec}
        weight = float(spec.get("weight", 1))
        kind = spec.get("match") or _default_matcher(spec["expect"])
        value = _get_path(obj, path, _MISSING)
        if value is _MISSING:
            frac, note = 0.0, "missing"
        elif spec["expect"] is None:
            frac, note = (1.0, "") if value is None else (0.0, f"got {_short(value)}")
        elif value is None:
            frac, note = 0.0, "missing"
        else:
            frac, note = match_value(kind, value, spec)
        total += weight
        got_w += weight * frac
        if frac < 1:
            notes.append(f"{path}: {note or f'{frac:.0%}'}")
    return (got_w / total if total else 1.0), notes


SCORERS = ("exact", "contains", "regex", "similarity", "numeric", "json_fields", "tool_call")


def _norm_tool_calls(raw):
    out = []
    for item in raw or ():
        fn = item.get("function") if isinstance(item, dict) and isinstance(item.get("function"), dict) else item
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            args = parse_json_reply(args) or {}
        out.append({"name": str(fn["name"]), "arguments": args if isinstance(args, dict) else {}})
    return out


def score_tool_call(tool_calls, scorer, reply_text=None):
    """(score 0-100, notes, failed) for Ollama message tool_calls against expected tool call(s)."""
    got = _norm_tool_calls(tool_calls)
    expect = scorer.get("expect")
    if expect is None or expect == []:
        if not got:
            return 100.0, [], False
        return 0.0, [f"unexpected tool call: {', '.join(c['name'] for c in got)}"], False
    if isinstance(expect, str):
        expected = [{"name": expect}]
    elif isinstance(expect, dict):
        expected = [expect]
    else:
        expected = [c if isinstance(c, dict) else {"name": str(c)} for c in expect]
    if not got:
        return 0.0, ["no tool call"], (reply_text is None or not str(reply_text).strip())
    remaining = list(got)
    total_frac, notes = 0.0, []
    for exp in expected:
        want_name = str(exp.get("name") or "")
        want_args = exp.get("arguments")
        best_idx, best_frac, best_notes = -1, -1.0, []
        for idx, cand in enumerate(remaining):
            if cand["name"] != want_name:
                continue
            if isinstance(want_args, dict) and want_args:
                arg_frac, arg_notes = score_json_fields(cand["arguments"], {"fields": want_args})
                frac = 0.5 + 0.5 * arg_frac
                cnotes = arg_notes
            else:
                frac, cnotes = 1.0, []
            if frac > best_frac:
                best_idx, best_frac, best_notes = idx, frac, cnotes
        if best_idx >= 0:
            remaining.pop(best_idx)
            total_frac += best_frac
            notes.extend(best_notes)
        else:
            got_names = ", ".join(c["name"] for c in got)
            notes.append(f"expected {want_name} (got {got_names})")
    denom = max(len(expected), len(got))
    return round(100 * total_frac / denom, 1), notes[:5], False


def score_reply(text, scorer):
    """(score 0-100, notes, failed) of a model reply for a case's scorer."""
    kind = scorer["type"]
    if kind == "json_fields":
        obj = parse_json_reply(text)
        frac, notes = score_json_fields(obj, scorer)
        return round(100 * frac, 1), notes, obj is None
    value = text
    if scorer.get("field"):       # score one field of a JSON reply with a plain scorer
        obj = parse_json_reply(text)
        value = _get_path(obj, scorer["field"], _MISSING) if obj is not None else _MISSING
        if value is _MISSING or (value is None and scorer.get("expect") is not None):
            return 0.0, [f"{scorer['field']}: missing"], obj is None
    frac, note = match_value(kind, value, scorer)
    return round(100 * frac, 1), ([note] if note else []), not str(text or "").strip()


def summarize(results, note=None):
    """Task entry of the suite result contract from per-case results
    [{id, score, notes, failed, seconds, weight?}]."""
    n = len(results)
    worst = sorted(results, key=lambda r: r["score"])[:5]
    notes = ([note] if note else []) + [
        f"{r['id']}: {r['score']:.0f}" + (f" — {'; '.join(r['notes'][:3])}" if r["notes"] else "")
        for r in worst if r["score"] < 100]
    weights = [float(r.get("weight", 1)) for r in results]
    tw = sum(weights)
    score = sum(w * r["score"] for w, r in zip(weights, results)) / tw if tw else 0.0
    return {"score": round(score, 1) if n else 0.0, "n": n,
            "failed": sum(1 for r in results if r["failed"]),
            "avg_seconds": round(sum(r.get("seconds", 0) for r in results) / n, 2) if n else 0.0, "notes": notes}
