"""Strict YAML subset parser and configuration file loader."""

import json
import re


class ConfigError(ValueError):
    pass


# --- strict YAML subset ---------------------------------------------------------
#
# Supported: block mappings and sequences (2+ space indentation, no tabs),
# "- key: value" items, plain / 'single' / "double" quoted scalars on one
# line, one-line flow collections ([a, b], {a: 1}), | and > block scalars
# (with - / + chomping), comments, a leading ---. Plain scalars follow the
# YAML 1.2 core schema: null ~ true false, integers, floats; everything else
# (yes, no, on, 04:00...) is a string. Not supported, and refused with the
# line number: anchors and aliases (& *), tags (!), several documents,
# multi-line quoted or plain scalars, multi-line flow collections, complex
# keys. When in doubt, use JSON: modelwatch.json is always accepted.

_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "/": "/", "0": "\0",
            "b": "\b", "f": "\f", " ": " ", "e": "\x1b", "a": "\a", "v": "\v"}


def _scan_quoted(s, i, no):
    """Decoded quoted scalar starting at s[i]; returns (value, index after it)."""
    q, j, out = s[i], i + 1, []
    while j < len(s):
        c = s[j]
        if q == "'":
            if c == "'":
                if s[j + 1:j + 2] == "'":
                    out.append("'")
                    j += 2
                    continue
                return "".join(out), j + 1
            out.append(c)
            j += 1
            continue
        if c == "\\":
            e = s[j + 1:j + 2]
            if e in _ESCAPES:
                out.append(_ESCAPES[e])
                j += 2
                continue
            n = {"x": 2, "u": 4, "U": 8}.get(e)
            if n and re.fullmatch(r"[0-9a-fA-F]{%d}" % n, s[j + 2:j + 2 + n]):
                out.append(chr(int(s[j + 2:j + 2 + n], 16)))
                j += 2 + n
                continue
            raise ConfigError(f"line {no}: unknown escape \\{e} in a double-quoted string")
        if c == '"':
            return "".join(out), j + 1
        out.append(c)
        j += 1
    raise ConfigError(f"line {no}: unterminated quoted string (quoted strings must fit on one line; "
                      "use | for multi-line text)")


def _strip_comment(text):
    quote, i = None, 0
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\" and quote == '"':
                i += 2
                continue
            if c == quote:
                if quote == "'" and text[i + 1:i + 2] == "'":
                    i += 2
                    continue
                quote = None
        elif c in "\"'" and (i == 0 or text[i - 1] in " \t[{,:"):
            quote = c
        elif c == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i].rstrip()
        i += 1
    return text.rstrip()


def _plain(s):
    if s in ("", "~", "null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if re.fullmatch(r"[-+]?\d+", s):
        return int(s)
    if re.fullmatch(r"[-+]?(\d+\.\d*|\.\d+|\d+(\.\d*)?[eE][-+]?\d+)", s):
        return float(s)
    return s


class _Flow:
    """One-line flow collection: [a, "b", {c: 1}]."""

    def __init__(self, s, no):
        self.s, self.i, self.no = s, 0, no

    def err(self, msg):
        raise ConfigError(f"line {self.no}: {msg}")

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1

    def peek(self):
        self.ws()
        return self.s[self.i:self.i + 1]

    def value(self, stops):
        c = self.peek()
        if c == "[":
            self.i += 1
            items = []
            if self.peek() == "]":
                self.i += 1
                return items
            while True:
                items.append(self.value(",]"))
                c = self.peek()
                self.i += 1
                if c == "]":
                    return items
                if c != ",":
                    self.err("expected , or ] in a flow sequence (flow collections must fit on one line)")
                if self.peek() == "]":
                    self.i += 1
                    return items
        if c == "{":
            self.i += 1
            out = {}
            if self.peek() == "}":
                self.i += 1
                return out
            while True:
                key = self.key()
                if self.peek() != ":":
                    self.err("expected : in a flow mapping")
                self.i += 1
                if key in out:
                    self.err(f"duplicate key {key!r}")
                out[key] = self.value(",}")
                c = self.peek()
                self.i += 1
                if c == "}":
                    return out
                if c != ",":
                    self.err("expected , or } in a flow mapping (flow collections must fit on one line)")
                if self.peek() == "}":
                    self.i += 1
                    return out
        if c in ("'", '"'):
            val, self.i = _scan_quoted(self.s, self.i, self.no)
            return val
        if c in ("&", "*", "!"):
            self.err("anchors, aliases and tags are not supported")
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in stops:
            self.i += 1
        tok = self.s[start:self.i].strip()
        if not tok:
            self.err("empty value in a flow collection")
        return _plain(tok)

    def key(self):
        c = self.peek()
        if c in ("'", '"'):
            val, self.i = _scan_quoted(self.s, self.i, self.no)
            return val
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in ":,}":
            self.i += 1
        key = self.s[start:self.i].strip()
        if not key:
            self.err("empty key in a flow mapping")
        return key

    def parse(self):
        val = self.value("")
        if self.peek():
            self.err(f"unexpected {self.s[self.i:]!r} after a flow collection")
        return val


class _Line:
    __slots__ = ("indent", "text", "no")

    def __init__(self, indent, text, no):
        self.indent, self.text, self.no = indent, text, no


def _is_item(text):
    return text == "-" or text.startswith("- ")


def _split_key(text, no=0):
    """("key", "rest") when ``text`` is a mapping entry, else None."""
    if text[:1] in ("'", '"'):
        val, end = _scan_quoted(text, 0, no)
        rest = text[end:].lstrip()
        if rest[:1] == ":" and (len(rest) == 1 or rest[1] in " \t"):
            return val, rest[1:].strip()
        return None
    if text[:1] in ("[", "{"):
        return None
    m = re.search(r":(\s|$)", text)
    if not m:
        return None
    key = text[:m.start()].strip()
    return (key, text[m.end():].strip()) if key else None


class _Yaml:
    def __init__(self, text):
        self.raw = text.replace("\r\n", "\n").split("\n")
        self.i = 0
        self.pending = []
        self.started = False

    def err(self, no, msg):
        raise ConfigError(f"line {no}: {msg}")

    def peek(self):
        if self.pending:
            return self.pending[-1]
        while self.i < len(self.raw):
            line = self.raw[self.i]
            body = line.lstrip(" ")
            if body.startswith("\t"):
                self.err(self.i + 1, "tabs are not allowed for indentation")
            text = _strip_comment(body)
            if not text:
                self.i += 1
                continue
            indent = len(line) - len(body)
            if indent == 0 and text == "...":
                self.i = len(self.raw)
                return None
            if indent == 0 and text == "---":
                if self.started:
                    self.err(self.i + 1, "several YAML documents are not supported")
                self.i += 1
                continue
            return _Line(indent, text, self.i + 1)
        return None

    def take(self):
        if self.pending:
            return self.pending.pop()
        ln = self.peek()
        self.i += 1
        self.started = True
        return ln

    def parse(self):
        ln = self.peek()
        if ln is None:
            return None
        doc = self.node(ln.indent)
        rest = self.peek()
        if rest is not None:
            self.err(rest.no, "unexpected content (check the indentation)")
        return doc

    def node(self, indent):
        ln = self.peek()
        if ln is None or ln.indent < indent:
            return None
        if _is_item(ln.text):
            return self.seq(ln.indent)
        if _split_key(ln.text, ln.no) is not None:
            return self.map(ln.indent)
        self.take()
        return self.value(ln.text, ln, ln.indent - 1)

    def seq(self, indent):
        out = []
        while True:
            ln = self.peek()
            if ln is None or ln.indent < indent:
                return out
            if ln.indent > indent:
                self.err(ln.no, "bad indentation")
            if not _is_item(ln.text):
                return out
            self.take()
            rest = ln.text[1:].lstrip()
            if not rest:
                nxt = self.peek()
                out.append(self.node(nxt.indent) if nxt and nxt.indent > indent else None)
                continue
            col = indent + len(ln.text) - len(rest)
            if _is_item(rest):
                self.pending.append(_Line(col, rest, ln.no))
                out.append(self.seq(col))
            elif _split_key(rest, ln.no) is not None:
                self.pending.append(_Line(col, rest, ln.no))
                out.append(self.map(col))
            else:
                out.append(self.value(rest, ln, indent))

    def map(self, indent):
        out = {}
        while True:
            ln = self.peek()
            if ln is None or ln.indent < indent:
                return out
            if ln.indent > indent:
                self.err(ln.no, "bad indentation")
            if _is_item(ln.text):
                self.err(ln.no, "unexpected list item (check the indentation)")
            kv = _split_key(ln.text, ln.no)
            if kv is None:
                self.err(ln.no, f"expected 'key: value', got {ln.text!r}")
            self.take()
            key, rest = kv
            if key in out:
                self.err(ln.no, f"duplicate key {key!r}")
            if rest:
                out[key] = self.value(rest, ln, indent)
                continue
            nxt = self.peek()
            if nxt is not None and nxt.indent > indent:
                out[key] = self.node(nxt.indent)
            elif nxt is not None and nxt.indent == indent and _is_item(nxt.text):
                out[key] = self.seq(indent)
            else:
                out[key] = None

    def value(self, s, ln, parent_indent):
        s = s.strip()
        if s[:1] in ("|", ">"):
            return self.block(s, ln, parent_indent)
        if s[:1] in ("[", "{"):
            return _Flow(s, ln.no).parse()
        if s[:1] in ("'", '"'):
            val, end = _scan_quoted(s, 0, ln.no)
            if s[end:].strip():
                self.err(ln.no, f"unexpected {s[end:].strip()!r} after a quoted string")
            return val
        if s[:1] in ("&", "*", "!", "%", "@", "`"):
            self.err(ln.no, f"{s[0]!r} is not supported (anchors, aliases, tags): quote the value")
        if re.search(r":\s", s):
            self.err(ln.no, f"unquoted ': ' inside a value: quote it ({s!r})")
        return _plain(s)

    def block(self, header, ln, parent_indent):
        m = re.fullmatch(r"([|>])([-+]?)([1-9]?)", header.strip())
        if not m:
            self.err(ln.no, f"bad block scalar header {header!r}")
        style, chomp = m[1], m[2]
        indent = parent_indent + int(m[3]) if m[3] else None
        lines = []
        while self.i < len(self.raw):
            raw = self.raw[self.i]
            if not raw.strip():
                lines.append("")
                self.i += 1
                continue
            cur = len(raw) - len(raw.lstrip(" "))
            if indent is None:
                if cur <= max(parent_indent, -1):
                    break
                indent = cur
            if cur < indent:
                break
            lines.append(raw[indent:])
            self.i += 1
        end = len(lines)
        while end and lines[end - 1] == "":
            end -= 1
        content, trailing = lines[:end], lines[end:]
        if style == "|":
            text = "\n".join(content)
        else:
            # Folding: lines join with a space, n empty lines give n line
            # breaks, more-indented lines keep their line breaks.
            text, breaks, first, prev_more = "", 0, True, False
            for line in content:
                if line == "":
                    breaks += 1
                    continue
                more = line.startswith(" ")
                if first:
                    text = line
                elif breaks:
                    text += "\n" * (breaks + (1 if more or prev_more else 0)) + line
                elif more or prev_more:
                    text += "\n" + line
                else:
                    text += " " + line
                breaks, first, prev_more = 0, False, more
        if chomp == "-":
            return text
        if chomp == "+":
            return text + "\n" * ((1 if content else 0) + len(trailing))
        return text + "\n" if content else ""


def yaml_load(text):
    """Parse the strict YAML subset described above (raises ConfigError)."""
    return _Yaml(text).parse()


def parse_config_text(text, name="modelwatch.yml"):
    """A config file's content: JSON always, YAML through the strict subset."""
    stripped = text.lstrip()
    if name.endswith(".json") or stripped.startswith("{"):
        try:
            return json.loads(text)
        except ValueError as exc:
            if name.endswith(".json"):
                raise ConfigError(f"{name}: invalid JSON: {exc}") from exc
    try:
        return yaml_load(text)
    except ConfigError as exc:
        raise ConfigError(f"{name}: {exc} -- modelwatch reads a strict YAML subset "
                          "(see README, Configuration); JSON is always accepted") from exc


def load_data_file(path):
    with open(path, encoding="utf-8") as f:
        return parse_config_text(f.read(), path)
