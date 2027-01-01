"""Dependency-free self-test suite invoked via `modelwatch.py --selftest`."""

import json
import os
import shutil
import threading
import time
from datetime import datetime

from . import config, discovery, docker_env, engine, net, ollama, scorers, server, state, suites, yaml_parser


def selftest():
    import tempfile
    saved_cfg = dict(config.CFG)
    config.configure(config.build_config({}, environ={}))
    try:
        _selftest(tempfile)
    finally:
        config.configure(saved_cfg)
    print("selftest ok")


def _expect_error(fn, *args, contains=""):
    try:
        fn(*args)
    except (config.ConfigError, ValueError) as exc:
        assert contains in str(exc), (contains, str(exc))
        return
    raise AssertionError(f"no error for {args!r}")


def _selftest(tempfile):
    here = config.HERE

    # --- YAML subset
    doc = yaml_parser.yaml_load("""
# comment
schedule: "1 04:00"     # quoted: a time is a string anyway
port: 8097
ratio: 0.6
on: yes
none: ~
empty:
list:
  - a
  - 'b c'
  - "d\\te"
same_indent:
- x
- y
flow: [1, two, "th,ree", {k: v}, []]
map: {a: 1, b: [x, y], url: http://h:80/p}
nested:
  deep:
    key: value with # not a comment? no: comment
items:
  - name: one
    type: http
    headers: {Authorization: "Bearer ${TOKEN}"}
  - name: two
    command: [python, -m, x, --model, "{model}"]
  -
    name: three
  - - inner
    - list
text: |
  line 1
    indented
  line 3

folded: >-
  a
  b

  c
keep: |+
  k

quotes: 'it''s'
url: http://example.com/a#b
""")
    assert doc["schedule"] == "1 04:00" and doc["port"] == 8097 and doc["ratio"] == 0.6
    assert doc["on"] == "yes" and doc["none"] is None and doc["empty"] is None
    assert doc["list"] == ["a", "b c", "d\te"] and doc["same_indent"] == ["x", "y"]
    assert doc["flow"] == [1, "two", "th,ree", {"k": "v"}, []], doc["flow"]
    assert doc["map"] == {"a": 1, "b": ["x", "y"], "url": "http://h:80/p"}
    assert doc["nested"] == {"deep": {"key": "value with"}}
    assert doc["items"][0]["headers"] == {"Authorization": "Bearer ${TOKEN}"}
    assert doc["items"][1]["command"] == ["python", "-m", "x", "--model", "{model}"]
    assert doc["items"][2] == {"name": "three"} and doc["items"][3] == ["inner", "list"]
    assert doc["text"] == "line 1\n  indented\nline 3\n", repr(doc["text"])
    assert doc["folded"] == "a b\nc", repr(doc["folded"])
    assert doc["keep"] == "k\n\n", repr(doc["keep"])
    assert doc["quotes"] == "it's" and doc["url"] == "http://example.com/a#b"
    assert yaml_parser.yaml_load("") is None and yaml_parser.yaml_load("- 1\n- 2") == [1, 2]
    assert yaml_parser.yaml_load("---\na: 1\n...\nignored") == {"a": 1}
    assert yaml_parser.yaml_load("a:\n  - b: 1\n    c: 2\n  - b: 3") == {"a": [{"b": 1, "c": 2}, {"b": 3}]}
    assert yaml_parser.yaml_load('k: "\\u00e9t\\u00e9"') == {"k": "été"}
    for bad, why in (("a: 1\na: 2", "duplicate"), ("a: &x 1", "not supported"), ("a: *x", "not supported"),
                     ("a: !!str 1", "not supported"), ("a: 'open", "unterminated"), ("a: [1,\n 2]", "line 1"),
                     ("a:\n\tb: 1", "tabs"), ("a: b: c", "quote it"), ("a: 1\n  b: 2", "indentation"),
                     ("---\na: 1\n---\nb: 2", "several"), ("a:\n  - x\n  y: 1", "line 3")):
        _expect_error(yaml_parser.yaml_load, bad, contains=why)
    assert yaml_parser.parse_config_text('{"a": [1]}', "x.json") == {"a": [1]}
    assert yaml_parser.parse_config_text('{"a": 1}', "x.yml") == {"a": 1}   # JSON is valid in a .yml file
    _expect_error(yaml_parser.parse_config_text, "{bad", "x.json", contains="invalid JSON")
    _expect_error(yaml_parser.parse_config_text, "a: &x 1", "x.yml", contains="strict YAML subset")

    # --- ${ENV} expansion and config building
    env = {"TOKEN": "s3cret", "EMPTY": ""}
    missing = set()
    assert config.expand_env({"a": ["${TOKEN}", "x${EMPTY:-def}", "${UNSET-d2}", "${EMPTY-kept}", "$${TOKEN}",
                                    "${NOPE}", 3]}, env, missing) == {"a": ["s3cret", "xdef", "d2", "", "${TOKEN}", "", 3]}
    assert missing == {"NOPE"}
    cfg = config.build_config({"schedule": "sun 03:00", "ui": {"language": "fr", "public_url": "http://h:8097/"},
                               "notify": {"ntfy": {"topic": "${TOKEN}"}},
                               "discovery": {"required_capabilities": ["completion"]},
                               "suites": [{"name": "s", "type": "http", "url": "http://x"}]},
                              environ={"TOKEN": "t1", "MODELWATCH_SCHEDULE": "1 05:00", "MODELWATCH_MAX_CANDIDATES": "2",
                                       "MODELWATCH_EXTRA_MODELS": "a:1, hf.co/b/c:Q4",
                                       "MODELWATCH_REQUIRE_FULL_GPU": "no", "MODELWATCH_NTFY_TOKEN": "",
                                       "MODELWATCH_LANG": "en"})
    assert cfg["schedule"] == "1 05:00" and cfg["discovery"]["max_candidates"] == 2
    assert cfg["discovery"]["extra_models"] == ["a:1", "hf.co/b/c:Q4"]
    assert cfg["decision"]["require_full_gpu"] is False and cfg["ui"]["language"] == "en"
    assert cfg["notify"]["ntfy"]["topic"] == "t1" and cfg["ui"]["public_url"] == "http://h:8097"
    assert cfg["suites"][0]["weight"] == 1.0 and cfg["suites"][0]["label"] == "s"
    assert cfg["discovery"]["search_pages"] == ["https://ollama.com/search?o=newest",
                                                "https://ollama.com/search?o=popular"]
    assert config.build_config({}, environ={})["discovery"]["search_pages"][0] == \
        "https://ollama.com/search?c=vision&o=newest"
    assert any("unknown" in x for x in config.build_config({"bogus": 1}, environ={})["_warnings"])
    for raw, why in (({"schedule": "25:00"}, "invalid"), ({"suites": [{"name": "a"}]}, "type"),
                     ({"suites": [{"name": "a", "type": "nope"}]}, "plugin"),
                     ({"suites": [{"name": "a", "type": "http"}]}, "url"),
                     ({"suites": [{"name": "a", "type": "exec", "container": "c", "command": "python x"}]}, "list"),
                     ({"suites": [{"name": "a", "type": "http", "url": "u"}, {"name": "a", "type": "http", "url": "u"}]},
                      "unique"),
                     ({"adopt": {"targets": [{"env_file": "/x/.env"}]}}, "keys"),
                     ({"ollama": {"gpu_memory": {"mode": "docker"}}}, "container"),
                     ({"discovery": {"max_candidates": "many"}}, "number"),
                     ({"idle": {"probes": [{"type": "exec", "container": "db"}]}}, "command")):
        _expect_error(config.build_config, raw, {}, contains=why)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "modelwatch.yml")
        with open(path, "w") as f:
            f.write("current_model: m:1\nadopt:\n  targets:\n    - env_file: app/.env\n      keys: K\n"
                    "      services: [app-web, {project: p, service: s}]\n")
        cfg = config.load_config(path, environ={})
        t = cfg["adopt"]["targets"][0]
        assert t["env_file"] == os.path.join(tmp, "app/.env") and t["name"] == "app" and t["keys"] == ["K"]
        assert t["services"] == [{"name": "app-web"}, {"project": "p", "service": "s"}]
        assert config.load_config(None, environ={"MODELWATCH_CONFIG": path})["current_model"] == "m:1"
    # every example parses and validates
    for name in sorted(os.listdir(os.path.join(here, "examples"))):
        if name.endswith((".yml", ".json")) and not name.startswith("cases"):
            cfg = config.load_config(os.path.join(here, "examples", name), environ={"MODELWATCH_SECRET": "x"})
            assert cfg["suites"], name
            for s in cfg["suites"]:
                if s["type"] == "cases":
                    assert suites.prepare_cases_suite(s).get("cases"), (name, s["name"], suites.prepare_cases_suite(s))

    # --- schedule
    assert config.parse_schedule("1 04:00") == [("dom", 1, 4, 0)]
    assert config.parse_schedule("sun 04:00") == config.parse_schedule("dim 04:00") == [("dow", 6, 4, 0)]
    assert config.parse_schedule("04:00, 1 03:30")[0] == ("dom", 1, 3, 30)
    assert [s[2] for s in config.parse_schedule("every 6h")] == [4, 10, 16, 22] and len(config.parse_schedule("1h")) == 24
    oct24 = datetime(2026, 10, 24, 12, 0)   # a Saturday
    assert config.next_run_after(config.parse_schedule("1 04:00"), oct24) == datetime(2026, 11, 1, 4, 0)
    assert config.next_run_after(config.parse_schedule("1 04:00"), datetime(2026, 11, 1, 3, 0)) == \
        datetime(2026, 11, 1, 4, 0)
    assert config.next_run_after(config.parse_schedule("sun 04:00"), oct24) == datetime(2026, 10, 25, 4, 0)
    assert config.next_run_after(config.parse_schedule("31 04:00"), datetime(2026, 11, 1)) == datetime(2026, 12, 31, 4, 0)
    assert config.next_run_after(config.parse_schedule("04:00"), oct24) == datetime(2026, 10, 25, 4, 0)
    for bad in ("", "25:00", "32 04:00", "0 04:00", "xyz 04:00", "noon", "every 5h"):
        _expect_error(config.parse_schedule, bad)
    assert config.schedule_label("1 04:00") == "day 1 of each month at 04:00"

    # --- scorers
    assert scorers.match_value("exact", " Paris ", {"expect": "paris"})[0] == 1
    assert scorers.match_value("exact", "Paris", {"expect": ["Lyon", "PARIS"]})[0] == 1
    assert scorers.match_value("exact", "Paris", {"expect": "paris", "normalize": False})[0] == 0
    assert scorers.match_value("contains", "Une facture EDF de 45 €", {"expect": ["edf", "facture", "gaz"]})[0] == 2 / 3
    assert scorers.match_value("regex", "A red circle.", {"expect": [r"\bred\b", "circle|disc"]})[0] == 1
    assert scorers.match_value("regex", "A RED dot", {"expect": [r"\bred\b"], "ignore_case": False})[0] == 0
    assert scorers.match_value("similarity", "Facture électricité", {"expect": "facture electricite"})[0] == 1
    assert 0.4 < scorers.match_value("similarity", "un deux trois", {"expect": "un deux six"})[0] < 1
    assert scorers.match_value("similarity", "abcd", {"expect": "abcx", "threshold": 0.7})[0] == 1
    assert scorers.match_value("numeric", "Total : 45,20 €", {"expect": 45.2})[0] == 1
    assert scorers.match_value("numeric", "45.3", {"expect": 45.2, "tolerance": 0.05})[0] == 0
    assert scorers.match_value("numeric", "46", {"expect": 45, "tolerance_pct": 5})[0] == 1
    assert scorers.match_value("numeric", "none", {"expect": 1})[0] == 0
    assert scorers.match_value("set", ["Énergie", "maison"], {"expect": ["energie", "Maison"]})[0] == 1
    assert scorers.match_value("set", "a, b", {"expect": ["a", "c"]})[0] == 1 / 3
    reply = 'Here:\n```json\n{"vendor": "EDF", "total": "45,20", "date": "2026-03-14", "tags": ["a"], "x": {"y": 2}}\n```'
    sc, notes, failed = scorers.score_reply(reply, {"type": "json_fields", "fields": {
        "vendor": "edf", "total": {"expect": 45.2, "tolerance": 0.01, "weight": 2},
        "date": {"expect": "2026-03", "match": "contains"}, "tags": ["a", "b"], "x.y": 2, "missing": "z"}})
    assert sc == round(100 * (1 + 2 + 1 + 0.5 + 1 + 0) / 7, 1) and not failed, (sc, notes)
    assert any(n.startswith("missing") for n in notes)
    assert scorers.score_reply("not json", {"type": "json_fields", "fields": {"a": 1}}) == (0.0, ["unreadable JSON"], True)
    assert scorers.score_reply('{"total": 12}', {"type": "numeric", "field": "total", "expect": 12})[0] == 100
    assert scorers.score_reply("", {"type": "contains", "expect": "x"})[2] is True
    assert scorers.parse_json_reply('Voici :\n```json\n{"a": 1}\n```') == {"a": 1} \
        and scorers.parse_json_reply("no") is None
    assert scorers.parse_json_reply('```text\nhi\n```\n```json\n{"a": 2}\n``` note {not json}') == {"a": 2}
    assert scorers.parse_number("1 234,5") == 1234.5 and scorers.parse_number(True) is None \
        and scorers.parse_number(3) == 3.0
    assert scorers.parse_number("1,234.50") == 1234.5 and scorers.parse_number("1.234,50") == 1234.5
    assert scorers.parse_number("1,234,567") == 1234567.0 and scorers.parse_number("1.234.567") == 1234567.0
    assert scorers.parse_number("0,125") == 0.125 and scorers.parse_number("1 234") == 1234.0
    assert scorers.parse_number("1 2") == 1.0 and scorers.parse_number("Chapter 1 2026") == 1.0
    assert scorers.fold("Москва café") == "москва cafe" and scorers.fold("東京 2026!") == "東京 2026"
    assert scorers.similarity("!!!", "???") == 0.0 and scorers.similarity("", "") == 1.0 \
        and scorers.text_similarity("!", "") == 0.0
    assert scorers.match_value("exact", "!!!", {"expect": "???"})[0] == 0.0
    assert scorers.score_reply('{"a": null}', {"type": "json_fields", "fields": {"a": None}})[0] == 100.0
    assert scorers.score_reply('{"a": 1}', {"type": "json_fields", "fields": {"a": None}})[0] == 0.0
    assert scorers.score_reply('{}', {"type": "json_fields", "fields": {"a": None}})[0] == 0.0
    assert yaml_parser.yaml_load('m: {a:"x # y"}') == {"m": {"a": "x # y"}}
    summ = scorers.summarize([{"id": "a", "score": 100, "notes": [], "failed": False, "weight": 3},
                              {"id": "b", "score": 0, "notes": ["x"], "failed": True}], "note")
    assert summ["score"] == 75 and summ["n"] == 2 and summ["failed"] == 1 and summ["notes"][0] == "note"

    # --- suites: placeholders, contract, http / exec / cases / plugin
    vals = suites.placeholder_values({"max_cases": 3}, 'm:"1"', True)
    assert suites.fill_str('{"model": "{model}", "n": {max_cases}, "dry": {dry}}', vals, json_escape=True) == \
        '{"model": "m:\\"1\\"", "n": 3, "dry": true}'
    assert suites.fill_obj({"m": "{model}", "n": "{max_cases}", "d": "{dry}", "l": ["x-{model}"]}, vals) == \
        {"m": 'm:"1"', "n": 3, "d": True, "l": ['x-m:"1"']}
    s_http = {"name": "app", "label": "App", "type": "http", "url": "http://x"}
    assert suites.supports_dry(s_http) and not suites.supports_dry(dict(s_http, body={"model": "{model}"}))
    assert not suites.supports_dry(dict(s_http, method="GET")) \
        and suites.supports_dry(dict(s_http, method="GET", url="http://x?d={dry}"))
    good = {"tasks": {"t": {"score": 120, "n": "3", "notes": ["a"]}}, "cases_hash": "h"}
    out = suites.suite_outcome(s_http, good, 200, "")
    assert out["tasks"]["t"] == {"score": 100.0, "n": 3, "failed": 0, "notes": ["a"]} and out["cases_hash"] == "h"
    assert "error" in suites.suite_outcome(s_http, {"tasks": {"t": {"score": "high"}}}, 200, "")
    assert suites.suite_outcome(s_http, {"skipped": "off"}, 200, "") == {"skipped": "off"}
    assert suites.suite_outcome(dict(s_http, skip_when=[{"matches": "TOKEN", "reason": "no token"}]),
                                {"error": "TOKEN missing"}, 401, "") == {"skipped": "no token"}
    assert "illisible" not in suites.suite_outcome(s_http, None, 500, "boom")["error"]
    calls = []
    real_http, real_docker, real_chat = net.http_req, docker_env.docker, ollama.chat

    def fake_http(url, headers=None, data=None, method=None, timeout=30):
        calls.append((url, headers, json.loads(data) if data else None, method))
        if "timeout" in url:
            return 0, {"X-Timeout": "1"}, b"timed out"
        if "down" in url:
            return 0, {}, b"refused"
        return 200, {}, json.dumps({"tasks": {"x": {"score": 50, "n": 2}}, "cases_hash": "hh"}).encode()

    def fake_docker(*args, **kw):
        calls.append(args)
        if args[0] == "ps":
            return (0, "c1\n", "") if "label=com.docker.compose.service=api" in args else (0, "", "")
        if args[0] == "exec":
            return 0, "log line\n" + json.dumps({"tasks": {"y": {"score": 80, "n": 4, "failed": 1}}}) + "\n", ""
        return 1, "", "?"
    net.http_req, docker_env.docker = fake_http, fake_docker
    try:
        r = suites.run_http_suite(dict(s_http, headers={"Authorization": "Bearer t"}, url="http://x/eval?m={model}"),
                                  "a b:1", dry=True)
        assert r == {"tasks": {"x": {"n": 2}}, "cases_hash": "hh"} and calls[-1][0] == "http://x/eval?m=a%20b%3A1"
        assert calls[-1][2] == {"model": "a b:1", "max_cases": 12, "dry": True} and calls[-1][3] == "POST"
        assert calls[-1][1]["Authorization"] == "Bearer t"
        assert suites.run_http_suite(s_http, "m")["tasks"]["x"]["score"] == 50 and calls[-1][2]["dry"] is False
        assert "skipped" in suites.run_http_suite(dict(s_http, url="http://down"), "m")
        assert "error" in suites.run_http_suite(dict(s_http, url="http://timeout"), "m")
        s_exec = {"name": "e", "label": "E", "type": "exec", "container": {"project": "p", "service": "api"},
                  "command": ["python", "-m", "eval", "--model", "{model}", "--max-cases", "{max_cases}"],
                  "dry_args": ["--cases-only"], "env": {"A": "1"}}
        r = suites.run_exec_suite(s_exec, "m:1", dry=True)
        assert r["tasks"]["y"] == {"n": 4}
        assert calls[-1] == ("exec", "-e", "A=1", "c1", "python", "-m", "eval", "--model", "m:1", "--max-cases",
                             "12", "--cases-only"), calls[-1]
        assert suites.run_exec_suite(s_exec, "m:1")["tasks"]["y"] == {"score": 80.0, "n": 4, "failed": 1, "notes": []}
        assert "--cases-only" not in calls[-1]
        assert "skipped" in suites.run_exec_suite(dict(s_exec, container={"project": "p", "service": "gone"}), "m")
        prep = suites.prepare_suite(s_exec, "m:1")
        assert prep["counts"] == {"y": 4} and prep["hash"] is None
        # cases suite with a fake Ollama
        img = os.path.join(here, "examples", "cases", "red-circle.png")
        s_cases = {"name": "c", "label": "C", "type": "cases", "_dir": here, "cases": [
            {"id": "t1", "task": "extract", "prompt": "Total?", "scorer": "numeric", "expect": 45.2},
            {"id": "t2", "task": "extract", "prompt": "JSON", "weight": 3,
             "fields": {"vendor": "EDF", "total": 45.2}, "schema": {"type": "object"}},
            {"id": "i1", "task": "image", "prompt": "Describe", "images": [img], "scorer": "regex",
             "expect": ["red", "circle"]}]}
        answers = {"Total?": "45,20 €", "JSON": '{"vendor": "edf", "total": 40}', "Describe": "A red square."}

        def fake_chat(model, messages, num_predict, schema=None, timeout=600, options=None):
            user = messages[-1]
            calls.append(("chat", user.get("images"), schema))
            return {"message": {"content": answers[user["content"]]}, "eval_count": 100, "eval_duration": 2e9}
        ollama.chat = fake_chat
        ctx = suites.prepare_suite(s_cases, "m")
        assert ctx["counts"] == {"extract": 2, "image": 1} and len(ctx["hash"]) == 16
        assert ctx["cases"][2]["images"][0].startswith("iVBOR")
        bal = suites.prepare_cases_suite(dict(s_cases, max_cases=2))
        assert bal["counts"] == {"extract": 1, "image": 1}, bal
        r = suites.run_suite(s_cases, "m", ctx)
        assert r["tasks"]["extract"]["score"] == 62.5 and r["tasks"]["image"]["score"] == 50.0, r
        assert r["eval_tokens_per_s"] == 50.0 and r["cases_hash"] == ctx["hash"]
        assert suites.prepare_suite(dict(s_cases, cases=[{"prompt": "x", "scorer": "bogus", "expect": 1}]), "m")["error"]
        assert suites.prepare_suite(dict(s_cases, cases=[{"prompt": "x", "images": ["/nope.png"],
                                                         "scorer": "exact", "expect": 1}]), "m")["error"]
        # paperless plugin, with fake docker (psql) and fake chat
        s_pl = config.build_config({"suites": [{"name": "paperless", "type": "paperless"}]}, environ={})["suites"][0]
        mod = suites.plugin_module(s_pl)
        exp = {"title": "Facture électricité", "tags": ["Énergie", "Maison"], "correspondent": "EDF",
               "document_type": "Facture", "created": "2026-03-14"}
        perfect = {"title": "Facture electricite", "tags": ["energie", "maison"], "correspondent": "edf",
                   "document_type": "facture", "created_date": "2026-03-14"}
        assert mod.score_metadata(suites.plugin_api(), perfect, exp)[0] == 100
        partial = mod.score_metadata(suites.plugin_api(), {"title": "Facture EDF mars", "tags": ["Maison"],
                                                           "correspondent": "Engie", "document_type": "Facture",
                                                           "created_date": "2026-03-01"}, exp)[0]
        assert 30 < partial < 80, partial
        assert mod.score_metadata(suites.plugin_api(), None, exp)[0] == 0
        assert scorers.text_similarity("FACTURE n° 12\nTotal : 45,20 €", "facture n 12 total 45 20") == 1
        assert 0.4 < scorers.text_similarity("un deux trois quatre", "un deux cinq six") < 0.6
        rows = {"columns": ["id", "deleted_at"],
                "meta": [{"id": 7, "title": exp["title"], "content": "Facture EDF " * 20, "created": exp["created"],
                          "correspondent": "EDF", "document_type": "Facture", "tags": exp["tags"]}],
                "ocr": [], "vocab": {"tags": ["Énergie", "Maison"], "correspondents": ["EDF"], "types": ["Facture"]}}
        pl_sqls = []

        def pl_docker(*args, **kw):
            calls.append(args)
            if args[0] == "ps":
                return 0, ("db1\n" if "paperless-db" in str(args) or not rows["ocr"] else ""), ""
            sql = kw.get("input") or ""
            pl_sqls.append(sql)
            key = ("columns" if "information_schema" in sql else "vocab" if "json_build_object" in sql
                   else "ocr" if "mime_type IN" in sql else "meta")
            return 0, json.dumps(rows[key]), ""
        docker_env.docker = pl_docker
        ollama.chat = lambda model, messages, num_predict, schema=None, timeout=600, options=None: {
            "message": {"content": json.dumps(perfect)}, "eval_count": 10, "eval_duration": 1e9}
        ctx = suites.prepare_suite(s_pl, "m")
        assert ctx["counts"] == {"metadata": 1, "ocr": 0} and len(ctx["hash"]) == 16, ctx
        ocr_sql = next(q for q in pl_sqls if "mime_type IN" in q)
        assert "NOT EXISTS" in ocr_sql and "md5(d.id::text)" in ocr_sql
        rows["ocr"] = [{"id": 9, "filename": "a.png", "mime_type": "image/png", "content": "x" * 60}]
        ctx_no_web = suites.prepare_suite(s_pl, "m")
        assert ctx_no_web["counts"] == {"metadata": 1, "ocr": 0}, ctx_no_web
        rows["ocr"] = []
        r = suites.run_suite(s_pl, "m", ctx)
        assert r["tasks"]["metadata"]["score"] == 100 and "ocr" not in r["tasks"], r
        # a crashing plugin is an error result, not a crash
        assert "error" in suites.run_suite(s_pl, "m", {"metadata": None})
    finally:
        net.http_req, docker_env.docker, ollama.chat = real_http, real_docker, real_chat

    # --- idle probes
    assert ollama.busy_match({"number_above": 0}, 0, "3\n") and not ollama.busy_match({"number_above": 0}, 0, "0")
    assert not ollama.busy_match({"number_above": 0}, 1, "3")
    assert ollama.busy_match({"matches": r"\bffmpeg\b"}, 0, "ARGS\nffmpeg -i x") \
        and not ollama.busy_match(None, 1, "")
    assert ollama.busy_match(None, 0, "")
    assert ollama.busy_match(None, 200, '{"busy": true}', http=True) \
        and not ollama.busy_match(None, 200, '{"busy": 0}', http=True)
    assert ollama.busy_match({"json_field": "state", "equals": "running"}, 200, '{"state": "running"}', http=True)
    assert ollama.busy_match({"status": 423}, 423, "", http=True) \
        and not ollama.busy_match({"status": 423}, 200, "", http=True)
    assert ollama.busy_match({"status": 423, "json_field": "busy"}, 423, '{"busy": true}', http=True)
    assert not ollama.busy_match({"number_over": 0}, 0, "0") and not ollama.busy_match({"equals": "x"}, 200, "{}")
    _expect_error(config.build_config, {"idle": {"probes": [{"type": "http", "url": "http://x", "busy_when": {"bad": 1}}]}},
                  {}, contains="unknown")
    _expect_error(config.build_config,
                  {"idle": {"probes": [{"type": "http", "url": "http://x", "busy_when": {"equals": 1}}]}},
                  {}, contains="json_field")
    _expect_error(config.build_config, {"ollama": {"gpu_memory": {"mode": "auto", "container": 123}}},
                  {}, contains="container")

    # --- decision
    config.configure(config.build_config({"suites": [{"name": "popote", "type": "http", "url": "u"},
                                                     {"name": "tricouture", "type": "http", "url": "u"},
                                                     {"name": "paperless", "type": "http", "url": "u"}]},
                                         environ={}))

    def res(popote, tri, tps=40, paperless=None, fit=True):
        sdict = {"popote": {"tasks": {t: {"score": v, "n": 3, "failed": 0} for t, v in popote.items()}},
                 "tricouture": {"tasks": {t: {"score": v, "n": 3, "failed": 0} for t, v in tri.items()}},
                 "paperless": paperless or {"skipped": "absent"}}
        r = {"model": "m", "suites": sdict, "speed": {"tokens_per_s": tps}}
        if not fit:
            r["reason"] = "60 % on the GPU only"
        return r
    inc = res({"extraction": 70, "nutrition": 60}, {"label": 50, "pieces": 70})
    better = res({"extraction": 80, "nutrition": 70}, {"label": 60, "pieces": 70})
    assert engine.verdict(inc, better, 5, 3, 0.6)[0] == "recommended"
    cmp = engine.compare(inc, better)
    assert cmp["incumbent_total"] == 62.5 and cmp["total"] == 70.0 and cmp["delta"] == 7.5
    assert cmp["suites"]["popote"]["delta"] == 10.0 and cmp["tasks"]["tricouture/pieces"] == 0
    regress = res({"extraction": 95, "nutrition": 95}, {"label": 70, "pieces": 60})
    v, why = engine.verdict(inc, regress, 5, 3, 0.6)
    assert v == "rejected" and "tricouture/pieces" in why, why
    assert engine.verdict(inc, res({"extraction": 72, "nutrition": 62}, {"label": 52, "pieces": 71}), 5, 3, 0.6)[0] == "rejected"
    v, why = engine.verdict(inc, res({"extraction": 90, "nutrition": 90}, {"label": 90, "pieces": 90}, tps=20), 5, 3, 0.6)
    assert v == "rejected" and "slow" in why
    v, why = engine.verdict(inc, res({"extraction": 90, "nutrition": 90}, {"label": 90, "pieces": 90}, tps=0.0), 5, 3, 0.6)
    assert v == "rejected" and "slow" in why
    # Asymmetric task failures (error or 100% failed) must reject the candidate.
    asym = res({"extraction": 95, "nutrition": 95}, {})
    asym["suites"]["tricouture"] = {"error": "timeout"}
    v, why = engine.verdict(inc, asym, 5, 3, 0.6)
    assert v == "rejected" and "failed on tricouture" in why, why
    all_err = {"model": "m",
               "suites": {"popote": {"error": "boom"}, "tricouture": {"tasks": {"label": {"score": 0, "n": 2, "failed": 2}}}}}
    v, why = engine.verdict(inc, all_err, 5, 3, 0.6)
    assert v == "rejected" and "failed on" in why, why
    assert engine.verdict(inc, res({"extraction": 99}, {"label": 99}, fit=False))[0] == "rejected"
    half = res({"extraction": 80, "nutrition": 70}, {})
    half["suites"]["tricouture"] = {"skipped": "stopped"}
    assert engine.compare(inc, half)["delta"] == 10.0
    failed = {"suites": {"popote": {"tasks": {"x": {"score": 0, "n": 3, "failed": 3}}}, "tricouture": {"error": "x"}}}
    assert engine.all_failed(failed) and not engine.all_failed(inc)
    assert engine.total_score({"a": {"x": 50, "y": 100}, "b": {"z": 25}}, {"a": ["x", "y"], "b": ["z"]}, {}) == 50.0
    assert engine.total_score({"a": {"x": 100}, "b": {"z": 0}}, {"a": ["x"], "b": ["z"]}, {"a": 3, "b": 1}) == 75.0
    assert engine.total_score({"a": {"x": 100}}, {"a": ["x"]}, {"a": 0}) is None
    assert ollama.capability_reason(["completion"]) == "does not read images"
    assert ollama.capability_reason(["vision"]) == "not a text generation model"
    assert ollama.capability_reason(["completion", "vision", "tools"]) is None
    # measure_fit must reject size==0 entries and gpu_memory auto selects docker when container set.
    real_ol, real_shutil_which, real_dock = ollama.ollama, shutil.which, docker_env.docker
    try:
        gen_called = [False]

        def fake_zero_ol(p, b=None, method=None, timeout=60):
            if p == "/api/generate":
                gen_called[0] = True
                return {"done": True}
            if p == "/api/ps":
                return {"models": [{"name": "m:1", "size": 0, "size_vram": 0}]} if gen_called[0] else {"models": []}
            return {}
        ollama.ollama = fake_zero_ol
        try:
            ollama.measure_fit("m:1", sleep=lambda _: None)
            raise AssertionError("zero size entry should fail")
        except ollama.OllamaError:
            pass
        shutil.which = lambda _: None
        config.configure(config.build_config({"ollama": {"gpu_memory": {"mode": "auto", "container": "ol"}}},
                                             environ={}))
        docker_env.docker = lambda *a, **kw: (0, "ol1\n", "") if a[0] == "ps" else (0, "100, 10240\n", "")
        assert ollama.gpu_memory_mib() == (100, 10240)
    finally:
        ollama.ollama, shutil.which, docker_env.docker = real_ol, real_shutil_which, real_dock

    # --- signed links
    config.configure(config.build_config({"secret": "test"}, environ={}))
    st = {"used": {}}
    tok = state.make_token("adopt", "qwen3.5:14b", "abc", ttl_days=2)
    data = state.check_token(tok, st)
    assert data["m"] == "qwen3.5:14b" and data["x"] == "abc" and data["a"] == "adopt"
    assert time.time() + 86400 < data["e"] <= time.time() + 2 * 86400 + 5
    assert state.check_token(tok[:-2] + "AA", st) is None
    st["used"][data["n"]] = data["e"]
    assert state.check_token(tok, st) is None                 # single use
    config.configure(config.build_config({"secret": "other"}, environ={}))
    assert state.check_token(state.make_token("ignore", "x"), {"used": {}})["a"] == "ignore"
    assert state.check_token(tok, {"used": {}}) is None       # other secret

    # --- .env files, adopt targets, rollback, concurrency & wait_healthy
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, ".env")
        with open(path, "w") as f:
            f.write("# model\nOLLAMA_MODEL=gemma4:12b   # comment\nexport OTHER='a b'\nLAST=1")
        assert docker_env.read_env(path) == {"OLLAMA_MODEL": "gemma4:12b", "OTHER": "a b", "LAST": "1"}
        assert docker_env.set_env_values(path, {"OLLAMA_MODEL": "qwen3.5:14b", "NEW": "x"}) == ["OLLAMA_MODEL", "NEW"]
        text = open(path).read()
        assert "OLLAMA_MODEL=qwen3.5:14b\n" in text and text.endswith("LAST=1\nNEW=x\n") and "# model" in text
        assert "gemma4:12b" in open(os.path.join(tmp, ".env.modelwatch.bak")).read()
        assert docker_env.set_env_values(path, {"OLLAMA_MODEL": "qwen3.5:14b"}) == []
        assert docker_env.set_env_values(path, {"OTHER": "c"}) == ["OTHER"] and "export OTHER=c\n" in open(path).read()
        for app, line in (("popote", "OLLAMA_MODEL=gemma4:12b\n"), ("tricouture", "OLLAMA_CHAT_MODEL=qwen3:8b\n"),
                          ("paperless", "PAPERLESS_GPT_LLM_MODEL=gemma4:12b\n")):
            os.makedirs(os.path.join(tmp, app))
            with open(os.path.join(tmp, app, ".env"), "w") as f:
                f.write(line)
        config.configure(config.build_config({"current_model": "gemma4:12b", "adopt": {"targets": [
            {"name": "popote", "env_file": f"{tmp}/popote/.env", "keys": ["OLLAMA_MODEL"]},
            {"name": "paperless", "env_file": f"{tmp}/paperless/.env",
             "keys": ["PAPERLESS_GPT_LLM_MODEL", "PAPERLESS_AI_LLM_MODEL"]},
            {"name": "tricouture", "env_file": f"{tmp}/tricouture/.env", "keys": ["OLLAMA_CHAT_MODEL"]},
            {"name": "absent", "env_file": f"{tmp}/absent/.env", "keys": ["X"]}]}}, environ={}))
        models = docker_env.target_models()
        assert set(models) == {"popote", "paperless", "tricouture"} and docker_env.incumbent_model(models) == "gemma4:12b"
        assert models["paperless"]["PAPERLESS_AI_LLM_MODEL"] == "gemma4:12b"     # missing key: current_model
        assert docker_env.divergences(models, "gemma4:12b") == ["tricouture/OLLAMA_CHAT_MODEL=qwen3:8b"]
        # adopt + rollback on these files (Ollama, docker and notifications faked)
        config.configure(dict(config.CFG, state_file=os.path.join(tmp, "state.json"), secret="s"))
        sent = []
        real_o = {k: getattr(ollama, k) for k in ("local_models", "pull", "unload")}
        real_n = net.notify
        real_r = engine.recreate_services
        ollama.local_models = lambda: {"gemma4:12b": "d1", "qwen3.5:14b": "d2"}
        ollama.pull = lambda m: None
        ollama.unload = lambda m: None
        net.notify = lambda *a, **k: sent.append((a, k))
        engine.recreate_services = lambda *_a: (["popote/backend"], [])
        try:
            assert engine.run_adopt("qwen3.5:14b", "test") is True
            assert all(docker_env.read_env(f"{tmp}/{a}/.env")[k] == "qwen3.5:14b" for a, k in (
                ("popote", "OLLAMA_MODEL"), ("paperless", "PAPERLESS_AI_LLM_MODEL"),
                ("tricouture", "OLLAMA_CHAT_MODEL")))
            st = state.load_state()
            assert st["adoptions"][0]["ok"] and engine.rollback_target(st) == "gemma4:12b"
            assert engine.rollback_target(st, "qwen3.5:14b") == "gemma4:12b" and engine.rollback_target(st, "other:1") is None
            assert sent[-1][1]["event"] == "adopted" and "/rollback/" in sent[-1][0][4][0]["url"]
            assert engine.run_adopt("gemma4:12b", "test", rollback=True)
            assert docker_env.read_env(f"{tmp}/popote/.env")["OLLAMA_MODEL"] == "gemma4:12b"
            st = state.load_state()
            assert st["ignored"]["qwen3.5:14b"] == "d2" and engine.rollback_target(st) is None
            assert sent[-1][1]["event"] == "reverted"
            # Clean-up of what modelwatch pulled: only its own downloads, never a
            # model in use, active_model, or a pending recommendation; adopted ones are yours.
            assert "qwen3.5:14b" not in state.load_state()["pulled"]
            installed = {"gemma4:12b": "d1", "qwen3.5:14b": "d2", "left:1b": "d3", "rec:4b": "d4", "mine:7b": "d5",
                         "active:3b": "d6"}
            deleted, real_ollama = [], ollama.ollama

            def fake_ollama(path, body=None, method=None, timeout=60):
                assert path == "/api/delete" and method == "DELETE"
                deleted.append(body["model"])
                installed.pop(body["model"], None)
                return {}
            ollama.local_models = lambda: dict(installed)
            ollama.ollama = fake_ollama
            try:
                for m in ("left:1b", "rec:4b", "gone:2b", "gemma4:12b", "active:3b"):
                    ollama.mark_pulled(m)
                state.update_state(lambda st: st.__setitem__("recommendation", {"model": "rec:4b", "status": "pending"}))
                state._progress["active_model"] = "active:3b"
                engine.ignore_model("active:3b")
                assert "active:3b" in installed
                state._progress.clear()
                assert sorted(ollama.cleanup_pulled()) == ["active:3b", "left:1b"], deleted
                assert set(state.load_state()["pulled"]) == {"rec:4b", "gemma4:12b"}, state.load_state()["pulled"]
                engine.ignore_model("rec:4b")                                # ignored: deleted at once
                assert deleted[-1] == "rec:4b" and sorted(deleted) == ["active:3b", "left:1b", "rec:4b"] \
                    and "mine:7b" in installed and "gemma4:12b" in installed
                assert set(state.load_state()["pulled"]) == {"gemma4:12b"}   # in use by your apps: kept
            finally:
                ollama.ollama = real_ollama
            # Failed adopt must preserve pending recommendation and reject rollback_target.
            state.update_state(lambda s: s.__setitem__("recommendation", {"model": "cand:7b", "status": "pending"}))
            engine.recreate_services = lambda *_a: ([], ["worker: container not found"])
            assert engine.run_adopt("cand:7b", "test") is True
            st = state.load_state()
            assert not st["adoptions"][0]["ok"] and st["recommendation"]["status"] == "pending"
            assert engine.rollback_target(st) is None
        finally:
            for k, v in real_o.items():
                setattr(ollama, k, v)
            net.notify = real_n
            engine.recreate_services = real_r
        # Crash-looping container rejected by wait_healthy, synchronous _start lock check
        real_find, real_cs = docker_env.find_container, docker_env.container_state
        polls = [0]

        def crash_state(cid):
            polls[0] += 1
            return {"Running": True, "StartedAt": f"t{polls[0]}", "Pid": polls[0]}
        docker_env.find_container = lambda s, running=False: "cid1"
        docker_env.container_state = crash_state
        try:
            config.configure(dict(config.CFG, adopt=dict(config.CFG["adopt"], health_timeout=0.05, settle_seconds=0)))
            assert not docker_env.wait_healthy("svc", sleep=lambda _: None)
        finally:
            docker_env.find_container, docker_env.container_state = real_find, real_cs
        ev = threading.Event()

        def fake_start_job(_locked=False):
            try:
                ev.wait(2)
            finally:
                state._run_lock.release()
        assert server._start(fake_start_job)
        assert not server._start(lambda _locked=False: None)
        ev.set()
        while state._run_lock.locked():
            time.sleep(0.01)
        state._progress.clear()
    assert docker_env.full_name("gemma4") == "gemma4:latest" and docker_env.full_name("a/b:c") == "a/b:c"
    assert docker_env.split_ref("localhost:5000/org/embed") == ("localhost:5000/org/embed", "latest")
    assert docker_env.split_ref("localhost:5000/org/model:q4") == ("localhost:5000/org/model", "q4")
    assert ollama.norm_digest("sha256:ab") == "ab" and ollama.norm_digest("ab") == "ab"

    # --- state migration (home-server model-watch state -> v4)
    old = {"fit_version": 3, "ignored": {"x:1": "*"},
           "results": {"m@d": {"apps": {"popote": {"tasks": {}}}, "verdict": "rejeté",
                               "compare": {"apps": {"popote": {"delta": 1}}}}},
           "runs": [{"incumbent_result": {"apps": {}, "verdict": "en place"},
                     "candidates": [{"apps": {"paperless": {}}, "verdict": "recommandé"}]}]}
    st = state.migrate_state(json.loads(json.dumps(old)))
    assert st["version"] == config.STATE_VERSION and st["ignored"] == {"x:1": "*"}
    assert st["results"]["m@d"]["suites"] == {"popote": {"tasks": {}}} and st["results"]["m@d"]["verdict"] == "rejected"
    assert st["results"]["m@d"]["compare"]["suites"]["popote"]["delta"] == 1
    assert st["runs"][0]["incumbent_result"]["verdict"] == "current"
    assert st["runs"][0]["candidates"][0] == {"suites": {"paperless": {}}, "verdict": "recommended"}
    st = state.migrate_state({"intrinsic": {"a": {"reason": "60 % sur le GPU seulement"}}, "results": {"x": {}}})
    assert st["intrinsic"] == {} and st["results"] == {} and st["fit_version"] == 3

    # --- discovery on recorded pages
    config.configure(config.build_config({}, environ={}))

    def page(name):
        with open(os.path.join(here, "fixtures", name), encoding="utf-8") as f:
            return f.read()
    found = discovery.parse_library_html(page("ollama-search-vision.html"))
    assert [f["name"] for f in found] == ["qwen3.5", "llama4", "gemma4"], found
    assert found[0]["caps"] == ["vision", "tools", "thinking"] and found[0]["sizes"] == ["4b", "14b", "32b"]
    assert found[0]["pulls"] == 812000, found[0]
    lib = discovery.parse_library_html(page("ollama-library.html"))
    assert [f["name"] for f in lib if discovery.wants_family(f)] == ["qwen3.5", "mistral-small3.2"]
    assert discovery.parse_library_html('<a href="/library/foo">x</a><a href="/library/bar">') == [
        {"name": "foo", "caps": [], "sizes": [], "pulls": None},
        {"name": "bar", "caps": [], "sizes": [], "pulls": None}]
    assert discovery.parse_pulls("812K") == 812000 and discovery.parse_pulls("1.2M") == 1200000
    assert discovery.parse_pulls("12,345") == 12345 and discovery.parse_pulls("?") is None
    fams, _n = discovery.discover_families(lambda url: (200, {}, (
        '<li x-test-model><a href="/library/obscure"></a><span x-test-pull-count>900</span></li>'
        '<li x-test-model><a href="/library/popular"></a><span x-test-pull-count>2M</span></li>'
        '<li x-test-model><a href="/library/middle"></a><span x-test-pull-count>50K</span></li>').encode()))
    order = [f["name"] for f in sorted(fams, key=lambda f: f["rank"])]
    assert order[:len(config.DEFAULT_FAMILIES)] == config.DEFAULT_FAMILIES and order[-2:] == ["popular", "middle"], order
    assert "obscure" not in order and all("vision" in f["caps"] for f in fams if f["source"] == "ollama.com")
    # o=newest interleaves brand-new models with popular ones
    fams_new, _ = discovery.discover_families(lambda url: (200, {}, (
        ('<li x-test-model><a href="/library/brandnew"></a><span x-test-pull-count>3K</span></li>' if "newest" in url
         else '<li x-test-model><a href="/library/oldgiant"></a><span x-test-pull-count>9M</span></li>'
              '<li x-test-model><a href="/library/older2"></a><span x-test-pull-count>5M</span></li>').encode())))
    new_order = [f["name"] for f in sorted((f for f in fams_new if f["source"] == "ollama.com"), key=lambda f: f["rank"])]
    assert new_order[:3] == ["oldgiant", "brandnew", "older2"], new_order
    assert discovery.parse_library_html("<html>nothing</html>") == []
    tags = discovery.parse_tags_html(page("ollama-tags.html"), "gemma4")
    assert tags == ["latest", "e4b", "12b", "12b-it-qat", "12b-it-q8_0", "12b-it-fp16", "27b"], tags
    assert discovery.plausible_tags(tags) == ["e4b", "12b", "12b-it-qat", "27b"]
    assert discovery.plausible_tags(["7b-q8_0", "14b-q8_0"], budget_gb=9.5) == ["7b-q8_0"]
    assert discovery.plausible_tags(["12b-it-q8_0", "12b-it-fp16"], budget_gb=24.0) == ["12b-it-q8_0", "12b-it-fp16"]
    assert discovery.plausible_tags(["mini", "latest"]) == ["mini"]
    assert discovery.size_rank("16x17b") == 272.0 and discovery.size_rank("500m") == 0.5 and discovery.size_rank("a3b") == 3.0
    assert discovery.size_bucket("e4b") != discovery.size_bucket("4b")
    assert discovery.plausible_tags(["9b", "9b-nvfp4", "9b-fp8", "9b-mlx"]) == ["9b"]
    fit = {"size": int(8.1 * config.GIB), "size_vram": int(7.2 * config.GIB), "size_gb": 8.1, "vram_gb": 8.5,
           "gpu_pct": 89, "free_gb": 9.6}
    assert ollama.offload_reason(fit) == "only 89 % on the GPU (7.2 GB of 8.1 GB, 9.6 GB free before loading)", \
        ollama.offload_reason(fit)
    config.configure(config.build_config({"ui": {"language": "fr"}}, environ={}))
    assert ollama.offload_reason(fit) == "89 % sur le GPU seulement (7,2 Go sur 8,1 Go, 9,6 Go libres avant chargement)"
    assert "1er du mois" in config.schedule_label("1 04:00")
    config.configure(config.build_config({"discovery": {"per_family": 1, "hf_search": 0}}, environ={}))

    d = config.CFG["discovery"]
    pages = {d["search_pages"][0]: page("ollama-search-vision.html"), d["search_pages"][1]: page("ollama-library.html"),
             f"{d['site']}/library/gemma4/tags": page("ollama-tags.html")}

    def fetch(url):
        return (200, {}, pages[url].encode()) if url in pages else (404, {}, b"")
    sizes = {"gemma4:12b": 8.1, "gemma4:12b-it-qat": 7.4, "gemma4:e4b": 3.2, "gemma4:27b": 17.0,
             "qwen3.5:4b": 3.4, "qwen3.5:14b": 8.4, "qwen3.5:32b": 20.0, "mistral-small3.2:24b": 15.0,
             "llama4:16x17b": 9.9}

    def man(name, tag):
        gb = sizes.get(f"{name}:{tag}")
        return (f"d-{name}-{tag}", int(gb * config.GIB)) if gb else None
    st_disc = {"ignored": {}, "intrinsic": {}, "results": {}}
    picked, seen, notes = discovery.discover(st_disc, "h1", "gemma4:12b", fetch, man, limit=3)
    assert [c["model"] for c in picked] == ["gemma4:12b-it-qat", "qwen3.5:14b"], picked
    assert not notes
    # Digest deduplication in-loop: installed alias must not clobber another variant in the same size bucket.
    pages_alias = dict(pages)
    pages_alias[f"{d['site']}/library/gemma4/tags"] = (
        '<a href="/library/gemma4:12b"></a><a href="/library/gemma4:12b-it-q4_K_M"></a>'
        '<a href="/library/gemma4:12b-it-qat"></a>')

    def man_alias(name, tag):
        if name == "gemma4" and tag in ("12b", "12b-it-q4_K_M"):
            return ("d-gemma4-12b", int(8.1 * config.GIB))
        return man(name, tag)
    picked_al, seen_al, _ = discovery.discover(st_disc, "h1", "gemma4:12b",
                                               lambda u: (200, {}, pages_alias[u].encode()) if u in pages_alias else (404, {}, b""),
                                               man_alias, limit=3, installed={"d-gemma4-12b": "gemma4:12b"})
    assert picked_al[0]["model"] == "gemma4:12b-it-qat", (picked_al, seen_al)
    assert any(s["model"] == "gemma4:12b-it-q4_K_M" and "same model" in s["skip"] for s in seen_al)
    # A model present in `installed` under its own name must not be skipped as "same model as itself".
    picked_self, _seen_self, _ = discovery.discover(st_disc, "h1", "gemma4:12b", fetch, man, limit=3,
                                                    installed={"d-gemma4-12b": "gemma4:12b", "d-qwen3.5-14b": "qwen3.5:14b"})
    assert "qwen3.5:14b" in [c["model"] for c in picked_self], picked_self
    _p_ign, seen_ign, _ = discovery.discover({"ignored": {"qwen3.5:14b": "*"}, "intrinsic": {}, "results": {}},
                                             "h1", "gemma4:12b", fetch, man, limit=3,
                                             installed={"d-gemma4-12b": "gemma4:12b", "d-qwen3.5-14b": "qwen3.5:14b"})
    assert {s["model"]: s["skip"] for s in seen_ign}.get("qwen3.5:14b") == "ignored", seen_ign
    d["per_family"] = 3     # several sizes per family
    picked, _seen, _n = discovery.discover(st_disc, "h1", "gemma4:12b", fetch, man, limit=10)
    models = [c["model"] for c in picked]
    assert "gemma4:e4b" in models and "qwen3.5:4b" in models, models
    d["per_family"] = 1
    # Too new for this Ollama: skipped before pulling, the next one takes the slot.
    # "-cloud" tags run on Ollama's servers: a tiny manifest, nothing to measure here.
    assert discovery.plausible_tags(["20b-cloud", "1t-cloud", "cloud", "8b"]) == ["8b"]
    assert ollama.version_tuple("v0.40.13") == (0, 40, 13) and ollama.needs_newer("0.40.13", "0.40.10")
    assert not ollama.needs_newer("0.40.13", "0.41.0") and not ollama.needs_newer("0.40.13", None)
    assert ollama.required_ollama("model requires ollama version v0.40.13 or newer (current version is v0.40.10)") == "0.40.13"
    qurl = discovery.manifest_url("qwen3.5", "14b")

    def fetch_req(url):
        if url == qurl:
            return 200, {}, json.dumps({"config": {"digest": "sha256:cfg"}}).encode()
        if url == qurl.rsplit("/manifests/", 1)[0] + "/blobs/sha256:cfg":
            return 200, {}, b'{"requires": "0.40.13"}'
        return fetch(url)
    st_new = {"ignored": {}, "intrinsic": {}, "results": {}, "ollama_version": "0.40.10"}
    picked, seen, _n = discovery.discover(st_new, "h1", "gemma4:12b", fetch_req, man, limit=3)
    assert "qwen3.5:14b" not in [c["model"] for c in picked], picked
    assert any(x["model"] == "qwen3.5:14b" and x.get("need_ollama") == "0.40.13" for x in seen), seen
    st_new["ollama_version"] = "0.40.13"
    picked, seen, _n = discovery.discover(st_new, "h1", "gemma4:12b", fetch_req, man, limit=3)
    assert "qwen3.5:14b" in [c["model"] for c in picked], picked
    # model_requires uses cached config_digest without re-fetching manifest
    req_calls = []

    def fetch_cfg_cached(url):
        req_calls.append(url)
        if "/blobs/sha256:cached" in url:
            return 200, {}, b'{"requires": "0.45.0"}'
        return 404, {}, b""
    assert discovery.model_requires("qwen3.5", "14b", fetch_cfg_cached, config_digest="sha256:cached") == "0.45.0"
    assert len(req_calls) == 1
    # Remembered after a failed pull, retried once Ollama is updated.
    st_new["needs_ollama"] = {"x:1b@d": "0.40.13"}
    st_new["ollama_version"] = "0.40.10"
    assert "0.40.13" in discovery.skip_reason(st_new, "h1", "x:1b", "d", config.GIB)
    st_new["ollama_version"] = "0.41.0"
    assert discovery.skip_reason(st_new, "h1", "x:1b", "d", config.GIB) is None
    # ollama.com lists read page after page, until a page brings nothing new.
    lst = d["search_pages"][0]
    blk = '<li x-test-model><a href="/library/{0}">{0}</a></li>'
    paged = {lst: blk.format("m1") + blk.format("m2"), discovery._page_url(lst, 2): blk.format("m3"),
             discovery._page_url(lst, 3): blk.format("m3")}
    got = [(pos, [f["name"] for f in found]) for u, pos, found in
           discovery._site_pages(lambda u: (200, {}, paged[u].encode()) if u in paged else (404, {}, b""), [])
           if u == lst]
    assert got == [(0, ["m1", "m2"]), (2, ["m3"])], got
    # Hugging Face: most downloaded & trending GGUF repos (multiple pipelines + mmproj checks).
    d["hf_search"] = 5
    hf_list = [{"id": "a/vl-7B-GGUF", "downloads": 9000, "tags": ["base_model:quantized:org/VL-7B"]},
               {"id": "b/VL-7B-GGUF", "downloads": 8000, "tags": ["base_model:quantized:org/VL-7B"]},
               {"id": "c/huge-72B-GGUF", "downloads": 7000, "tags": []},
               {"id": "d/tiny-2b-gguf", "downloads": 50, "tags": []},
               {"id": "e/small-4B-GGUF", "downloads": 3000, "tags": []}]
    hf_urls = []

    def fetch_hf(url):
        if url.startswith(d["hf_api"] + "/api/models?"):
            hf_urls.append(url)
            assert "library=gguf" in url, url
            return 200, {}, json.dumps(hf_list if "image-text-to-text" in url and "sort=downloads" in url else []).encode()
        return fetch(url)
    fams = discovery.hf_families(fetch_hf, [])
    assert any("pipeline_tag=image-text-to-text" in u for u in hf_urls)
    assert any("pipeline_tag=any-to-any" in u for u in hf_urls)
    assert any("pipeline_tag=" not in u and "sort=trendingScore" in u for u in hf_urls)
    assert [f["name"] for f in fams] == ["hf.co/a/vl-7B-GGUF", "hf.co/b/VL-7B-GGUF", "hf.co/e/small-4B-GGUF"], fams

    def sib(*names):
        return [{"rfilename": n} for n in names]
    assert discovery.hf_quants({"siblings": sib("m-Q8_0.gguf", "mmproj-Q4_0.gguf", "m-Q6_K_L.gguf")}) == (["Q8_0"], True)
    hf_pop = [{"id": "p/old-4B-GGUF", "downloads": 5000, "tags": [],
               "siblings": sib("old-4B-Q4_K_M.gguf", "mmproj-old-f16.gguf")},
              {"id": "p/noproj-4B-GGUF", "downloads": 4000, "tags": [], "siblings": sib("noproj-4B-Q4_K_M.gguf")},
              {"id": "p/f32only-4B-GGUF", "downloads": 3000, "tags": [],
               "siblings": sib("f32only-4B-F32.gguf", "mmproj-f32only.gguf")},
              {"id": "t/new-8B-GGUF", "downloads": 40, "tags": [],
               "siblings": sib("new-8B-Q4_K_M.gguf", "mmproj-new.gguf")}]
    hf_trend = [{"id": "t/new-8B-GGUF", "downloads": 40, "tags": [],
                 "siblings": sib("new-8B-IQ4_XS.gguf", "new-8B-Q4_K_M.gguf", "mmproj-new-bf16.gguf")},
                {"id": "p/old-4B-GGUF", "downloads": 5000, "tags": [], "siblings": []}]

    def fetch_two(url):
        if "sort=downloads" in url and "image-text-to-text" in url:
            return 200, {}, json.dumps(hf_pop).encode()
        if "sort=trendingScore" in url and "image-text-to-text" in url:
            assert "expand%5B%5D=siblings" in url, url
            return 200, {}, json.dumps(hf_trend).encode()
        if "/api/models?" in url:
            return 200, {}, b"[]"
        return 404, {}, b""
    fams = discovery.hf_families(fetch_two, [])
    assert [(f["name"], f["quants"]) for f in fams] == [
        ("hf.co/p/old-4B-GGUF", ["Q4_K_M"]), ("hf.co/t/new-8B-GGUF", ["Q4_K_M", "IQ4_XS"])], fams
    sizes.update({"hf.co/a/vl-7B-GGUF:Q8_0": 7.4, "hf.co/a/vl-7B-GGUF:Q4_K_M": 4.5,
                  "hf.co/e/small-4B-GGUF:Q8_0": 4.2, "hf.co/e/small-4B-GGUF:IQ4_XS": 2.2,
                  "hf.co/b/VL-7B-GGUF:Q4_K_M": 4.5})
    d["per_family"] = 3
    picked, seen, _n = discovery.discover({"ignored": {}, "intrinsic": {}, "results": {}}, "h1", "gemma4:12b",
                                          fetch_hf, man, limit=20)
    models = [c["model"] for c in picked]
    assert "hf.co/a/vl-7B-GGUF:Q8_0" in models and "hf.co/e/small-4B-GGUF:Q8_0" in models, models
    assert "hf.co/b/VL-7B-GGUF:Q4_K_M" not in models, models    # same base_model covered by a/vl-7B-GGUF
    # When HF best quant is already evaluated, must NOT step down to worse quants on next run!
    st_hf_done = {"ignored": {}, "intrinsic": {},
                  "results": {"hf.co/t/new-8B-GGUF:Q4_K_M@d-hf.co/t/new-8B-GGUF-Q4_K_M": {"case_hash": "h1", "suites": {"s": {}}}}}
    sizes.update({"hf.co/t/new-8B-GGUF:Q4_K_M": 5.0, "hf.co/t/new-8B-GGUF:IQ4_XS": 4.5})
    picked_hf, _seen_hf, _ = discovery.discover(st_hf_done, "h1", "gemma4:12b", fetch_two, man, limit=40)
    assert not any(c["model"].startswith("hf.co/t/new-8B-GGUF:") for c in picked_hf), picked_hf
    # Every family's first size before any family's second size.
    firsts = [c.get("nth", 0) for c in picked]
    assert firsts == sorted(firsts), picked
    # A 20B model: its 4-bit files are too big, the best 3-bit one that fits is tried.
    mid = [{"id": "g/mid-20B-GGUF", "downloads": 5000, "tags": [],
            "siblings": sib("mid-20B-Q4_K_M.gguf", "mid-20B-UD-Q3_K_XL.gguf", "mid-20B-Q3_K_M.gguf",
                            "mid-20B-IQ3_XXS.gguf", "mmproj-mid-f16.gguf")}]
    sizes.update({"hf.co/g/mid-20B-GGUF:Q4_K_M": 11.5, "hf.co/g/mid-20B-GGUF:UD-Q3_K_XL": 9.2,
                  "hf.co/g/mid-20B-GGUF:Q3_K_M": 8.2, "hf.co/g/mid-20B-GGUF:IQ3_XXS": 7.0})
    fams = discovery.hf_families(lambda u: (200, {}, json.dumps(mid).encode()) if "/api/models?" in u else fetch(u), [])
    assert fams and fams[0]["quants"] == ["Q4_K_M", "UD-Q3_K_XL", "Q3_K_M", "IQ3_XXS"], fams
    picked, seen, _n = discovery.discover({"ignored": {}, "intrinsic": {}, "results": {}}, "h1", "gemma4:12b",
                                          lambda u: (200, {}, json.dumps(mid).encode()) if "/api/models?" in u else fetch(u),
                                          man, limit=40)
    assert "hf.co/g/mid-20B-GGUF:Q3_K_M" in [c["model"] for c in picked], picked
    d["per_family"], d["hf_search"] = 1, 0
    st_disc["results"]["qwen3.5:14b@d-qwen3.5-14b"] = {"case_hash": "h1", "suites": {"s": {"tasks": {"t": {"score": 50, "n": 1}}}}}
    st_disc["results"]["gemma4:e4b@d-gemma4-e4b"] = {"case_hash": "h1", "suites": {}}   # transient error: NOT skipped
    st_disc["ignored"]["gemma4:12b-it-qat"] = "d-gemma4-12b-it-qat"
    picked, seen, _n = discovery.discover(st_disc, "h1", "gemma4:12b", fetch, man, limit=3)
    assert [c["model"] for c in picked] == ["gemma4:e4b", "qwen3.5:4b"], picked
    assert {s["model"]: s["skip"] for s in seen}["qwen3.5:14b"] == "already evaluated on these cases"
    picked, _s, _n = discovery.discover(st_disc, "h2", "gemma4:12b", fetch, man, limit=3)   # other cases
    assert [(c["model"], c["tier"]) for c in picked][-1] == ("qwen3.5:14b", 1), picked
    assert discovery.fits_budget(int(8.4 * config.GIB)) and not discovery.fits_budget(int(8.6 * config.GIB))
    assert discovery.manifest_url("hf.co/zai-org/GLM-4.1V-9B-GGUF", "Q4_K_M") == \
        f"{d['hf_registry']}/v2/zai-org/GLM-4.1V-9B-GGUF/manifests/Q4_K_M"
    assert discovery.manifest_url("gemma4", "12b") == f"{d['registry']}/v2/library/gemma4/manifests/12b"
    assert docker_env.split_ref("hf.co/a/b:Q4_K_M") == ("hf.co/a/b", "Q4_K_M") \
        and docker_env.split_ref("hf.co/a/b") == ("hf.co/a/b", "latest")
    sizes["hf.co/a/vl:Q4_K_M"] = 6.0
    sizes["hf.co/a/big:Q8_0"] = 14.0
    st3 = {"ignored": {}, "intrinsic": {}, "results": {}}
    picked, seen, notes = discovery.discover(st3, "h1", "gemma4:12b", fetch, man, limit=3,
                                             extras=["hf.co/a/vl:Q4_K_M", "hf.co/a/big:Q8_0", "hf.co/a/absent"])
    assert picked[1]["model"] == "hf.co/a/vl:Q4_K_M", picked     # right after the current family
    assert any(x["model"] == "hf.co/a/big:Q8_0" and "too big" in x["skip"] for x in seen)
    assert any("hf.co/a/absent:latest" in n for n in notes)
    st2 = {"ignored": {}, "intrinsic": {}, "results": {}, "vram_ceiling_gb": 8.0}
    picked, seen, _n = discovery.discover(st2, "h1", "gemma4:12b", fetch, man, limit=3)
    assert "qwen3.5:14b" not in [c["model"] for c in picked]
    assert any(x["model"] == "qwen3.5:14b" and "free VRAM" in x["skip"] for x in seen), seen
    # Dynamic invalidation of structured intrinsic rejections when config changes
    st_dyn = {"ignored": {}, "results": {}, "intrinsic": {
        "x:1b@d1": {"kind": "capability", "capabilities": ["completion"], "reason": "does not read images"},
        "y:9b@d2": {"kind": "vram", "fit": {"size": 8 * config.GIB, "size_vram": 8 * config.GIB, "vram_gb": 10.5},
                    "num_ctx": 8192, "reason": "10.5 GB of VRAM, budget 9.5 GB"},
    }}
    assert discovery.skip_reason(st_dyn, "h1", "x:1b", "d1", config.GIB) == "does not read images"
    assert discovery.skip_reason(st_dyn, "h1", "y:9b", "d2", config.GIB) is not None
    config.configure(config.build_config({"ollama": {"num_ctx": 4096},
                                          "discovery": {"required_capabilities": ["completion"],
                                                        "vram_budget_gb": 12.0}}, environ={}))
    assert discovery.skip_reason(st_dyn, "h1", "x:1b", "d1", config.GIB) is None
    assert discovery.skip_reason(st_dyn, "h1", "y:9b", "d2", config.GIB) is None
    config.configure(config.build_config({}, environ={}))
    ceil = {}
    discovery.note_vram_ceiling(ceil, {"size": 8 * config.GIB, "size_vram": int(6.7 * config.GIB), "vram_gb": 6.7})
    assert ceil["vram_ceiling_gb"] == 6.7
    discovery.note_vram_ceiling(ceil, {"size": 7 * config.GIB, "size_vram": 7 * config.GIB, "vram_gb": 7.0})
    assert ceil["vram_ceiling_gb"] == 7.0 and ceil["vram_max_fit_gb"] == 7.0
    discovery.note_vram_ceiling(ceil, {"size": 14 * config.GIB, "size_vram": int(5.0 * config.GIB), "vram_gb": 5.0})
    assert ceil["vram_ceiling_gb"] == 7.0    # offloaded huge model cannot poison ceiling below max_fit
    assert list(discovery.probe_tags("qwen3.5", ["14b", "99b"], man))[:2] == ["14b", "14b-it-qat"]
    # text-only users: no vision filter
    config.configure(config.build_config({"discovery": {"required_capabilities": ["completion"]}}, environ={}))
    assert discovery.wants_family({"name": "x", "caps": ["tools"]}) and ollama.capability_reason(["completion"]) is None

    # --- v0.5 additions (think, devices, concurrency, tool_call, speed/latency gates, prune_state, webhook, unignore)
    for tv, want in [(False, False), (True, True), ("low", "low"), ("MEDIUM", "medium"), ("high", "high")]:
        c_th = config.build_config({"ollama": {"think": tv}}, environ={})
        assert c_th["ollama"]["think"] is want if isinstance(want, bool) else c_th["ollama"]["think"] == want
    _expect_error(config.build_config, {"ollama": {"think": "max"}}, {}, contains="low/medium/high")
    for dv, want in [("all", "all"), (1, 1), ([0, 2], [0, 2]), ("0, 2", [0, 2])]:
        got_dv = config.build_config({"ollama": {"gpu_memory": {"devices": dv}}}, environ={})["ollama"]["gpu_memory"]["devices"]
        assert got_dv == want, (dv, got_dv)
    _expect_error(config.build_config, {"ollama": {"gpu_memory": {"devices": True}}}, {}, contains="devices")
    _expect_error(config.build_config, {"discovery": {"concurrency": 0}}, {}, contains="concurrency")
    _expect_error(config.build_config, {"state_retention_days": -1}, {}, contains="state_retention_days")
    for fmt_w in ("json", "discord", "slack", "gotify"):
        assert config.build_config({"notify": {"webhook": {"format": fmt_w}}}, environ={})["notify"]["webhook"]["format"] == fmt_w
    _expect_error(config.build_config, {"notify": {"webhook": {"format": "xml"}}}, {}, contains="format")
    c_new = config.build_config({
        "decision": {"confirm_close": True, "confirm_margin": 4.0, "min_prompt_speed_ratio": 0.7, "max_avg_seconds": 12.0},
        "adopt": {"rollback_on_failure": False}, "notify": {"on_failure": True}}, environ={})
    assert c_new["decision"]["confirm_close"] is True and c_new["decision"]["confirm_margin"] == 4.0
    assert c_new["decision"]["min_prompt_speed_ratio"] == 0.7 and c_new["decision"]["max_avg_seconds"] == 12.0
    assert c_new["adopt"]["rollback_on_failure"] is False and c_new["notify"]["on_failure"] is True

    # tool_call scorer
    s_tc, n_tc, f_tc = scorers.score_tool_call(
        [{"function": {"name": "search", "arguments": '{"q": "apple", "limit": 5}'}}],
        {"type": "tool_call", "expect": {"name": "search", "arguments": {"q": "apple", "limit": 5}}})
    assert s_tc == 100.0 and not n_tc and not f_tc
    s_tc2, n_tc2, _unused = scorers.score_tool_call(
        [{"function": {"name": "search", "arguments": '{"q": "apple", "limit": 9}'}}],
        {"type": "tool_call", "expect": {"name": "search", "arguments": {"q": "apple", "limit": 5}}})
    assert s_tc2 == 75.0 and n_tc2
    assert scorers.score_tool_call([{"function": {"name": "noop", "arguments": {}}}],
                                   {"type": "tool_call", "expect": []})[0] == 0.0
    assert scorers.score_tool_call([], {"type": "tool_call", "expect": "search"}) == (0.0, ["no tool call"], True)

    # prompt speed & avg_seconds gates + _merge_eval_runs
    config.configure(config.build_config({
        "decision": {"min_improvement": 5, "max_regression": 3, "min_speed_ratio": 0.5,
                     "min_prompt_speed_ratio": 0.8, "max_avg_seconds": 5.0}}, environ={}))
    inc_v = {"model": "inc:1b", "speed": {"tokens_per_s": 50, "prompt_tokens_per_s": 200},
             "suites": {"a": {"tasks": {"t": {"score": 70, "n": 1, "failed": 0}}}}}
    c_slow_p = {"model": "cand:2b", "speed": {"tokens_per_s": 40, "prompt_tokens_per_s": 100},
                "suites": {"a": {"tasks": {"t": {"score": 90, "n": 1, "failed": 0, "avg_seconds": 2.0}}}}}
    v_p, r_p = engine.verdict(inc_v, c_slow_p)
    assert v_p == "rejected" and "prompt" in r_p.lower(), (v_p, r_p)
    c_slow_lat = {"model": "cand:3b", "speed": {"tokens_per_s": 40, "prompt_tokens_per_s": 200},
                  "suites": {"a": {"tasks": {"t": {"score": 90, "n": 1, "failed": 0, "avg_seconds": 6.5}}}}}
    v_l, r_l = engine.verdict(inc_v, c_slow_lat)
    assert v_l == "rejected" and "a/t" in r_l, (v_l, r_l)

    r_pass1 = {"model": "cand:2b", "verdict": "recommended", "reason": "+6.0 pts overall",
               "compare": {"delta": 6.0}, "speed": {"tokens_per_s": 40, "prompt_tokens_per_s": 180},
               "suites": {"a": {"tasks": {"t": {"score": 76.0, "n": 1, "failed": 0, "avg_seconds": 2.0}}}}}
    r_pass2 = {"model": "cand:2b", "speed": {"tokens_per_s": 44, "prompt_tokens_per_s": 200},
               "suites": {"a": {"tasks": {"t": {"score": 80.0, "n": 1, "failed": 0, "avg_seconds": 3.0}}}}}
    merged = engine._merge_eval_runs(r_pass1, r_pass2)
    assert merged["confirmed"] is True and "reason" not in merged and "verdict" not in merged
    assert merged["suites"]["a"]["tasks"]["t"]["score"] == 78.0
    assert merged["suites"]["a"]["tasks"]["t"]["avg_seconds"] == 2.5
    assert merged["speed"] == {"tokens_per_s": 42.0, "prompt_tokens_per_s": 190.0}
    assert engine.verdict(inc_v, merged)[0] == "recommended"

    # prune_state
    now_t = 1_700_000_000.0
    old_t = now_t - 200 * 86400
    st_p = {
        "used": {"old": now_t - 10, "live": now_t + 60},
        "ollama_version": "0.42.0",
        "needs_ollama": {"old:1@d": "0.40.0", "new:1@d": "0.50.0"},
        "recommendation": {"status": "pending", "model": "pend:1b", "digest": "d_p"},
        "results": {"pend:1b@d_p": {"evaluated_at": old_t}, "stale:1b@d_s": {"evaluated_at": old_t},
                    "fresh:1b@d_f": {"evaluated_at": now_t - 86400}},
        "intrinsic": {"old_int@d": {"at": old_t}, "fresh_int@d": {"at": now_t - 86400}},
    }
    state.prune_state(st_p, max_age_days=180, now=now_t)
    assert list(st_p["used"]) == ["live"]
    assert list(st_p["needs_ollama"]) == ["new:1@d"]
    assert set(st_p["results"]) == {"pend:1b@d_p", "fresh:1b@d_f"}
    assert set(st_p["intrinsic"]) == {"fresh_int@d"}

    # webhook formats & unignore_model
    dc_p = net._format_webhook_payload("discord", "recommendation", "Title", "Body", 3, [], "http://x", [], {})
    assert dc_p["embeds"][0]["title"] == "Title" and dc_p["embeds"][0]["url"] == "http://x"
    sl_p = net._format_webhook_payload("slack", "info", "Title", "Body", 3, [], "http://x", [], {})
    assert "*Title*" in sl_p["text"] and "<http://x|Details>" in sl_p["text"]
    gt_p = net._format_webhook_payload("gotify", "failed", "Title", "Body", 4, [], "http://x", [], {})
    assert gt_p["priority"] == 4 and gt_p["extras"]["client::notification"]["click"]["url"] == "http://x"
    with tempfile.TemporaryDirectory() as tmp_u:
        config.configure(config.build_config({"state_file": f"{tmp_u}/state.json"}, environ={}))
        engine.ignore_model("m:1b", "d1")
        assert "m:1b" in state.load_state()["ignored"]
        engine.unignore_model("m:1b")
        assert "m:1b" not in state.load_state()["ignored"]

    # --- discovery & tool_call hardening
    config.configure(config.build_config({}, environ={}))
    assert discovery._quant_min_gb_per_b("TQ1_0") == 0.20
    assert discovery._quant_min_gb_per_b("TQ2_0") == 0.22
    assert discovery._quant_min_gb_per_b("UD-IQ2_M") == 0.22
    pt_tags = discovery.plausible_tags(["26b-a4b", "32b", "mini", "4b"], budget_gb=9.5)
    assert all(t in pt_tags for t in ("26b-a4b", "32b", "mini", "4b")), pt_tags
    probed_moe = list(discovery.probe_tags("qwen4", ["26b-a4b", "35b-a3b"],
                                           lambda _n, _t: ("d", 5 * config.GIB)))
    assert "26b-a4b" in probed_moe and "35b-a3b" in probed_moe, probed_moe
    assert scorers.score_tool_call([], {"type": "tool_call", "expect": "search"}, reply_text="sorry") == \
        (0.0, ["no tool call"], False)
