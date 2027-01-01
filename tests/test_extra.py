"""Unit tests covering HTTP server auth/actions, retries, concurrency, cancellation,
confirm_close, site_warning, rollback_on_failure, multi-GPU selection, and scheduling.
"""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mw import config, discovery, docker_env, engine, net, ollama, server, state, suites  # noqa: E402


def _http_call(url, method="GET", headers=None, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers, exc.read()


class _FakeHTTPResponse:
    def __init__(self, status=200, body=b"{}", headers=None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class ModelwatchExtraTests(unittest.TestCase):
    def setUp(self):
        self._saved_cfg = dict(config.CFG)
        self._tmp = tempfile.TemporaryDirectory()
        self.state_file = os.path.join(self._tmp.name, "state.json")
        state._cancel_event.clear()
        state._progress.clear()
        config.configure(config.build_config({
            "state_file": self.state_file,
            "secret": "test-secret",
            "current_model": "inc:1b",
            "suites": [{"name": "s", "type": "cases", "cases": [
                {"id": "c1", "prompt": "hi", "scorer": "exact", "expect": "ok"}]}],
        }, environ={}))

    def tearDown(self):
        state._cancel_event.clear()
        state._progress.clear()
        config.configure(self._saved_cfg)
        self._tmp.cleanup()

    def test_server_auth_csrf_busy_cancel_test_unignore_and_stale_token(self):
        config.configure(config.build_config({
            "state_file": self.state_file,
            "secret": "test-secret",
            "current_model": "inc:1b",
            "ui": {"password": "s3cret-password"},
            "adopt": {"targets": [{"name": "app", "env_file": os.path.join(self._tmp.name, ".env"),
                                   "keys": ["OLLAMA_MODEL"], "services": ["app-svc"]}]},
        }, environ={}))
        state.save_state(state.migrate_state({
            "ignored": {"bad:1b": "*"},
            "adoptions": [],
        }))

        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()

        hold_run = threading.Event()
        started_only = []
        orig_ollama_status = server.ollama_status
        orig_run_watch = engine.run_watch
        orig_incumbent = docker_env.incumbent_model
        orig_targets = docker_env.target_models

        def fake_run_watch(trigger="schedule", dry=False, sleep=time.sleep, discover_fn=None,
                           _locked=False, only_models=None):
            try:
                started_only.append((trigger, only_models, _locked))
                state._progress.update(phase="evaluating", detail="wait")
                hold_run.wait(3)
                return {"status": "no_winner"}
            finally:
                state._progress.clear()
                state._cancel_event.clear()
                if _locked:
                    state._run_lock.release()

        try:
            server.ollama_status = lambda: True
            engine.run_watch = fake_run_watch
            docker_env.target_models = lambda: {"app": {"OLLAMA_MODEL": "inc:1b"}}
            docker_env.incumbent_model = lambda _m: "inc:1b"

            # 401 without credentials
            code, _, _ = _http_call(f"{base}/api/state")
            self.assertEqual(code, 401)
            auth_ok = {"Authorization": "Basic " + base64.b64encode(b"u:s3cret-password").decode()}
            auth_csrf = {**auth_ok, "X-Modelwatch": "1"}

            # 200 with Basic auth
            code, _, body = _http_call(f"{base}/api/state", headers=auth_ok)
            self.assertEqual(code, 200)
            self.assertIn("bad:1b", json.loads(body)["ignored"])

            # 403 CSRF missing X-Modelwatch
            code, _, _ = _http_call(f"{base}/api/test", "POST", auth_ok, {"model": "cand:2b"})
            self.assertEqual(code, 403)

            # 409 cancel while idle
            code, _, _ = _http_call(f"{base}/api/cancel", "POST", auth_csrf)
            self.assertEqual(code, 409)

            # 400 bad model on /api/test
            code, _, _ = _http_call(f"{base}/api/test", "POST", auth_csrf, {"model": "bad model whitespace"})
            self.assertEqual(code, 400)

            # 202 /api/test starts ad-hoc run; concurrent /api/run gets 409; /api/cancel sets event
            code, _, _ = _http_call(f"{base}/api/test", "POST", auth_csrf, {"model": "cand:2b"})
            self.assertEqual(code, 202)
            for _ in range(50):
                if started_only:
                    break
                time.sleep(0.01)
            self.assertEqual(started_only[0], ("manual", ["cand:2b"], True))
            self.assertTrue(state._run_lock.locked())

            code, _, _ = _http_call(f"{base}/api/run", "POST", auth_csrf)
            self.assertEqual(code, 409)

            code, _, _ = _http_call(f"{base}/api/cancel", "POST", auth_csrf)
            self.assertEqual(code, 200)
            self.assertTrue(state._cancel_event.is_set())

            hold_run.set()
            for _ in range(100):
                if not state._run_lock.locked():
                    break
                time.sleep(0.01)
            self.assertFalse(state._run_lock.locked())

            # DELETE /api/ignore/<m> & POST /api/unignore/<m>
            code, _, _ = _http_call(f"{base}/api/ignore/bad%3A1b", "DELETE", auth_csrf)
            self.assertEqual(code, 200)
            self.assertNotIn("bad:1b", state.load_state()["ignored"])

            engine.ignore_model("other:3b", "d3")
            self.assertIn("other:3b", state.load_state()["ignored"])
            code, _, _ = _http_call(f"{base}/api/unignore/other%3A3b", "POST", auth_csrf)
            self.assertEqual(code, 200)
            self.assertNotIn("other:3b", state.load_state()["ignored"])

            # Stale signed rollback token -> 409
            tok = state.make_token("rollback", "old:1b", "other:2b")
            code, _, _ = _http_call(f"{base}/rollback/{tok}", "POST")
            self.assertEqual(code, 409)
        finally:
            hold_run.set()
            srv.shutdown()
            srv.server_close()
            server.ollama_status = orig_ollama_status
            engine.run_watch = orig_run_watch
            docker_env.incumbent_model = orig_incumbent
            docker_env.target_models = orig_targets
            while state._run_lock.locked():
                time.sleep(0.01)

    def test_parallel_discovery_determinism(self):
        pages = {
            "https://ollama.com/search?c=vision&o=newest": (
                '<li x-test-model><a href="/library/alpha"></a><span x-test-capability>vision</span><span x-test-pull-count>50K</span></li>'
                '<li x-test-model><a href="/library/beta"></a><span x-test-capability>vision</span><span x-test-pull-count>30K</span></li>'
            ),
            "https://ollama.com/search?c=vision&o=popular": (
                '<li x-test-model><a href="/library/gamma"></a><span x-test-capability>vision</span><span x-test-pull-count>80K</span></li>'
            ),
            "https://ollama.com/library/alpha/tags": '<a href="/library/alpha:4b"></a><a href="/library/alpha:8b"></a>',
            "https://ollama.com/library/beta/tags": '<a href="/library/beta:7b"></a>',
            "https://ollama.com/library/gamma/tags": '<a href="/library/gamma:9b"></a>',
        }

        def fake_fetch(url):
            if url in pages:
                return 200, {}, pages[url].encode()
            return 404, {}, b""

        def fake_man(name, tag):
            sz = {"alpha:4b": 3.0, "alpha:8b": 5.5, "beta:7b": 5.0, "gamma:9b": 6.2}.get(f"{name}:{tag}")
            return (f"sha-{name}-{tag}", int(sz * config.GIB)) if sz else None

        st = {"ignored": {}, "intrinsic": {}, "results": {}}
        out = []
        for conc in (1, 6):
            config.configure(config.build_config({
                "state_file": self.state_file,
                "discovery": {"families": ["alpha"], "concurrency": conc, "hf_search": 0, "per_family": 2,
                              "search_pages": ["https://ollama.com/search?c=vision&o=newest",
                                               "https://ollama.com/search?c=vision&o=popular"]},
            }, environ={}))
            out.append(discovery.discover(st, "h1", "inc:1b", fake_fetch, fake_man, limit=5))
        self.assertEqual([c["model"] for c in out[0][0]], [c["model"] for c in out[1][0]])
        self.assertEqual(out[0][1], out[1][1])
        self.assertEqual(out[0][2], out[1][2])

    def test_http_req_retry_backoff_and_hf_headers_scoping(self):
        sleeps = []
        calls = [0]

        def fake_urlopen_429(req, timeout=30):
            calls[0] += 1
            if calls[0] == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "1.5"}, io.BytesIO(b"rate"))
            return _FakeHTTPResponse(200, b"ok")

        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen_429):
            code, _, body = net.http_req("https://example.com", retries=2, sleep=sleeps.append)
        self.assertEqual((code, body, sleeps), (200, b"ok", [1.5]))

        sleeps.clear()
        calls[0] = 0

        def fake_urlopen_503(req, timeout=30):
            calls[0] += 1
            if calls[0] < 3:
                raise urllib.error.HTTPError(req.full_url, 503, "Down", {}, io.BytesIO(b"busy"))
            return _FakeHTTPResponse(200, b"recovered")

        with mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen_503):
            code, _, body = net.http_req("https://example.com", retries=3, sleep=sleeps.append)
        self.assertEqual((code, body, sleeps), (200, b"recovered", [1.0, 2.0]))

        sleeps.clear()
        with mock.patch.object(urllib.request, "urlopen",
                               side_effect=urllib.error.HTTPError("https://x", 404, "No", {}, io.BytesIO(b"no"))):
            code, _, _ = net.http_req("https://x", retries=2, sleep=sleeps.append)
        self.assertEqual((code, sleeps), (404, []))

        # hf_headers must only attach token to hf_api / hf_registry
        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"hf_token": "hf_secret_123"},
        }, environ={}))
        self.assertEqual(discovery.hf_headers("https://huggingface.co/api/models")["Authorization"],
                         "Bearer hf_secret_123")
        self.assertEqual(discovery.hf_headers("https://hf.co/v2/org/repo/manifests/Q4_K_M")["Authorization"],
                         "Bearer hf_secret_123")
        self.assertNotIn("Authorization", discovery.hf_headers("https://ollama.com/search"))
        self.assertNotIn("Authorization", discovery.hf_headers("https://registry.ollama.ai/v2/library/x/manifests/4b"))

    def test_site_warning_set_and_cleared(self):
        notices = []
        orig_o = {k: getattr(ollama, k) for k in ("ollama_up", "wait_for_idle_gpu", "ollama_version",
                                                   "local_models", "unload_all", "cleanup_pulled")}
        orig_e = engine.evaluate_model
        orig_n = net.notify
        html_ok = [False]

        def fake_discover(st, ch, inc):
            if not html_ok[0]:
                return discovery.discover(st, ch, inc,
                                          fetch=lambda _u: (200, {}, b"<html>no models here</html>"),
                                          manifest_fn=lambda _n, _t: None)
            html = b'<li x-test-model><a href="/library/mnew"></a><span x-test-capability>vision</span><span x-test-pull-count>9000</span></li>'
            return discovery.discover(st, ch, inc,
                                      fetch=lambda u: (200, {}, html) if "search" in u else (404, {}, b""),
                                      manifest_fn=lambda _n, _t: None)

        try:
            config.configure(config.build_config({
                "state_file": self.state_file,
                "current_model": "inc:1b",
                "discovery": {"families": [], "hf_search": 0, "search_pages": ["https://ollama.com/search?o=newest"]},
                "suites": [{"name": "s", "type": "cases", "cases": [{"id": "c1", "prompt": "p", "scorer": "exact", "expect": "ok"}]}],
            }, environ={}))
            ollama.ollama_up = lambda: True
            ollama.wait_for_idle_gpu = lambda _s=None: True
            ollama.ollama_version = lambda: "0.40.0"
            ollama.local_models = lambda: {"inc:1b": "d-inc"}
            ollama.unload_all = lambda **_k: True
            ollama.cleanup_pulled = lambda **_k: []
            engine.evaluate_model = lambda m, ctx, **_k: {
                "model": m, "digest": "d-inc", "size": 100, "case_hash": ctx["case_hash"],
                "evaluated_at": time.time(), "total": 80.0, "speed": {"tokens_per_s": 50},
                "suites": {"s": {"tasks": {"cases": {"score": 80.0, "n": 1, "failed": 0}}}}}
            net.notify = lambda title, msg, *a, **kw: notices.append((kw.get("event"), title, msg))

            engine.run_watch("manual", discover_fn=fake_discover)
            self.assertTrue(state.load_state().get("site_warning"))
            self.assertEqual(notices[-1][0], "attention")

            html_ok[0] = True
            engine.run_watch("manual", discover_fn=fake_discover)
            self.assertNotIn("site_warning", state.load_state())
        finally:
            for k, v in orig_o.items():
                setattr(ollama, k, v)
            engine.evaluate_model = orig_e
            net.notify = orig_n

    def test_confirm_close_two_pass_and_mid_run_cancel_and_gpu_busy(self):
        orig_o = {k: getattr(ollama, k) for k in ("ollama_up", "wait_for_idle_gpu", "ollama_version",
                                                   "local_models", "unload_all", "cleanup_pulled",
                                                   "delete_model", "gpu_busy", "mark_pulled")}
        orig_e = engine.evaluate_model
        orig_n = net.notify
        eval_calls = []
        deleted = []
        busy_flag = [False]
        pass2_score = [87.0]

        def fake_eval(model, ctx, digest=None, size=None, download=False, check_gates=True, skip_fit=False):
            eval_calls.append((model, download, skip_fit))
            if model == "inc:1b":
                return {"model": model, "digest": "d-inc", "size": 100, "case_hash": ctx["case_hash"],
                        "evaluated_at": time.time(), "total": 80.0,
                        "speed": {"tokens_per_s": 50, "prompt_tokens_per_s": 100},
                        "fit": {"size": 100, "size_vram": 100, "vram_gb": 1.0, "gpu_pct": 100, "load_s": 1.0},
                        "suites": {"s": {"tasks": {"t": {"score": 80.0, "n": 1, "failed": 0}}}}}
            if model == "cancel:1b":
                state._cancel_event.set()
                ollama._check_cancelled()
            if not skip_fit:
                score = 86.0
            else:
                score = pass2_score[0]
            return {"model": model, "digest": f"d-{model}", "size": 100, "case_hash": ctx["case_hash"],
                    "evaluated_at": time.time(), "total": score,
                    "speed": {"tokens_per_s": 50, "prompt_tokens_per_s": 100},
                    "fit": {"size": 100, "size_vram": 100, "vram_gb": 1.0, "gpu_pct": 100, "load_s": 1.0},
                    "suites": {"s": {"tasks": {"t": {"score": score, "n": 1, "failed": 0}}}}}

        try:
            config.configure(config.build_config({
                "state_file": self.state_file,
                "current_model": "inc:1b",
                "decision": {"min_improvement": 5, "confirm_close": True, "confirm_margin": 3.0},
                "suites": [{"name": "s", "type": "cases", "cases": [{"id": "c1", "prompt": "p", "scorer": "exact", "expect": "ok"}]}],
            }, environ={}))
            ollama.ollama_up = lambda: True
            ollama.wait_for_idle_gpu = lambda _s=None: True
            ollama.ollama_version = lambda: "0.40.0"
            ollama.local_models = lambda: {"inc:1b": "d-inc"}
            ollama.unload_all = lambda **_k: True
            ollama.cleanup_pulled = lambda **_k: []
            ollama.mark_pulled = lambda _m: None
            ollama.delete_model = lambda m: deleted.append(m) or True
            ollama.gpu_busy = lambda: (busy_flag[0], "other job")
            engine.evaluate_model = fake_eval
            net.notify = lambda *a, **kw: None

            # Case 1: close winner (+6.0) triggers confirm pass (+7.0) -> averaged +6.5 -> recommended & confirmed=True
            cand_list = [{"model": "cand:2b", "family": "cand", "digest": "d-c", "size": 100, "rank": 0, "source": "x", "caps": [], "tier": 0}]
            rep = engine.run_watch("manual", discover_fn=lambda *_a: (list(cand_list), [], []))
            self.assertEqual(rep["status"], "recommended")
            self.assertTrue(rep["candidates"][0]["confirmed"])
            self.assertEqual([c for c in eval_calls if c[0] == "cand:2b"],
                             [("cand:2b", True, False), ("cand:2b", False, True)])

            # Case 2: close winner pass 2 drops (+2.0) -> averaged +4.0 -> rejected
            eval_calls.clear()
            pass2_score[0] = 82.0
            state.save_state(state.migrate_state({}))
            rep2 = engine.run_watch("manual", discover_fn=lambda *_a: (list(cand_list), [], []))
            self.assertEqual(rep2["status"], "no_winner")
            self.assertEqual(rep2["candidates"][0]["verdict"], "rejected")

            # Case 3: card busy after candidate 0 for longer than idle.max_hours: the rest is left, and said so
            eval_calls.clear()
            state.save_state(state.migrate_state({}))
            idle = iter([True, False])
            ollama.wait_for_idle_gpu = lambda _s=None: next(idle)
            two_cands = [cand_list[0], dict(cand_list[0], model="cand2:2b")]
            rep3 = engine.run_watch("manual", discover_fn=lambda *_a: (two_cands, [], []))
            self.assertEqual([c["model"] for c in rep3["candidates"]], ["cand:2b"])
            self.assertEqual([(x["model"], x["skip"]) for x in rep3["discovery"]["seen"]],
                             [("cand2:2b", config._("skip.gpu_busy"))])
            ollama.wait_for_idle_gpu = lambda _s=None: True

            # Case 4: mid-run cancel marks run cancelled and clears _cancel_event
            busy_flag[0] = False
            state.save_state(state.migrate_state({}))
            rep4 = engine.run_watch("manual", discover_fn=lambda *_a: (
                [{"model": "cancel:1b", "family": "cancel", "digest": "d-x", "size": 100, "rank": 0, "source": "x", "caps": [], "tier": 0}],
                [], []))
            self.assertEqual(rep4["status"], "cancelled")
            self.assertIn("cancel:1b", deleted)
            self.assertFalse(state._cancel_event.is_set())
        finally:
            for k, v in orig_o.items():
                setattr(ollama, k, v)
            engine.evaluate_model = orig_e
            net.notify = orig_n

    def test_waits_for_gpu_skips_suites_when_slow_and_remembers_unloadable(self):
        cands = [{"model": m, "family": m, "digest": f"d-{m}", "size": 100, "rank": 0, "source": "x",
                  "caps": [], "tier": 0} for m in ("slow:1b", "alien:1b", "good:1b")]
        tps = {"inc:1b": 50.0, "slow:1b": 10.0, "good:1b": 45.0}
        suites_run, sleeps, busy = [], [], iter([False, True, False, False])

        def fake_fit(model, _digest=None):
            if model == "alien:1b":
                raise ollama.OllamaError("Ollama /api/generate: HTTP 500 unknown model architecture: 'alien'")
            return {"size": 100, "size_vram": 100, "vram_gb": 1.0, "gpu_pct": 100, "load_s": 1.0, "size_gb": 1.0}

        def fake_suite(_suite, model, _prep):
            suites_run.append(model)
            return {"tasks": {"cases": {"score": 95.0 if model == "good:1b" else 80.0, "n": 1, "failed": 0}}}

        with mock.patch.multiple(
                ollama, ollama_up=lambda: True, ollama_version=lambda: "0.40.0",
                local_models=lambda: {"inc:1b": "d-inc"}, unload_all=lambda **_k: True, delete_model=lambda _m: True,
                cleanup_pulled=lambda **_k: [], pull=lambda *_a: None, measure_fit=fake_fit,
                gpu_busy=lambda: (next(busy), "app"), measure_speed=lambda m: {"tokens_per_s": tps[m]},
                ollama=lambda *_a, **_k: {"capabilities": ["completion", "vision"]}), \
                mock.patch.object(suites, "run_suite", fake_suite), mock.patch.object(net, "notify"):
            rep = engine.run_watch("manual", sleep=sleeps.append, discover_fn=lambda *_a: (list(cands), [], []))
        # The card was busy once between two candidates: waited, then went on with all of them.
        self.assertEqual(len(sleeps), 1)
        self.assertEqual([c["model"] for c in rep["candidates"]], ["slow:1b", "alien:1b", "good:1b"])
        self.assertEqual(rep["recommendation"], "good:1b")
        self.assertEqual(suites_run, ["inc:1b", "good:1b"])           # the slow one ran no suite

        st = state.load_state()
        st.update(ollama_version="0.40.0", _incumbent="inc:1b")

        def skip(model):
            return discovery.skip_reason(st, "other-cases", model, f"d-{model}", 100)
        self.assertIn("too slow", skip("slow:1b"))
        self.assertIn("architecture", skip("alien:1b"))
        st["ollama_version"] = "0.41.0"
        self.assertIsNone(skip("alien:1b"))                          # another Ollama: tried again
        st["_incumbent"] = "other:1b"
        self.assertIsNone(skip("slow:1b"))                           # another current model: tried again
        st["_incumbent"] = "inc:1b"
        config.CFG["decision"]["min_speed_ratio"] = 0.1
        self.assertIsNone(skip("slow:1b"))                           # looser ratio: tried again
        self.assertFalse(ollama.unloadable("model requires more system memory (20 GiB) than is available"))

    def test_moe_offload_to_ram(self):
        moe, gib = "qwen4:35b-a3b", config.GIB
        half = {"size": 21 * gib, "size_vram": 9 * gib, "vram_gb": 9.6, "size_gb": 21.0, "gpu_pct": 42.9}
        self.assertFalse(discovery.fits_budget(20 * gib, model=moe))     # off by default
        self.assertTrue(discovery.fit_reason(moe, half))
        config.CFG["discovery"].update(offload_ram_gb=12.5, max_download_gb=25)
        for name in (moe, "hf.co/x/Qwen4-35B-A3B-GGUF:Q4_K_M", "llama4:16x17b"):
            self.assertEqual(discovery.offload_gb(name), 12.5, name)
        for name in ("gemma4:12b", "gemma4:e4b", "hf.co/x/llava-13b-GGUF:Q4_K_M"):
            self.assertEqual(discovery.offload_gb(name), 0, name)
        self.assertTrue(discovery.fits_budget(20 * gib, 9.6, moe))
        self.assertFalse(discovery.fits_budget(24 * gib, 9.6, moe))
        self.assertFalse(discovery.fits_budget(20 * gib, 9.6, "x:27b"))
        self.assertIsNone(discovery.fit_reason(moe, half))
        self.assertTrue(discovery.fit_reason("x:27b", half))
        self.assertTrue(discovery.fit_reason(moe, dict(half, size_vram=5 * gib)))   # 16 GB in RAM > 12.5

        def fetch(url):
            return (200, {}, b'{"tags": ["35b-a3b"]}') if url.endswith("/library/qwen4/tags/list") else (404, {}, b"")
        config.CFG["discovery"].update(families=["qwen4"], hf_search=0, search_pages=[])
        for ram, want in ((12.5, [moe]), (0, [])):
            config.CFG["discovery"]["offload_ram_gb"] = ram
            got = discovery.discover({"ignored": {}, "intrinsic": {}, "results": {}}, "h", "inc:1b", fetch,
                                     lambda n, t: ("d", 20 * gib) if n == "qwen4" else None)[0]
            self.assertEqual([c["model"] for c in got], want)

    def test_only_models_adhoc_run(self):
        orig_o = {k: getattr(ollama, k) for k in ("ollama_up", "wait_for_idle_gpu", "ollama_version",
                                                   "local_models", "unload_all", "cleanup_pulled",
                                                   "delete_model", "gpu_busy", "mark_pulled")}
        orig_m = discovery.manifest
        orig_e = engine.evaluate_model
        orig_n = net.notify
        tested = []
        try:
            ollama.ollama_up = lambda: True
            ollama.wait_for_idle_gpu = lambda _s=None: True
            ollama.ollama_version = lambda: "0.40.0"
            ollama.local_models = lambda: {"inc:1b": "d-inc"}
            ollama.unload_all = lambda **_k: True
            ollama.cleanup_pulled = lambda **_k: []
            ollama.delete_model = lambda _m: True
            ollama.gpu_busy = lambda: (False, "")
            ollama.mark_pulled = lambda _m: None
            discovery.manifest = lambda name, tag: (f"sha-{name}-{tag}", 1 * config.GIB) if name == "custom" else None
            net.notify = lambda *a, **kw: None

            def fake_eval(model, ctx, **_k):
                tested.append(model)
                score = 90.0 if model.startswith("custom") else 80.0
                return {"model": model, "digest": f"sha-{model}", "size": 100, "case_hash": ctx["case_hash"],
                        "evaluated_at": time.time(), "total": score, "speed": {"tokens_per_s": 50},
                        "fit": {"size": 100, "size_vram": 100, "vram_gb": 1.0, "gpu_pct": 100},
                        "suites": {"s": {"tasks": {"t": {"score": score, "n": 1, "failed": 0}}}}}

            engine.evaluate_model = fake_eval
            rep = engine.run_watch("manual", only_models=["custom:7b"])
            self.assertEqual(rep["only_models"], ["custom:7b"])
            self.assertIn("custom:7b", tested)
            self.assertEqual(rep["recommendation"], "custom:7b")
        finally:
            for k, v in orig_o.items():
                setattr(ollama, k, v)
            discovery.manifest = orig_m
            engine.evaluate_model = orig_e
            net.notify = orig_n

    def test_rollback_on_failure_shared_env_and_notify_on_failure(self):
        shared_env = os.path.join(self._tmp.name, "shared.env")
        initial_bytes = b"# header comment\nKEY_A=inc:1b\nKEY_B=inc:1b\n"
        with open(shared_env, "wb") as f:
            f.write(initial_bytes)

        config.configure(config.build_config({
            "state_file": self.state_file,
            "notify": {"on_failure": True},
            "adopt": {
                "rollback_on_failure": True,
                "targets": [
                    {"name": "svc-a", "env_file": shared_env, "keys": ["KEY_A"], "services": ["a"]},
                    {"name": "svc-b", "env_file": shared_env, "keys": ["KEY_B"], "services": ["b"]},
                ],
            },
        }, environ={}))

        orig_o = {k: getattr(ollama, k) for k in ("local_models", "unload", "pull", "mark_pulled", "ollama_up")}
        orig_rec = engine.recreate_services
        orig_n = net.notify
        unloaded = []
        alerts = []
        try:
            ollama.local_models = lambda: {"inc:1b": "d1", "cand:2b": "d2"}
            ollama.unload = lambda m: unloaded.append(m)
            engine.recreate_services = lambda *_a: ([], ["svc-a: failed"])
            net.notify = lambda title, msg, *a, **kw: alerts.append((kw.get("event"), title, msg))

            self.assertTrue(engine.run_adopt("cand:2b", source="ui"))
            with open(shared_env, "rb") as f:
                self.assertEqual(f.read(), initial_bytes)
            st = state.load_state()
            self.assertTrue(st["adoptions"][0]["reverted_on_failure"])
            self.assertFalse(st["adoptions"][0]["ok"])
            self.assertEqual(unloaded, [])

            # notify.on_failure emits event="failed" when Ollama is down
            ollama.ollama_up = lambda: False
            rep = engine.run_watch("schedule")
            self.assertEqual(rep["status"], "failed")
            self.assertEqual(alerts[-1][0], "failed")
        finally:
            for k, v in orig_o.items():
                setattr(ollama, k, v)
            engine.recreate_services = orig_rec
            net.notify = orig_n

    def test_multi_gpu_memory_selection(self):
        fake_out = "100, 8192\n500, 16384\n250, 12288\n"
        fake_proc = mock.Mock(returncode=0, stdout=fake_out)
        with mock.patch.object(subprocess, "run", return_value=fake_proc):
            for dev, want in [(None, (100, 8192)), (0, (100, 8192)), (1, (500, 16384)),
                              ([0, 2], (350, 20480)), ("all", (850, 36864))]:
                config.configure(config.build_config({
                    "state_file": self.state_file,
                    "ollama": {"gpu_memory": {"mode": "local", "devices": dev}},
                }, environ={}))
                self.assertEqual(ollama.gpu_memory_mib(), want)

    def test_schedule_dst_and_month_end_edge_cases(self):
        # Feb in non-leap year has 28 days: day 31 skips to Mar 31
        slots_31 = config.parse_schedule("31 04:00")
        self.assertEqual(config.next_run_after(slots_31, datetime(2026, 2, 1, 5, 0)),
                         datetime(2026, 3, 31, 4, 0))
        slots_multi = config.parse_schedule("1 04:00, 15 04:00")
        self.assertEqual(config.next_run_after(slots_multi, datetime(2026, 3, 1, 4, 0)),
                         datetime(2026, 3, 15, 4, 0))
        slots_6h = config.parse_schedule("every 6h")
        self.assertEqual(config.next_run_after(slots_6h, datetime(2026, 3, 1, 10, 0)),
                         datetime(2026, 3, 1, 16, 0))
        with self.assertRaises(ValueError):
            config.parse_schedule("every 5h")
        # 30-day month: day 31 skips April to May 31
        self.assertEqual(config.next_run_after(slots_31, datetime(2026, 4, 1, 5, 0)),
                         datetime(2026, 5, 31, 4, 0))
        # Leap day 29 Feb 2028 matches; non-leap Feb 2026 returns None within 63-day horizon
        slots_29 = config.parse_schedule("29 04:00")
        self.assertEqual(config.next_run_after(slots_29, datetime(2028, 2, 1, 5, 0)),
                         datetime(2028, 2, 29, 4, 0))
        self.assertEqual(config.next_run_after(slots_29, datetime(2026, 2, 1, 5, 0)),
                         datetime(2026, 3, 29, 4, 0))

    def test_discovery_upgrades(self):
        # 1) tier=0 untested variant beats larger tier=1 evaluated variant in the same size_bucket
        st_tier = {
            "ignored": {}, "intrinsic": {},
            "results": {"fam:8b-old@d-old": {"case_hash": "old", "suites": {"s": {}}}},
        }
        pages = {"https://ollama.com/library/fam/tags": '<a href="/library/fam:8b-old"></a><a href="/library/fam:8b-new"></a>'}

        def fetch_t(url):
            return (200, {}, pages[url].encode()) if url in pages else (404, {}, b"")

        def man_t(name, tag):
            if name == "fam" and tag == "8b-old":
                return ("d-old", int(6.5 * config.GIB))
            if name == "fam" and tag == "8b-new":
                return ("d-new", int(5.5 * config.GIB))
            return None

        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"families": ["fam"], "search_pages": [], "hf_search": 0, "per_family": 1},
        }, environ={}))
        picked, _seen, _notes = discovery.discover(st_tier, "new-hash", "inc:1b", fetch_t, man_t, limit=2)
        self.assertEqual([c["model"] for c in picked], ["fam:8b-new"])
        self.assertEqual(picked[0]["tier"], 0)

        # 2) Early break ignores tier=1 families so fresh tier=0 families are still discovered
        st_many = {
            "ignored": {}, "intrinsic": {},
            "results": {f"old{i}:4b@d-old{i}": {"case_hash": "h0", "suites": {"s": {}}} for i in range(4)},
        }
        fams = [f"old{i}" for i in range(4)] + ["fresh"]
        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"families": fams, "search_pages": [], "hf_search": 0, "per_family": 1},
        }, environ={}))

        def fetch_many(url):
            for nm in fams:
                if url.endswith(f"/library/{nm}/tags"):
                    return 200, {}, f'<a href="/library/{nm}:4b"></a>'.encode()
            return 404, {}, b""

        def man_many(name, tag):
            return (f"d-{name}", int(4.0 * config.GIB)) if tag == "4b" else None

        picked_m, _s, _n = discovery.discover(st_many, "h1", "inc:1b", fetch_many, man_many, limit=1)
        self.assertEqual([c["model"] for c in picked_m], ["fresh:4b"])

        # 3) hf_families: untagged/text-gen popular repo with mmproj, base repo skipped,
        #    UD-IQ2_M / TQ1_0 recognized, trusted owner placed first for same base_model
        def sib(*names):
            return [{"rfilename": x} for x in names]

        hf_dl = [
            {"id": "random/foo-12B-GGUF", "downloads": 9000, "pipeline_tag": "text-generation",
             "tags": ["base_model:org/foo-12B-it"], "siblings": sib("foo-12B-Q4_K_M.gguf", "mmproj-f16.gguf")},
            {"id": "unsloth/foo-12B-GGUF", "downloads": 8000, "pipeline_tag": "text-generation",
             "tags": ["base_model:org/foo-12B-it"], "siblings": sib("foo-12B-UD-IQ2_M.gguf", "mmproj-f16.gguf")},
            {"id": "unsloth/raw-8B-base-GGUF", "downloads": 9500, "pipeline_tag": "image-text-to-text",
             "tags": [], "siblings": sib("raw-8B-base-Q4_K_M.gguf", "mmproj-f16.gguf")},
            {"id": "unsloth/tri-24B-GGUF", "downloads": 7000, "pipeline_tag": "image-text-to-text",
             "tags": [], "siblings": sib("tri-24B-TQ1_0.gguf", "mmproj-f16.gguf")},
        ]

        def fetch_hf(url):
            if "sort=downloads" in url and "pipeline_tag=" not in url:
                return 200, {}, json.dumps(hf_dl).encode()
            return 200, {}, b"[]"

        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"hf_search": 10, "hf_min_downloads": 1000, "required_capabilities": ["completion", "vision"]},
        }, environ={}))
        hf_out = discovery.hf_families(fetch_hf, [])
        names = [e["name"] for e in hf_out]
        self.assertNotIn("hf.co/unsloth/raw-8B-base-GGUF", names)
        self.assertIn("hf.co/unsloth/tri-24B-GGUF", names)
        foo_entries = [e for e in hf_out if e["base"] == "org/foo-12b-it"]
        self.assertEqual([e["name"] for e in foo_entries],
                         ["hf.co/unsloth/foo-12B-GGUF", "hf.co/random/foo-12B-GGUF"])
        self.assertEqual(foo_entries[0]["quants"], ["UD-IQ2_M"])
        tri_entry = next(e for e in hf_out if e["name"] == "hf.co/unsloth/tri-24B-GGUF")
        self.assertEqual(tri_entry["quants"], ["TQ1_0"])

    def test_tool_call_text_fallback_scores_zero_not_failed(self):
        tools_def = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
        suite_cfg = {
            "name": "agent", "type": "cases",
            "cases": [{
                "id": "tc1", "task": "tools", "prompt": "find tea",
                "tools": tools_def, "scorer": "tool_call", "expect": "search",
            }],
        }
        config.configure(config.build_config({"state_file": self.state_file, "suites": [suite_cfg]}, environ={}))
        suite = config.suite_list()[0]
        ctx = suites.prepare_suite(suite, "inc:1b")
        orig_chat = ollama.chat
        try:
            ollama.chat = lambda *_a, **_k: {"message": {"content": "I cannot call tools."}}
            inc_suite = suites.run_suite(suite, "inc:1b", ctx)
            self.assertEqual(inc_suite["tasks"]["tools"]["score"], 0.0)
            self.assertEqual(inc_suite["tasks"]["tools"]["failed"], 0)
            ollama.chat = lambda *_a, **_k: {"message": {"content": "", "tool_calls": [{"function": {"name": "search", "arguments": {}}}]}}
            cand_suite = suites.run_suite(suite, "cand:2b", ctx)
            inc_res = {"model": "inc:1b", "suites": {"agent": inc_suite}}
            cand_res = {"model": "cand:2b", "suites": {"agent": cand_suite}}
            self.assertEqual(engine.compare(inc_res, cand_res)["delta"], 100.0)
        finally:
            ollama.chat = orig_chat

    def test_paperless_ocr_prompt_tps_and_cancel(self):
        s_pl = config.build_config({
            "state_file": self.state_file,
            "suites": [{"name": "paperless", "type": "paperless", "think": "low"}],
        }, environ={})["suites"][0]
        mod = suites.plugin_module(s_pl)
        api = suites.plugin_api()
        ctx = {
            "metadata": [],
            "ocr": [{"id": "ocr-1", "filename": "scan.png", "mime": "image/png", "expected": "Facture EDF 45,20"}],
            "vocab": {}, "hash": "h-pl",
        }
        calls = []
        orig_read = mod.read_original
        orig_chat = ollama.chat
        try:
            mod.read_original = lambda *_a: b"\x89PNGfake"

            def fake_chat(model, messages, num_predict, schema=None, timeout=600, options=None, think=None, tools=None):
                calls.append(think)
                return {
                    "message": {"content": "Facture EDF 45,20"},
                    "eval_count": 20, "eval_duration": 1_000_000_000,
                    "prompt_eval_count": 100, "prompt_eval_duration": 500_000_000,
                }

            ollama.chat = fake_chat
            res = mod.run("cand:2b", s_pl, api, ctx)
            self.assertEqual(calls, ["low"])
            self.assertEqual(res["tasks"]["ocr"]["score"], 100.0)
            self.assertEqual(res["prompt_tokens_per_s"], 200.0)

            state._cancel_event.set()
            with self.assertRaises(ollama.CancelledError):
                mod.run("cand:2b", s_pl, api, ctx)
        finally:
            state._cancel_event.clear()
            mod.read_original = orig_read
            ollama.chat = orig_chat

    def test_cases_suite_tool_call_and_think_passthrough(self):
        tools_def = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
        suite_cfg = {
            "name": "agent", "type": "cases", "think": "high",
            "cases": [{
                "id": "tc1", "task": "tools", "prompt": "find tea",
                "tools": tools_def, "scorer": "tool_call",
                "expect": {"name": "search", "arguments": {"q": "tea"}},
            }],
        }
        config.configure(config.build_config({
            "state_file": self.state_file,
            "suites": [suite_cfg],
        }, environ={}))
        suite = config.suite_list()[0]
        ctx = suites.prepare_suite(suite, "inc:1b")
        calls = []
        orig_chat = ollama.chat

        def fake_chat(model, messages, num_predict, schema=None, timeout=600, options=None, think=None, tools=None):
            calls.append((model, think, tools))
            return {
                "message": {"content": "", "tool_calls": [{"function": {"name": "search", "arguments": {"q": "tea"}}}]},
                "eval_count": 10, "eval_duration": 500_000_000,
                "prompt_eval_count": 40, "prompt_eval_duration": 200_000_000,
            }

        try:
            ollama.chat = fake_chat
            res = suites.run_suite(suite, "cand:2b", ctx)
            self.assertEqual(calls[0][1:], ("high", tools_def))
            self.assertEqual(res["tasks"]["tools"]["score"], 100.0)
            self.assertEqual(res["prompt_tokens_per_s"], 200.0)
            self.assertIn("avg_seconds", res["tasks"]["tools"])
        finally:
            ollama.chat = orig_chat


    def test_future_proof_discovery(self):
        def sib(*names):
            return [{"rfilename": x} for x in names]

        # 1) hf_quants dynamic fallback, preference order, F32-only rejection, projector detection
        self.assertEqual(
            discovery.hf_quants({"siblings": sib("m-Q8_0.gguf", "mmproj-Q4_0.gguf", "m-Q6_K_L.gguf")}),
            (["Q8_0"], True),
        )
        self.assertEqual(
            discovery.hf_quants({"siblings": sib("m-MXFP4_MOE.gguf", "m-Q4_K_XL.gguf", "projector-f16.gguf")}),
            (["MXFP4_MOE", "Q4_K_XL"], True),
        )
        self.assertEqual(
            discovery.hf_quants({"siblings": sib("m-F32.gguf", "mmproj-f16.gguf")}),
            ([], True),
        )

        # 2) hf_authors queries author=<owner>&sort=lastModified&library=gguf, picks up day-0 low-download GGUF
        #    with mmproj/projector, skips no-projector when vision is required;
        #    per-repo quant-aware VRAM check skips 32B Q4-only and 8x22B MoE, keeps 24B TQ1_0
        hf_seen_urls = []
        author_items = {
            "unsloth": [
                {"id": "unsloth/day0-9B-GGUF", "downloads": 5, "pipeline_tag": "image-text-to-text",
                 "tags": [], "siblings": sib("day0-9B-Q4_K_M.gguf", "projector-f16.gguf")},
                {"id": "unsloth/noproj-8B-GGUF", "downloads": 5, "pipeline_tag": "image-text-to-text",
                 "tags": [], "siblings": sib("noproj-8B-Q4_K_M.gguf")},
                {"id": "unsloth/big-32B-GGUF", "downloads": 5000, "pipeline_tag": "image-text-to-text",
                 "tags": [], "siblings": sib("big-32B-Q4_K_M.gguf", "mmproj-f16.gguf")},
                {"id": "unsloth/huge-8x22B-GGUF", "downloads": 5000, "pipeline_tag": "image-text-to-text",
                 "tags": [], "siblings": sib("huge-8x22B-TQ1_0.gguf", "mmproj-f16.gguf")},
                {"id": "unsloth/compact-24B-GGUF", "downloads": 10, "pipeline_tag": "image-text-to-text",
                 "tags": [], "siblings": sib("compact-24B-TQ1_0.gguf", "mmproj-f16.gguf")},
            ],
        }

        def fetch_hf_fp(url):
            hf_seen_urls.append(url)
            for auth, rows in author_items.items():
                if f"author={auth}" in url and "sort=lastModified" in url and "library=gguf" in url:
                    return 200, {}, json.dumps(rows).encode()
            return 200, {}, b"[]"

        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"hf_search": 10, "hf_min_downloads": 1000, "hf_authors": ["unsloth"],
                          "required_capabilities": ["completion", "vision"], "vram_budget_gb": 9.5},
        }, environ={}))
        hf_out = discovery.hf_families(fetch_hf_fp, [])
        self.assertTrue(any("author=unsloth" in u and "sort=lastModified" in u and "library=gguf" in u
                            for u in hf_seen_urls))
        hf_names = [e["name"] for e in hf_out]
        self.assertIn("hf.co/unsloth/day0-9B-GGUF", hf_names)
        self.assertIn("hf.co/unsloth/compact-24B-GGUF", hf_names)
        self.assertNotIn("hf.co/unsloth/noproj-8B-GGUF", hf_names)
        self.assertNotIn("hf.co/unsloth/big-32B-GGUF", hf_names)
        self.assertNotIn("hf.co/unsloth/huge-8x22B-GGUF", hf_names)

        # 3) successor_families probes next-gen versions without cluttering seen when absent
        self.assertEqual(discovery.successor_families("gemma4"), ["gemma5", "gemma4.5"])
        self.assertEqual(discovery.successor_families("qwen3.5"), ["qwen3.6", "qwen4"])
        self.assertEqual(discovery.successor_families("llama3.2-vision"),
                         ["llama3.3-vision", "llama4-vision", "llama4"])

        def fetch_succ(url):
            if url.endswith("/library/qwen3.6/tags"):
                return 200, {}, b'<a href="/library/qwen3.6:9b"></a>'
            return 404, {}, b""

        def man_succ(name, tag):
            if (name, tag) == ("qwen3.6", "9b"):
                return ("d-q36-9b", int(6.0 * config.GIB))
            return None

        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"families": [], "search_pages": [], "hf_search": 0, "per_family": 1},
        }, environ={}))
        st_empty = {"ignored": {}, "intrinsic": {}, "results": {}}
        picked_s, seen_s, _n = discovery.discover(st_empty, "h1", "qwen3.5:14b", fetch_succ, man_succ, limit=3)
        self.assertEqual([c["model"] for c in picked_s], ["qwen3.6:9b"])
        self.assertEqual(picked_s[0]["source"], "successor")
        self.assertFalse(any(s["model"] == "qwen4" for s in seen_s))

        # 4) Prefixed & MoE tag parsing
        self.assertEqual(discovery.size_rank("vl-7b-q4_K_M"), 7.0)
        self.assertNotEqual(discovery.size_bucket("26b-a4b"), discovery.size_bucket("26b"))
        self.assertEqual(discovery.plausible_tags(["latest", "vl-7b", "bolt", "70b"]), ["vl-7b", "bolt"])

        # 5) Non-starving early break & 2:1 curated/auto interleaving
        cur_fams = [f"cur{i}" for i in range(6)]
        pages_il = {
            "https://ollama.com/search?c=vision&o=newest": (
                '<li x-test-model><a href="/library/auto_ol"></a><span x-test-capability>vision</span><span x-test-pull-count>50K</span></li>'
            ),
        }
        for nm in cur_fams + ["auto_ol"]:
            pages_il[f"https://ollama.com/library/{nm}/tags"] = f'<a href="/library/{nm}:7b"></a>'
        hf_il = [{"id": "unsloth/auto-hf-7B-GGUF", "downloads": 5000, "pipeline_tag": "image-text-to-text",
                  "tags": [], "siblings": sib("auto-hf-7B-Q4_K_M.gguf", "mmproj-f16.gguf")}]

        def fetch_il(url):
            if url in pages_il:
                return 200, {}, pages_il[url].encode()
            if "sort=downloads" in url and "pipeline_tag=image-text-to-text" in url:
                return 200, {}, json.dumps(hf_il).encode()
            if "/api/models?" in url:
                return 200, {}, b"[]"
            return 404, {}, b""

        def man_il(name, tag):
            if name in cur_fams or name in ("auto_ol", "hf.co/unsloth/auto-hf-7B-GGUF"):
                return (f"d-{name}-{tag}", int(5.0 * config.GIB))
            return None

        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"families": cur_fams, "hf_search": 5, "hf_authors": [], "per_family": 1,
                          "search_pages": ["https://ollama.com/search?c=vision&o=newest"]},
        }, environ={}))
        picked_il, _s, _n = discovery.discover(st_empty, "h1", "inc:1b", fetch_il, man_il, limit=4)
        self.assertEqual([c["model"] for c in picked_il], [
            "cur0:7b", "cur1:7b", "auto_ol:7b", "cur2:7b",
        ])

    def test_server_state_fields_and_self_contained_ui(self):
        config.configure(config.build_config({
            "state_file": self.state_file,
            "secret": "test-secret",
            "current_model": "inc:1b",
            "state_retention_days": 90,
            "ollama": {"num_ctx": 16384, "think": "low"},
            "discovery": {"concurrency": 4},
            "decision": {"min_prompt_speed_ratio": 0.7, "max_avg_seconds": 8.0, "confirm_close": True},
        }, environ={}))
        state.save_state(state.migrate_state({"fit_version": 3, "vram_ceiling_gb": 9.4}))
        srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        orig_up = server.ollama_status
        try:
            server.ollama_status = lambda: True
            code, _, body = _http_call(f"{base}/api/state")
            self.assertEqual(code, 200)
            st = json.loads(body)
            self.assertEqual(st["vram_ceiling_gb"], 9.4)
            cfg = st["config"]
            self.assertEqual(cfg["num_ctx"], 16384)
            self.assertEqual(cfg["think"], "low")
            self.assertEqual(cfg["concurrency"], 4)
            self.assertEqual(cfg["min_prompt_speed_ratio"], 0.7)
            self.assertEqual(cfg["max_avg_seconds"], 8.0)
            self.assertTrue(cfg["confirm_close"])
            self.assertEqual(cfg["state_retention_days"], 90)

            code, _, page_bytes = _http_call(f"{base}/")
            self.assertEqual(code, 200)
            page = page_bytes.decode("utf-8")
            self.assertIn('data-lang="en"', page)
            self.assertNotRegex(page, r'<script[^>]+src=["\']https?://')
            self.assertNotRegex(page, r'<link[^>]+href=["\']https?://')
        finally:
            srv.shutdown()
            srv.server_close()
            server.ollama_status = orig_up


    def test_quant_preference_and_learned_offload_limit(self):
        # 1) Same size_bucket prefers quantized tag over larger fp16/bf16; fp16 kept if alone
        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"families": ["ministral-3"], "search_pages": [], "hf_search": 0, "per_family": 1},
        }, environ={}))
        tags_both = '<a href="/library/ministral-3:3b-instruct-2512-q8_0"></a><a href="/library/ministral-3:3b-instruct-2512-fp16"></a>'
        tags_fp16 = '<a href="/library/ministral-3:3b-instruct-2512-fp16"></a>'

        def fetch_q(body):
            return lambda u: (200, {}, body.encode()) if "/library/ministral-3/tags" in u else (404, {}, b"")

        def man_q(name, tag):
            if name != "ministral-3":
                return None
            if tag == "3b-instruct-2512-q8_0":
                return ("d-q8", int(4.0 * config.GIB))
            if tag == "3b-instruct-2512-fp16":
                return ("d-fp16", int(7.6 * config.GIB))
            return None

        st_empty = {"ignored": {}, "intrinsic": {}, "results": {}}
        picked_both, _s, _n = discovery.discover(st_empty, "h1", "inc:1b", fetch_q(tags_both), man_q, limit=2)
        self.assertEqual([c["model"] for c in picked_both], ["ministral-3:3b-instruct-2512-q8_0"])
        picked_only, _s, _n = discovery.discover(st_empty, "h1", "inc:1b", fetch_q(tags_fp16), man_q, limit=2)
        self.assertEqual([c["model"] for c in picked_only], ["ministral-3:3b-instruct-2512-fp16"])

        # 2) Learned VRAM offload limit persists even when free_gb is measured directly
        gib = config.GIB
        st = {}
        discovery.note_vram_ceiling(st, {
            "size": int(7.5 * gib), "size_vram": int(6.8 * gib), "vram_gb": 7.6, "free_gb": 9.0,
        })
        self.assertEqual(st["vram_ceiling_gb"], 9.0)
        self.assertEqual(st["vram_offload_gb"], 7.5)
        lim = discovery.offload_limit(st)
        self.assertEqual(lim, 7.5)
        self.assertFalse(discovery.fits_budget(int(7.6 * gib), 9.0, "ministral-3:3b-fp16", lim))
        self.assertTrue(discovery.fits_budget(int(6.3 * gib), 9.0, "qwen3-vl:4b-q8_0", lim))

        # MoE with offload_ram_gb still passes within offload_limit + extra
        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"offload_ram_gb": 6.0, "max_download_gb": 20.0},
        }, environ={}))
        self.assertTrue(discovery.fits_budget(int(12.0 * gib), 9.0, "qwen4:35b-a3b", lim))

        # Lowering num_ctx bypasses offload_limit measured at larger context
        config.configure(config.build_config({
            "state_file": self.state_file,
            "ollama": {"num_ctx": 4096},
        }, environ={}))
        self.assertIsNone(discovery.offload_limit(st))

        # Freeing > 0.5 GB VRAM clears stored offload limit
        config.configure(config.build_config({"state_file": self.state_file}, environ={}))
        discovery.note_vram_ceiling(st, {
            "size": int(6.0 * gib), "size_vram": int(6.0 * gib), "vram_gb": 6.5, "free_gb": 9.8,
        })
        self.assertNotIn("vram_offload_gb", st)
        self.assertNotIn("vram_offload_ctx", st)

        # 3) llama3.2-vision (mllama) removed from DEFAULT_FAMILIES
        self.assertNotIn("llama3.2-vision", config.DEFAULT_FAMILIES)

        # 4) ui.html model names do not use word-break: break-all
        ui_path = os.path.join(_ROOT, "ui.html")
        with open(ui_path, encoding="utf-8") as f:
            ui_html = f.read()
        self.assertNotIn("word-break: break-all", ui_html)
        self.assertIn("overflow-wrap: anywhere", ui_html)


    def test_ram_guardrail_moe_metadata_and_early_prompt_speed(self):
        gib = config.GIB
        # 1) /proc/meminfo parsing (MemAvailable preferred, MemFree fallback)
        self.assertEqual(ollama._parse_meminfo_gb("MemTotal: 32000000 kB\nMemFree: 2097152 kB\nMemAvailable: 12582912 kB\n"), 12.0)
        self.assertEqual(ollama._parse_meminfo_gb("MemTotal: 16000000 kB\nMemFree: 5242880 kB\n"), 5.0)
        self.assertIsNone(ollama._parse_meminfo_gb("no mem here"))

        # 2) Anti-swap RAM cap & non-MoE offload when require_full_gpu=False
        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"offload_ram_gb": 12.0, "ram_reserve_gb": 4.0, "max_download_gb": 25.0},
            "decision": {"require_full_gpu": True},
        }, environ={}))
        self.assertEqual(discovery.offload_gb("qwen4:35b-a3b", free_ram_gb=10.0), 6.0)
        self.assertEqual(discovery.offload_gb("qwen4:35b-a3b", free_ram_gb=3.0), 0.0)
        self.assertEqual(discovery.offload_gb("dense:14b", free_ram_gb=20.0), 0.0)
        # require_full_gpu=False lets non-MoE models use RAM offload (still capped)
        config.CFG["decision"]["require_full_gpu"] = False
        self.assertEqual(discovery.offload_gb("dense:14b", free_ram_gb=10.0), 6.0)
        config.CFG["decision"]["require_full_gpu"] = True

        # 3) fit_reason returns why.ram_offload when RAM spill exceeds free_ram_gb - reserve
        fit_over = {"size": 21 * gib, "size_vram": 9 * gib, "vram_gb": 9.5, "ram_free_gb": 10.0}
        reason_over = discovery.fit_reason("qwen4:35b-a3b", fit_over)
        self.assertIn("6.0", reason_over)
        self.assertIn("RAM", reason_over)

        # 4) is_moe_model_info detects *.expert_count > 1 and evaluate_model accepts MoE without -aXb
        self.assertTrue(ollama.is_moe_model_info({"qwen4.expert_count": 64}))
        self.assertFalse(ollama.is_moe_model_info({"llama.expert_count": 1}))
        self.assertFalse(ollama.is_moe_model_info({"llama.block_count": 32}))
        suites_run = []
        with mock.patch.multiple(
                ollama,
                ollama=lambda path, *_a, **_k: {"capabilities": ["completion", "vision"],
                                                "model_info": {"qwen4.expert_count": 64}},
                measure_fit=lambda *_a, **_k: {"size": 18 * gib, "size_vram": 8 * gib, "vram_gb": 8.5,
                                               "size_gb": 18.0, "gpu_pct": 44.4, "ram_free_gb": 20.0},
                measure_speed=lambda *_a, **_k: {"tokens_per_s": 25.0, "prompt_tokens_per_s": 120.0}), \
                mock.patch.object(suites, "run_suite", lambda _s, m, _p: suites_run.append(m) or {
                    "tasks": {"c1": {"score": 90.0, "n": 1, "failed": 0}}}):
            config.configure(config.build_config({
                "state_file": self.state_file,
                "discovery": {"offload_ram_gb": 12.0, "ram_reserve_gb": 4.0, "max_download_gb": 25.0},
                "suites": [{"name": "s", "type": "cases", "cases": [{"id": "c1", "prompt": "hi", "scorer": "exact", "expect": "ok"}]}],
            }, environ={}))
            res_moe = engine.evaluate_model("qwen4:55b", {"case_hash": "h", "prepared": {"s": {}}}, download=False)
        self.assertIsNone(res_moe.get("reason"))
        self.assertTrue(res_moe["fit"]["is_moe"])
        self.assertEqual(suites_run, ["qwen4:55b"])

        # 5) Early prompt_tokens_per_s rejection skips suites and caches intrinsic_kind="prompt_speed"
        suites_run.clear()
        config.configure(config.build_config({
            "state_file": self.state_file,
            "decision": {"min_speed_ratio": 0.5, "min_prompt_speed_ratio": 0.3},
            "suites": [{"name": "s", "type": "cases", "cases": [{"id": "c1", "prompt": "hi", "scorer": "exact", "expect": "ok"}]}],
        }, environ={}))
        with mock.patch.multiple(
                ollama,
                ollama=lambda *_a, **_k: {"capabilities": ["completion", "vision"]},
                measure_fit=lambda *_a, **_k: {"size": 4 * gib, "size_vram": 4 * gib, "vram_gb": 4.5,
                                               "size_gb": 4.0, "gpu_pct": 100.0},
                measure_speed=lambda *_a, **_k: {"tokens_per_s": 40.0, "prompt_tokens_per_s": 30.0}), \
                mock.patch.object(suites, "run_suite", lambda _s, m, _p: suites_run.append(m) or {}):
            res_ps = engine.evaluate_model(
                "cpu:7b",
                {"case_hash": "h", "prepared": {"s": {}},
                 "speed_ref": {"model": "inc:1b", "tps": 40.0, "prompt_tps": 300.0}},
                download=False,
            )
        self.assertEqual(res_ps["intrinsic_kind"], "prompt_speed")
        self.assertEqual(suites_run, [])
        st_ps = {"ignored": {}, "results": {}, "_incumbent": "inc:1b", "intrinsic": {
            "cpu:7b@d1": {"kind": "prompt_speed", **res_ps["intrinsic_info"], "reason": res_ps["reason"]},
        }}
        self.assertIsNotNone(discovery.skip_reason(st_ps, "h2", "cpu:7b", "d1", 4 * gib))
        config.CFG["decision"]["min_prompt_speed_ratio"] = 0.05
        self.assertIsNone(discovery.skip_reason(st_ps, "h2", "cpu:7b", "d1", 4 * gib))
        config.CFG["decision"]["min_prompt_speed_ratio"] = 0.0
        self.assertIsNone(discovery.skip_reason(st_ps, "h2", "cpu:7b", "d1", 4 * gib))
        config.CFG["decision"]["min_prompt_speed_ratio"] = 0.3
        st_ps["_incumbent"] = "other:1b"
        self.assertIsNone(discovery.skip_reason(st_ps, "h2", "cpu:7b", "d1", 4 * gib))

        # 6) hf_families recognizes HF "moe" tag for offload_gb
        hf_moe = [{"id": "org/super-30B-GGUF", "downloads": 5000, "pipeline_tag": "image-text-to-text",
                   "tags": ["moe"], "siblings": [{"rfilename": "super-30B-Q4_K_M.gguf"}, {"rfilename": "mmproj-f16.gguf"}]}]
        config.configure(config.build_config({
            "state_file": self.state_file,
            "discovery": {"hf_search": 5, "hf_authors": [], "vram_budget_gb": 9.5,
                          "offload_ram_gb": 12.0, "max_download_gb": 25.0},
        }, environ={}))
        out_hf = discovery.hf_families(
            lambda u: (200, {}, json.dumps(hf_moe).encode()) if "pipeline_tag=image-text-to-text" in u and "sort=downloads" in u else (200, {}, b"[]"),
            [],
        )
        self.assertEqual([e["name"] for e in out_hf], ["hf.co/org/super-30B-GGUF"])
        self.assertTrue(out_hf[0]["moe"])

    def test_tune_config_script(self):
        script = os.path.join(_ROOT, "scripts", "tune-config.py")
        src = os.path.join(_ROOT, "examples", "home-server.yml")
        target = os.path.join(self._tmp.name, "modelwatch.yml")
        with open(src, encoding="utf-8") as f:
            orig_text = f.read()
        with open(target, "w", encoding="utf-8") as f:
            f.write(orig_text)

        # --dry-run does not modify the file
        r_dry = subprocess.run([sys.executable, script, target, "--preset", "moe-hybrid",
                                "--offload-ram-gb", "12", "--dry-run"], capture_output=True, text=True)
        self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
        with open(target, encoding="utf-8") as f:
            self.assertEqual(f.read(), orig_text)
        self.assertIn("+  offload_ram_gb: 12", r_dry.stdout)

        # Real apply creates .bak, preserves comments, validates cleanly
        r_moe = subprocess.run([sys.executable, script, target, "--preset", "moe-hybrid",
                                "--offload-ram-gb", "12"], capture_output=True, text=True)
        self.assertEqual(r_moe.returncode, 0, r_moe.stderr)
        self.assertTrue(os.path.exists(target + ".bak"))
        cfg_moe = config.load_config(target, environ={})
        self.assertEqual(cfg_moe["discovery"]["offload_ram_gb"], 12.0)
        self.assertEqual(cfg_moe["discovery"]["ram_reserve_gb"], 4.0)
        self.assertEqual(cfg_moe["discovery"]["max_download_gb"], 25.0)
        self.assertEqual(cfg_moe["decision"]["min_prompt_speed_ratio"], 0.3)
        self.assertEqual(cfg_moe["decision"]["max_avg_seconds"], 30.0)
        self.assertTrue(cfg_moe["decision"]["require_full_gpu"])
        with open(target, encoding="utf-8") as f:
            updated_text = f.read()
        self.assertIn("# modelwatch -- a home server", updated_text)

        # Switch back to gpu-only
        r_gpu = subprocess.run([sys.executable, script, target, "--preset", "gpu-only"],
                               capture_output=True, text=True)
        self.assertEqual(r_gpu.returncode, 0, r_gpu.stderr)
        cfg_gpu = config.load_config(target, environ={})
        self.assertEqual(cfg_gpu["discovery"]["offload_ram_gb"], 0.0)
        self.assertEqual(cfg_gpu["discovery"]["max_download_gb"], 12.0)
        self.assertTrue(cfg_gpu["decision"]["require_full_gpu"])


if __name__ == "__main__":
    unittest.main()
