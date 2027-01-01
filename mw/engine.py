"""Evaluation, comparison, verdicts, run execution, adoption, and rollback."""

import hashlib
import json
import os
import secrets
import time
from datetime import datetime

from . import discovery, docker_env, net, ollama, suites
from .config import CFG, _, adopt_enabled, fmt, lang, signed, suite_list
from .state import (_cancel_event, _progress, _run_lock, _set_phase, action_url,
                    load_state, log, prune_state, public_url, update_state)


def evaluate_model(model, ctx, digest=None, size=None, download=False, check_gates=True, skip_fit=False):
    """A model's full result: capabilities, GPU fit, speed, score of every suite.

    ``intrinsic`` marks a rejection that does not depend on the cases
    (missing capability, does not fit the GPU): never retried on the same digest.
    """
    res = {"model": model, "digest": digest, "size": size, "case_hash": ctx["case_hash"],
           "evaluated_at": time.time(), "suites": {}}
    ollama._check_cancelled()
    if download:
        _set_phase("download", model)
        ollama.pull(model, lambda pct: _progress.update(detail=f"{model}: {pct} %"))
    res["digest"] = res["digest"] or ollama.local_models().get(docker_env.full_name(model))
    if not skip_fit:
        ollama._check_cancelled()
        show = ollama.ollama("/api/show", {"model": model}, timeout=60)
        caps = show.get("capabilities") or []
        is_moe = ollama.is_moe_model_info(show.get("model_info"))
        res["capabilities"] = caps
        why = ollama.capability_reason(caps)
        if why:
            if check_gates:
                return dict(res, intrinsic=True, reason=why, intrinsic_kind="capability")
            log(f"{model}: warning ({why})")
        _set_phase("vram", model)
        fit = ollama.measure_fit(model, res["digest"])
        if is_moe:
            fit["is_moe"] = True
        res["fit"] = fit
        msg = discovery.fit_reason(model, fit, is_moe=True if is_moe else None)
        if msg:
            if check_gates:
                return dict(res, intrinsic=True, reason=msg, intrinsic_kind="vram")
            log(f"{model}: warning ({msg})")
    ollama._check_cancelled()
    _set_phase("speed", model)
    res["speed"] = ollama.measure_speed(model)
    # Too slow whatever its scores: no need to spend hours of GPU on the suites.
    ref, tps = ctx.get("speed_ref"), res["speed"].get("tokens_per_s")
    if check_gates and ref and ref.get("tps") and tps is not None \
            and tps < CFG["decision"]["min_speed_ratio"] * ref["tps"]:
        return dict(res, intrinsic=True, reason=_("why.slow", tps=fmt(tps, 0), inc=fmt(ref["tps"], 0)),
                    intrinsic_kind="speed",
                    intrinsic_info={"tps": tps, "incumbent": ref["model"], "incumbent_tps": ref["tps"]})
    ptps = res["speed"].get("prompt_tokens_per_s")
    min_pr = CFG["decision"].get("min_prompt_speed_ratio", 0.0)
    if check_gates and ref and min_pr > 0 and ref.get("prompt_tps") and ptps is not None \
            and ptps < min_pr * ref["prompt_tps"]:
        return dict(res, intrinsic=True,
                    reason=_("why.slow_prompt", tps=fmt(ptps, 0), inc=fmt(ref["prompt_tps"], 0)),
                    intrinsic_kind="prompt_speed",
                    intrinsic_info={"prompt_tps": ptps, "incumbent": ref["model"],
                                    "incumbent_prompt_tps": ref["prompt_tps"]})
    for suite in suite_list():
        ollama._check_cancelled()
        _set_phase("suite", f"{suite['label']} · {model}")
        res["suites"][suite["name"]] = suites.run_suite(suite, model, ctx["prepared"].get(suite["name"]))
    scores = suite_scores(res)
    res["total"] = total_score(scores, {a: list(t) for a, t in scores.items()})
    return res


def _merge_eval_runs(r1, r2):
    """Combine initial and confirmation evaluation passes by averaging task scores & speeds."""
    merged = {k: v for k, v in r1.items() if k not in ("verdict", "reason", "compare")}
    merged.update(confirmed=True, evaluated_at=time.time(), suites={})
    s1, s2 = r1.get("suites") or {}, r2.get("suites") or {}
    for name in s1:
        d1, d2 = s1.get(name) or {}, s2.get(name) or {}
        if "tasks" in d1 and "tasks" in d2:
            tasks = {}
            for t, t1 in d1["tasks"].items():
                t2 = d2["tasks"].get(t)
                if t2 and t1.get("score") is not None and t2.get("score") is not None:
                    avg_s = None
                    if t1.get("avg_seconds") is not None and t2.get("avg_seconds") is not None:
                        avg_s = round((t1["avg_seconds"] + t2["avg_seconds"]) / 2, 2)
                    entry = dict(t1, score=round((t1["score"] + t2["score"]) / 2, 1),
                                 failed=max(int(t1.get("failed", 0)), int(t2.get("failed", 0))))
                    if avg_s is not None:
                        entry["avg_seconds"] = avg_s
                    tasks[t] = entry
                else:
                    tasks[t] = t1
            merged["suites"][name] = dict(d1, tasks=tasks)
        elif "error" in d2 and "tasks" in d1:
            merged["suites"][name] = d2
        else:
            merged["suites"][name] = d1
    sp1, sp2 = r1.get("speed") or {}, r2.get("speed") or {}
    speed = dict(sp1)
    for key in ("tokens_per_s", "prompt_tokens_per_s"):
        v1, v2 = sp1.get(key), sp2.get(key)
        if v1 is not None and v2 is not None:
            speed[key] = round((v1 + v2) / 2, 1)
    merged["speed"] = speed
    scores = suite_scores(merged)
    merged["total"] = total_score(scores, {a: list(t) for a, t in scores.items()})
    return merged


# --- decision ----------------------------------------------------------------------------

def suite_scores(result):
    """{suite: {task: score}} of the successful evaluations (at least one case without error)."""
    out = {}
    for name, data in (result.get("suites") or {}).items():
        tasks = (data or {}).get("tasks") or {}
        ok = {t: v["score"] for t, v in tasks.items() if v.get("n") and v.get("failed", 0) < v["n"]}
        if ok:
            out[name] = ok
    return out


def suite_weights():
    return {s["name"]: s["weight"] for s in suite_list()}


def total_score(scores, common, weights=None):
    """Weighted mean of the suites, each the mean of its tasks (restricted to ``common``)."""
    weights = suite_weights() if weights is None else weights
    per = [(weights.get(a, 1.0), sum(scores[a][t] for t in ts) / len(ts)) for a, ts in common.items() if ts]
    tw = sum(w for w, _m in per)
    return round(sum(w * m for w, m in per) / tw, 1) if tw else None


def failed_incumbent_tasks(inc, cand):
    """Tasks where the incumbent succeeded but the candidate errored or failed all cases."""
    si, sc = suite_scores(inc), suite_scores(cand)
    cand_suites = cand.get("suites") or {}
    failed = []
    for a, inc_tasks in si.items():
        cs = cand_suites.get(a) or {}
        if "skipped" in cs and "tasks" not in cs and "error" not in cs:
            continue
        ok = sc.get(a, {})
        for t in inc_tasks:
            if t not in ok:
                failed.append(f"{a}/{t}")
    return failed


def compare(inc, cand):
    """Candidate - current model, on the tasks evaluated on both sides."""
    si, sc = suite_scores(inc), suite_scores(cand)
    common = {a: [t for t in sc[a] if t in si.get(a, {})] for a in sc}
    common = {a: ts for a, ts in common.items() if ts}
    if not common:
        return None
    total_c, total_i = total_score(sc, common), total_score(si, common)
    if total_c is None or total_i is None:
        return None
    sdata = {a: {"score": round(sum(sc[a][t] for t in ts) / len(ts), 1),
                 "incumbent": round(sum(si[a][t] for t in ts) / len(ts), 1)} for a, ts in common.items()}
    for v in sdata.values():
        v["delta"] = round(v["score"] - v["incumbent"], 1)
    tasks = {f"{a}/{t}": round(sc[a][t] - si[a][t], 1) for a, ts in common.items() for t in ts}
    out = {"total": total_c, "incumbent_total": total_i, "delta": round(total_c - total_i, 1),
           "suites": sdata, "tasks": tasks}
    failed = failed_incumbent_tasks(inc, cand)
    if failed:
        out["failed_tasks"] = failed
    return out


def _prompt_tps(result):
    ptps = (result.get("speed") or {}).get("prompt_tokens_per_s")
    if ptps is not None:
        return ptps
    vals = [s["prompt_tokens_per_s"] for s in (result.get("suites") or {}).values()
            if isinstance(s, dict) and s.get("prompt_tokens_per_s") is not None]
    return round(sum(vals) / len(vals), 1) if vals else None


def verdict(inc, cand, min_improvement=None, max_regression=None, min_speed_ratio=None,
            min_prompt_speed_ratio=None, max_avg_seconds=None):
    """("recommended" | "rejected", reason) for a candidate against the current model."""
    dc = CFG["decision"]
    min_improvement = dc["min_improvement"] if min_improvement is None else min_improvement
    max_regression = dc["max_regression"] if max_regression is None else max_regression
    min_speed_ratio = dc["min_speed_ratio"] if min_speed_ratio is None else min_speed_ratio
    min_prompt_speed_ratio = (dc.get("min_prompt_speed_ratio", 0.0)
                              if min_prompt_speed_ratio is None else min_prompt_speed_ratio)
    max_avg_seconds = dc.get("max_avg_seconds", 0.0) if max_avg_seconds is None else max_avg_seconds
    if cand.get("reason"):
        return "rejected", cand["reason"]
    failed = failed_incumbent_tasks(inc, cand)
    cmp = compare(inc, cand)
    if not cmp:
        return "rejected", (_("why.failed_tasks", tasks=", ".join(failed)) if failed else _("why.no_common"))
    reasons = []
    if failed:
        reasons.append(_("why.failed_tasks", tasks=", ".join(failed)))
    if cmp["delta"] < min_improvement:
        reasons.append(_("why.gain", delta=signed(cmp["delta"]),
                         min=fmt(min_improvement, 0 if min_improvement == int(min_improvement) else 1)))
    worse = [(k, d) for k, d in cmp["tasks"].items() if d < -max_regression]
    if worse:
        reasons.append(_("why.regress", tasks=", ".join(f"{k} ({signed(d)})" for k, d in worse)))
    tps_c = (cand.get("speed") or {}).get("tokens_per_s")
    tps_i = (inc.get("speed") or {}).get("tokens_per_s")
    if tps_c is not None and tps_i is not None and tps_i > 0 and tps_c < min_speed_ratio * tps_i:
        reasons.append(_("why.slow", tps=fmt(tps_c, 0), inc=fmt(tps_i, 0)))
    if min_prompt_speed_ratio > 0:
        ptps_c, ptps_i = _prompt_tps(cand), _prompt_tps(inc)
        if ptps_c is not None and ptps_i is not None and ptps_i > 0 and ptps_c < min_prompt_speed_ratio * ptps_i:
            reasons.append(_("why.slow_prompt", tps=fmt(ptps_c, 0), inc=fmt(ptps_i, 0)))
    if max_avg_seconds > 0:
        slow_tasks = []
        max_sec = 0.0
        for sname, sdata in (cand.get("suites") or {}).items():
            for tname, tinfo in ((sdata or {}).get("tasks") or {}).items():
                sec = tinfo.get("avg_seconds")
                if sec is not None and sec > max_avg_seconds:
                    slow_tasks.append(f"{sname}/{tname}")
                    max_sec = max(max_sec, float(sec))
        if slow_tasks:
            reasons.append(_("why.slow_latency", tasks=", ".join(slow_tasks),
                             sec=fmt(max_sec), max=fmt(max_avg_seconds)))
    if reasons:
        return "rejected", " ; ".join(reasons) if lang() == "fr" else "; ".join(reasons)
    return "recommended", _("why.ok", delta=signed(cmp["delta"]))


def all_failed(result):
    suites_map = result.get("suites") or {}
    return bool(suites_map) and not suite_scores(result) and any(
        "tasks" in (v or {}) or "error" in (v or {}) for v in suites_map.values())


# --- a run ----------------------------------------------------------------------------------

def _summary(res):
    """What the interface shows of a result (without per-case details)."""
    out = {k: res.get(k) for k in ("model", "digest", "size", "capabilities", "fit", "speed", "total",
                                   "verdict", "reason", "compare", "evaluated_at", "case_hash", "confirmed")}
    if not out.get("confirmed"):
        out.pop("confirmed", None)
    out["suites"] = {}
    for name, data in (res.get("suites") or {}).items():
        data = data or {}
        if "tasks" in data:
            entry = {"tasks": data["tasks"], "eval_tokens_per_s": data.get("eval_tokens_per_s")}
            if data.get("prompt_tokens_per_s") is not None:
                entry["prompt_tokens_per_s"] = data["prompt_tokens_per_s"]
            out["suites"][name] = entry
        else:
            out["suites"][name] = {k: data[k] for k in ("skipped", "error") if k in data}
    return out


def _save_run(run):
    def write(state):
        runs = [r for r in state["runs"] if r.get("id") != run["id"]]
        state["runs"] = [dict(run, log=run.get("log", [])[-120:])] + runs[:11]
        if run.get("status") not in ("running", "dry", "cancelled"):
            state["last_run"] = run.get("finished") or time.time()
    update_state(write)


def run_watch(trigger="schedule", dry=False, sleep=time.sleep, discover_fn=None, _locked=False, only_models=None):
    """One full run (or --dry-run). Returns its report, None if one is already running."""
    if not _locked and not _run_lock.acquire(blocking=False):
        return None
    _cancel_event.clear()
    run = {"id": datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2), "trigger": trigger, "dry": dry,
           "started": time.time(), "status": "running", "log": [], "candidates": []}
    if only_models:
        run["only_models"] = list(only_models)
    _progress.clear()
    _progress.update(run=run, phase="starting", detail="")
    try:
        _save_run(run)
        _run(run, dry, sleep, discover_fn or discovery.discover, only_models=only_models)
    except ollama.CancelledError:
        run["status"] = "cancelled"
        run["message"] = _("run.cancelled")
        log("run cancelled")
    except Exception as exc:  # a failed run must never stop the service
        run["status"] = "failed"
        run["message"] = f"{type(exc).__name__}: {exc}"
        log(f"run failed: {run['message']}")
        if CFG["notify"].get("on_failure"):
            net.notify(_("run.failed_title"), run["message"], ["x"], 4,
                       [net.view_button(_("btn.details"), f"{public_url()}/#run-{run['id']}")], public_url(),
                       event="failed")
    finally:
        run["finished"] = time.time()
        _progress.clear()
        _save_run(run)
        _cancel_event.clear()
        _run_lock.release()
    return run


def _adhoc_candidates(only_models, state, inc):
    candidates, seen, notes = [], [], []
    local = ollama.local_models() if ollama.ollama_up() else {}
    for ref in only_models:
        name, tag = docker_env.split_ref(ref)
        model = f"{name}:{tag}"
        if docker_env.full_name(model) == docker_env.full_name(inc):
            continue
        info = discovery.manifest(name, tag)
        if info:
            digest, size = info
        elif docker_env.full_name(model) in local:
            digest, size = local[docker_env.full_name(model)], 0
        else:
            msg = _("note.not_found", model=model)
            notes.append(msg)
            seen.append({"model": model, "family": name, "source": "adhoc", "skip": msg})
            continue
        offload_lim = discovery.offload_limit(state)
        free_ram = state.get("ram_free_gb")
        if size and (not discovery.fits_budget(size, model=model, free_ram_gb=free_ram)
                     or not discovery.fits_budget(size, state.get("vram_ceiling_gb"), model, offload_lim,
                                                  free_ram_gb=free_ram)):
            lim_lbl = state.get("vram_ceiling_gb") or offload_lim
            why = (_("skip.too_big_free", gb=fmt(lim_lbl))
                   if discovery.fits_budget(size, model=model, free_ram_gb=free_ram) and lim_lbl
                   else _("skip.too_big", gb=fmt(size / 1024 ** 3)))
            seen.append({"model": model, "family": name, "digest": digest, "size": size,
                         "source": "adhoc", "skip": why})
            continue
        candidates.append({"model": model, "family": name, "digest": digest, "size": size,
                           "rank": 0, "source": "adhoc", "caps": [], "tier": 0})
    return candidates, seen, notes


def _run(run, dry, sleep, discover_fn, only_models=None):
    if not ollama.ollama_up():
        run["status"], run["message"] = "failed", _("run.ollama_down", url=ollama.ollama_url())
        log(run["message"])
        if CFG["notify"].get("on_failure"):
            net.notify(_("run.failed_title"), run["message"], ["x"], 4, event="failed")
        return
    if not dry and not ollama.wait_for_idle_gpu(sleep):
        run["status"], run["message"] = "skipped", _("run.gpu_busy", hours=fmt(CFG["idle"]["max_hours"], 0))
        return
    ollama._check_cancelled()
    models = docker_env.target_models()
    inc = docker_env.incumbent_model(models)
    run["incumbent"] = inc
    if not inc:
        run["status"], run["message"] = "failed", _("run.no_current")
        log(run["message"])
        if CFG["notify"].get("on_failure"):
            net.notify(_("run.failed_title"), run["message"], ["x"], 4, event="failed")
        return
    if not dry:
        deleted = ollama.cleanup_pulled()
        if deleted:
            log(f"cleaned up leftover model(s): {', '.join(deleted)}")
    attention = []
    divs = docker_env.divergences(models, inc)
    if divs:
        run["divergence"] = divs
        attention.append(_("attn.diverge", detail=", ".join(divs)))
        log(attention[-1])

    _set_phase("counting")
    prepared = {s["name"]: suites.prepare_suite(s, inc) for s in suite_list()}
    run["cases"] = {s["name"]: prepared[s["name"]]["counts"] for s in suite_list()}
    hash_parts = [f"num_ctx={CFG['ollama']['num_ctx']}", f"think={CFG['ollama']['think']}"]
    for s in suite_list():
        p = prepared[s["name"]]
        h = p.get("hash")
        if h is None:
            h = f"counts:{json.dumps(p.get('counts') or {}, sort_keys=True)}"
        hash_parts.append(f"{s['name']}={h}")
        if "think" in s and s["type"] != "cases":
            hash_parts.append(f"{s['name']}.think={s['think']}")
    run["case_hash"] = hashlib.sha256("|".join(hash_parts).encode()).hexdigest()[:16]
    ctx = {"case_hash": run["case_hash"], "prepared": prepared}

    ollama._check_cancelled()
    _set_phase("discovery")
    state = load_state()
    state["ollama_version"] = ollama.ollama_version()
    if CFG["discovery"]["offload_ram_gb"] > 0 or not CFG["decision"]["require_full_gpu"]:
        ram_gb = ollama.ram_available_gb()
        if ram_gb is not None:
            state["ram_free_gb"] = ram_gb
            update_state(lambda st, r=ram_gb: st.__setitem__("ram_free_gb", r))
    try:
        inc_digest = ollama.local_models().get(docker_env.full_name(inc))
        installed = {ollama.norm_digest(inc_digest): inc} if inc_digest else {}
    except ollama.OllamaError:
        installed = {}
    if only_models:
        candidates, seen, notes = _adhoc_candidates(only_models, state, inc)
    else:
        state["_installed"] = installed
        candidates, seen, notes = discover_fn(state, run["case_hash"], inc)
        state.pop("_installed", None)
        no_model_notes = {_("note.no_models", url=u) for u in CFG["discovery"]["search_pages"]}
        site_broken = (bool(CFG["discovery"]["search_pages"])
                       and not any(x.get("source") == "ollama.com" for x in candidates + seen)
                       and any(n in no_model_notes for n in notes))
        if site_broken:
            site_warn = _("attn.site_empty")
            attention.append(site_warn)
            update_state(lambda st: st.__setitem__("site_warning", site_warn))
        elif CFG["discovery"]["search_pages"]:
            update_state(lambda st: st.pop("site_warning", None))
    too_new = {}       # model -> Ollama version it needs
    for s in seen:
        need = s.get("need_ollama") or (state.get("needs_ollama") or {}).get(f"{s['model']}@{s.get('digest')}")
        if need and ollama.needs_newer(need, state["ollama_version"]):
            too_new[s["model"]] = need
    # Another name of the current model (gemma4:12b-it-q4_K_M = gemma4:12b)
    # is not a candidate: same file, same result.
    for cand in [c for c in candidates if ollama.norm_digest(c.get("digest")) in installed
                 and docker_env.full_name(installed[ollama.norm_digest(c["digest"])]) != docker_env.full_name(c["model"])]:
        candidates.remove(cand)
        seen.append(dict(cand, skip=_("skip.same", other=installed[ollama.norm_digest(cand["digest"])])))
    run["discovery"] = {"picked": [{k: c[k] for k in ("model", "size", "source", "tier")} for c in candidates],
                        "seen": seen[:100], "notes": notes}
    log(f"{len(candidates)} candidate(s): " + (", ".join(c["model"] for c in candidates) or "none"))
    by_reason = {}
    for s in seen:
        by_reason.setdefault(s["skip"], []).append(s["model"])
    for why, mods in sorted(by_reason.items(), key=lambda kv: -len(kv[1])):
        log(f"set aside, {why} ({len(mods)}): {', '.join(mods)}")
    for n in notes:
        log(f"discovery: {n}")
    if dry:
        run["status"], run["message"] = "dry", _("run.dry")
        return

    before = ollama.local_models()
    inc_digest = before.get(docker_env.full_name(inc))
    ikey = f"{docker_env.full_name(inc)}@{inc_digest}" if inc_digest else ""
    cached = state["results"].get(ikey) or state["results"].get(f"{inc}@{inc_digest}") if ikey else None
    if cached and cached.get("case_hash") == run["case_hash"] and cached.get("suites"):
        inc_res = cached
        log(f"{inc}: cached result reused (same cases, same digest)")
    else:
        _set_phase("incumbent", inc)
        inc_res = evaluate_model(inc, ctx, digest=inc_digest,
                                 download=docker_env.full_name(inc) not in before, check_gates=False)
        inc_digest = inc_res.get("digest") or ollama.local_models().get(docker_env.full_name(inc))
        ikey = f"{docker_env.full_name(inc)}@{inc_digest}" if inc_digest else ""
        if inc_res.get("suites") and ikey:
            def save_inc(st):
                st["results"][ikey] = inc_res
                discovery.note_vram_ceiling(st, inc_res.get("fit"))
            update_state(save_inc)
        ollama.unload_all(timeout=30, sleep=sleep)
    inc_res["verdict"] = "current"
    run["incumbent_result"] = _summary(inc_res)
    _save_run(run)
    if all_failed(inc_res):
        attention.append(_("attn.all_failed", model=inc))
        log(attention[-1])
    if suite_list() and not suite_scores(inc_res):
        run["status"] = "failed" if all_failed(inc_res) else "no_winner"
        run["message"] = _("attn.all_failed", model=inc) if all_failed(inc_res) else _("run.no_winner")
        log(run["message"])
        if attention:
            net.notify(_("attn.title"), "\n".join(attention), ["warning"], 3,
                       [net.view_button(_("btn.details"), f"{public_url()}/#run-{run['id']}")], public_url(),
                       event="failed" if run["status"] == "failed" else "attention")
        elif run["status"] == "failed" and CFG["notify"].get("on_failure"):
            net.notify(_("run.failed_title"), run["message"], ["x"], 4, event="failed")
        return

    inc_tps = (inc_res.get("speed") or {}).get("tokens_per_s")
    inc_ptps = _prompt_tps(inc_res)
    if (inc_tps or inc_ptps) and not only_models:   # a model tested by hand always gets its scores
        ctx["speed_ref"] = {"model": docker_env.full_name(inc), "tps": inc_tps, "prompt_tps": inc_ptps}
    st_live = load_state()
    live_ceiling = st_live.get("vram_ceiling_gb")
    live_offload = discovery.offload_limit(st_live)
    live_ram = st_live.get("ram_free_gb")
    best = None
    for idx, cand in enumerate(candidates):
        ollama._check_cancelled()
        model = cand["model"]
        # An app used the card in the meantime: wait for it rather than drop the rest.
        if idx > 0 and not ollama.wait_for_idle_gpu(sleep):
            seen.extend(dict(c, skip=_("skip.gpu_busy")) for c in candidates[idx:])
            run["discovery"]["seen"] = seen[-100:]
            log(f"GPU still busy: {len(candidates) - idx} candidate(s) left for the next run")
            break
        if (live_ceiling or live_offload) and cand.get("size") and not discovery.fits_budget(
                cand["size"], live_ceiling, model, live_offload, free_ram_gb=live_ram):
            why = _("skip.too_big_free", gb=fmt(live_ceiling or live_offload))
            log(f"{model}: {why}, skipped")
            seen.append(dict(cand, skip=why))
            run["discovery"]["seen"] = seen[:100]
            _save_run(run)
            continue
        _set_phase("evaluating", model)
        _progress["active_model"] = docker_env.full_name(model)
        try:
            if docker_env.full_name(model) not in before:
                ollama.mark_pulled(model)
            try:
                res = evaluate_model(model, ctx, digest=cand["digest"], size=cand["size"],
                                     download=docker_env.full_name(model) not in before)
            except ollama.CancelledError:
                if docker_env.full_name(model) not in before:
                    ollama.unload_all(timeout=15, sleep=sleep)
                    ollama.delete_model(model)
                raise
            except ollama.OllamaError as exc:
                need = ollama.required_ollama(exc)
                if need:
                    # Not a verdict on the model: retried once Ollama is updated.
                    log(f"{model}: needs Ollama {need} or newer, skipped")
                    too_new[model] = need
                    update_state(lambda st, k=f"{docker_env.full_name(model)}@{cand['digest']}", v=need:
                                 st.setdefault("needs_ollama", {}).__setitem__(k, v))
                    seen.append(dict(cand, skip=_("skip.ollama", need=need, have=state["ollama_version"] or "?")))
                    run["discovery"]["seen"] = seen[:100]
                    _save_run(run)
                    if docker_env.full_name(model) not in before:
                        ollama.delete_model(model)
                    continue
                res = {"model": model, "digest": cand["digest"], "size": cand["size"], "suites": {},
                       "case_hash": run["case_hash"], "evaluated_at": time.time(), "reason": _("why.error", err=exc)}
                if ollama.unloadable(exc) and state["ollama_version"]:
                    res.update(intrinsic=True, intrinsic_kind="load",
                               intrinsic_info={"ollama_version": state["ollama_version"]})
            res["verdict"], res["reason"] = verdict(inc_res, res)
            res["compare"] = compare(inc_res, res)
            dc = CFG["decision"]
            if (dc.get("confirm_close") and res["verdict"] == "recommended"
                    and res["compare"]
                    and res["compare"]["delta"] < dc["min_improvement"] + dc.get("confirm_margin", 3.0)):
                log(f"{model}: close winner ({signed(res['compare']['delta'])} pts), running confirmation pass")
                try:
                    res2 = evaluate_model(model, ctx, digest=res.get("digest"), size=res.get("size"),
                                          download=False, check_gates=False, skip_fit=True)
                    res = _merge_eval_runs(res, res2)
                except ollama.CancelledError:
                    if docker_env.full_name(model) not in before:
                        ollama.unload_all(timeout=15, sleep=sleep)
                        ollama.delete_model(model)
                    raise
                except ollama.OllamaError as exc:
                    res = dict(res, reason=_("why.error", err=exc))
                res["verdict"], res["reason"] = verdict(inc_res, res)
                res["compare"] = compare(inc_res, res)
            log(f"{model}: {res['verdict']} ({res['reason']})")
            ckey = f"{docker_env.full_name(model)}@{res.get('digest') or cand['digest']}"

            def store(st, res=res, ckey=ckey):
                if res.get("suites") or res.get("intrinsic"):
                    st["results"][ckey] = res
                discovery.note_vram_ceiling(st, res.get("fit"))
                if res.get("intrinsic"):
                    st["intrinsic"][ckey] = {
                        "reason": res["reason"], "at": time.time(),
                        "kind": res.get("intrinsic_kind"), "capabilities": res.get("capabilities"),
                        "fit": res.get("fit"), "num_ctx": CFG["ollama"]["num_ctx"],
                        **(res.get("intrinsic_info") or {}),
                    }
            update_state(store)
            st_live = load_state()
            live_ceiling = st_live.get("vram_ceiling_gb")
            live_offload = discovery.offload_limit(st_live)
            live_ram = st_live.get("ram_free_gb")
            run["candidates"].append(_summary(res))
            _save_run(run)
            ollama.unload_all(timeout=30, sleep=sleep)
            # Disk: only the best recommended candidate stays downloaded.
            if res["verdict"] == "recommended" and (
                best is None or (len(res["compare"]["tasks"]), res["compare"]["delta"], res["compare"]["total"])
                > (len(best["compare"]["tasks"]), best["compare"]["delta"], best["compare"]["total"])
            ):
                if best and docker_env.full_name(best["model"]) not in before:
                    ollama.delete_model(best["model"])
                best = res
            elif docker_env.full_name(model) not in before:
                ollama.delete_model(model)
        finally:
            _progress.pop("active_model", None)

    if too_new:
        attention.append(_("attn.ollama", models=", ".join(too_new),
                           need=max(too_new.values(), key=ollama.version_tuple),
                           have=state["ollama_version"] or "?"))
    if best:
        rec = {"model": best["model"], "digest": best.get("digest"), "total": best["compare"]["total"],
               "incumbent": inc, "incumbent_total": best["compare"]["incumbent_total"],
               "delta": best["compare"]["delta"], "run": run["id"], "at": time.time(), "status": "pending"}
        update_state(lambda st: st.__setitem__("recommendation", rec))
        run["recommendation"] = best["model"]
        run["status"] = "recommended"
        run["message"] = _("run.recommended", model=best["model"], delta=signed(best["compare"]["delta"]))
        ollama.cleanup_pulled()          # the recommendation this one replaces
        announce(best, inc_res, attention)
    else:
        evaluated_rejected = {docker_env.full_name(c["model"]) for c in run["candidates"]
                              if c.get("verdict") == "rejected"}

        def clear_stale(st):
            rec = st.get("recommendation")
            if rec and rec.get("status") == "pending":
                if (docker_env.full_name(rec.get("incumbent")) != docker_env.full_name(inc)
                        or docker_env.full_name(rec.get("model")) in evaluated_rejected):
                    rec["status"] = "stale"
        update_state(clear_stale)
        ollama.cleanup_pulled()
        run["status"] = "no_winner"
        run["message"] = _("run.no_winner") if candidates else _("run.no_candidate")
        if attention:
            net.notify(_("attn.title"), "\n".join(attention), ["warning"], 3,
                       [net.view_button(_("btn.details"), f"{public_url()}/#run-{run['id']}")], public_url(),
                       event="attention")
    update_state(prune_state)


def announce(best, inc_res, attention):
    cmp, fit = best["compare"], best.get("fit") or {}
    tps_c = fmt((best.get("speed") or {}).get("tokens_per_s"), 0)
    tps_i = fmt((inc_res.get("speed") or {}).get("tokens_per_s"), 0)
    per_suite = " · ".join(f"{CFG['suites'][i]['label']} {signed(cmp['suites'][s['name']]['delta'])}"
                           for i, s in enumerate(suite_list()) if s["name"] in cmp["suites"])
    action = (_("rec.adopt", targets=docker_env.join_names(docker_env.target_names())) if adopt_enabled()
              else _("rec.manual"))
    lines = [_("rec.line", model=best["model"], inc=inc_res["model"], total=fmt(cmp["total"]),
               inc_total=fmt(cmp["incumbent_total"]), delta=signed(cmp["delta"])),
             per_suite,
             _("rec.speed", tps=tps_c, inc=inc_res["model"], inc_tps=tps_i,
               vram=fmt(fit.get("vram_gb")), gpu=fmt(fit.get("gpu_pct"), 0)),
             "", action, *attention]
    buttons = []
    if adopt_enabled():
        buttons.append(net.http_button(_("btn.adopt"), action_url("adopt", best["model"])))
    buttons.append(net.view_button(_("btn.details"), public_url()))
    buttons.append(net.http_button(_("btn.ignore"), action_url("ignore", best["model"], best.get("digest") or "")))
    net.notify(_("rec.title", model=best["model"]), "\n".join(ln for ln in lines if ln is not None),
               ["sparkles"], 3, buttons, public_url(),
               event="recommendation", extra={"model": best["model"], "incumbent": inc_res["model"],
                                              "delta": cmp["delta"]})


# --- adopt / revert / ignore -------------------------------------------------------------

def recreate_services(targets=None):
    """Recreate the services that read the model, with THEIR compose files."""
    done, failures, seen_sel, seen_cid = [], [], set(), set()
    for t in (CFG["adopt"]["targets"] if targets is None else targets):
        for sel in t["services"]:
            name = docker_env.describe(sel)
            if name in seen_sel:
                continue
            seen_sel.add(name)
            cid = docker_env.find_container(sel, running=False)
            if not cid:
                failures.append(f"{name}: container not found")
                continue
            if cid in seen_cid:
                continue
            seen_cid.add(cid)
            c = docker_env.compose_args(docker_env.container_labels(cid))
            if not c:
                failures.append(f"{name}: not managed by docker compose")
                continue
            files = [f if os.path.isabs(f) else os.path.join(c["workdir"], f) for f in c["files"]]
            missing = [f for f in files if not os.path.exists(f)]
            if missing:
                failures.append(f"{name}: compose files not visible ({', '.join(missing)})")
                continue
            code, out, err = docker_env.docker(*c["args"], "up", "-d", "--no-build", "--no-deps", c["service"],
                                               cwd=c["workdir"], timeout=900)
            if code != 0:
                lines = [ln for ln in (err or out).splitlines() if ln.strip()]
                failures.append(f"{name}: {(lines[-1] if lines else 'docker compose failed')[:200]}")
            elif not docker_env.wait_healthy(sel):
                failures.append(f"{name} does not restart properly")
            else:
                done.append(name)
    return done, failures


def check_health_urls(sleep=time.sleep):
    """Optional per-target health URLs, polled after the recreation."""
    failures = []
    for t in CFG["adopt"]["targets"]:
        h = t.get("health")
        if not h:
            continue
        want = int(h.get("status") or 200)
        deadline = time.time() + float(h.get("timeout") or 120)
        status = 0
        while time.time() < deadline:
            status, _h, _b = net.http_req(h["url"], timeout=10)
            if status == want:
                break
            sleep(3)
        if status != want:
            failures.append(f"{t['name']}: {h['url']} answers {status or 'nothing'} (expected {want})")
    return failures


def _restore_env_snapshots(snapshots):
    for path, raw in snapshots.items():
        tmp = path + ".modelwatch.tmp"
        with open(tmp, "wb") as f:
            f.write(raw)
        os.replace(tmp, path)


def run_adopt(model, source="ui", rollback=False, _locked=False):
    """Switch every adopt target to ``model``. False if a run is already going on."""
    if not _locked and not _run_lock.acquire(blocking=False):
        return False
    _cancel_event.clear()
    _progress.clear()
    _progress.update(phase="rollback" if rollback else "adopt", detail=model)
    try:
        old = docker_env.incumbent_model(docker_env.target_models())
        entry = {"from": old, "to": model, "at": time.time(), "source": source,
                 "kind": "rollback" if rollback else "adopt"}
        active_targets, snapshots, done, failures = [], {}, [], []
        try:
            if docker_env.full_name(model) not in ollama.local_models():
                log(f"{model} not in Ollama: pulling it")
                ollama.mark_pulled(model)
                ollama.pull(model)
            for t in CFG["adopt"]["targets"]:
                if os.path.exists(t["env_file"]):
                    if t["env_file"] not in snapshots:
                        with open(t["env_file"], "rb") as f:
                            snapshots[t["env_file"]] = f.read()
                    active_targets.append(t)
                    changed = docker_env.set_env_values(t["env_file"], {k: model for k in t["keys"]})
                    if changed:
                        log(f"{t['env_file']}: {', '.join(changed)} = {model}")
                else:
                    log(f"{t['name']}: {t['env_file']} not found, skipped")
            if CFG["adopt"]["targets"] and not active_targets:
                done, failures = [], ["no adopt target .env file found"]
            else:
                done, failures = recreate_services(active_targets)
                failures += check_health_urls()
        except (ollama.OllamaError, OSError) as exc:
            failures.append(str(exc))
        if failures and not rollback and CFG["adopt"].get("rollback_on_failure", True) and snapshots:
            try:
                _restore_env_snapshots(snapshots)
                log("adopt failed: restored previous .env files")
                if done:
                    recreate_services(active_targets)
                entry["reverted_on_failure"] = True
            except OSError as exc:
                failures.append(f"restore failed: {exc}")
        entry.update(ok=not failures, recreated=done, failures=failures)
        if not entry.get("reverted_on_failure") and old and docker_env.full_name(old) != docker_env.full_name(model):
            ollama.unload(old)

        def write(st):
            st["adoptions"] = [entry] + st["adoptions"][:19]
            rec = st.get("recommendation") or {}
            if not rollback and entry["ok"] and docker_env.full_name(rec.get("model", "")) == docker_env.full_name(model):
                rec["status"] = "adopted"
            if entry["ok"]:
                (st.get("pulled") or {}).pop(docker_env.full_name(model), None)    # in use now: never deleted
            if rollback and entry["ok"] and old and docker_env.full_name(old) != docker_env.full_name(model):
                st["ignored"][docker_env.full_name(old)] = local_digest(old) or "*"
        update_state(write)
        rb_days = CFG["adopt"]["rollback_days"]
        back = ([net.http_button(_("btn.rollback"), action_url("rollback", old, model, ttl_days=rb_days))]
                if not rollback and old and rb_days > 0 else [])
        if failures:
            log("failed: " + "; ".join(failures))
            net.notify(_("failed.title", model=model), "\n".join(failures), ["x"], 4, back, event="failed",
                       extra={"model": model})
        elif rollback:
            net.notify(_("reverted.title", model=model), _("reverted.body", old=old), ["leftwards_arrow_with_hook"], 3,
                       event="reverted", extra={"model": model})
        else:
            net.notify(_("adopted.title", model=model),
                       _("adopted.body", model=model, old=old,
                         targets=docker_env.join_names(docker_env.target_names())),
                       ["white_check_mark"], 3, back, event="adopted", extra={"model": model, "previous": old})
        log(f"{'rollback to' if rollback else 'adoption of'} {model}: {'ok' if not failures else 'failed'}")
        return True
    finally:
        _progress.clear()
        _run_lock.release()


def local_digest(model):
    try:
        return ollama.local_models().get(docker_env.full_name(model))
    except ollama.OllamaError:
        return None


def ignore_model(model, digest=""):
    mfull = docker_env.full_name(model)

    def write(st):
        rec = st.get("recommendation") or {}
        rec_digest = rec.get("digest") if docker_env.full_name(rec.get("model", "")) == mfull else None
        st["ignored"][mfull] = digest or rec_digest or "*"
        if docker_env.full_name(rec.get("model", "")) == mfull:
            rec["status"] = "ignored"
    update_state(write)
    log(f"{model} ignored")
    ollama.cleanup_pulled(only={mfull})


def unignore_model(model):
    mfull = docker_env.full_name(model)

    def write(st):
        ignored = st.get("ignored") or {}
        removed = bool(ignored.pop(mfull, None) or ignored.pop(model, None))
        return removed
    if update_state(write):
        log(f"{model} unignored")


def rollback_target(state, incumbent=None):
    """Model before the last adoption, if it succeeded and is recent enough (adopt.rollback_days)."""
    for a in state["adoptions"]:
        if a.get("kind") == "adopt":
            if not a.get("ok") or not a.get("from"):
                return None
            if time.time() - a.get("at", 0) >= CFG["adopt"]["rollback_days"] * 86400:
                return None
            if incumbent and (docker_env.full_name(a.get("to", "")) != docker_env.full_name(incumbent)
                              or docker_env.full_name(a["from"]) == docker_env.full_name(incumbent)):
                return None
            return a["from"]
        return None
    return None
