"""Candidate discovery across curated families, ollama.com, and Hugging Face."""

import concurrent.futures
import hashlib
import itertools
import json
import re
import threading
import urllib.parse

from . import docker_env, net, ollama
from .config import CFG, GIB, _, fmt

_MODEL_BLOCK = re.compile(r"<li[^>]*x-test-model[^>]*>(.*?)</li>", re.S)
_HREF = re.compile(r'href="/library/([a-z0-9][a-z0-9._-]*)"', re.I)
_CAP = re.compile(r"x-test-capability[^>]*>\s*([^<\s][^<]*?)\s*<", re.I)
_SIZE = re.compile(r"x-test-size[^>]*>\s*([^<\s][^<]*?)\s*<", re.I)
_PULLS = re.compile(r"x-test-pull-count[^>]*>\s*([0-9][0-9.,]*\s*[KMB]?)\s*<", re.I)


def hf_headers(url, extra=None):
    hdrs = dict(extra or {})
    d = CFG["discovery"]
    tok = d.get("hf_token")
    if tok and (url.startswith(d["hf_api"]) or url.startswith(d["hf_registry"])):
        hdrs.setdefault("Authorization", f"Bearer {tok}")
    return hdrs


def _default_fetch(url, extra_headers=None):
    return net.http_req(url, hf_headers(url, extra_headers), timeout=20, retries=2)


def parse_pulls(text):
    """"1.2M" -> 1200000; None if unreadable."""
    m = re.fullmatch(r"([0-9][0-9.,]*)\s*([KMB]?)", (text or "").strip(), re.I)
    if not m:
        return None
    num = m[1].replace(",", "") if m[2] else m[1].replace(",", "").replace(".", "")
    try:
        return int(float(num) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m[2].upper()])
    except ValueError:
        return None


def parse_library_html(html):
    """[{name, caps, sizes, pulls}] in page order (best effort, never raises).

    Each model is a ``<li x-test-model>`` block with its capabilities
    (``x-test-capability``) and sizes (``x-test-size``). If the page changes
    shape, falls back to the bare /library/<name> links.
    """
    out, seen = [], set()
    html = re.sub(r"<!--.*?-->", "", html or "", flags=re.S)
    for block in _MODEL_BLOCK.findall(html):
        m = _HREF.search(block)
        if not m or m[1] in seen:
            continue
        seen.add(m[1])
        pulls = _PULLS.search(block)
        out.append({"name": m[1], "caps": [c.strip().lower() for c in _CAP.findall(block)],
                    "sizes": [s.strip().lower() for s in _SIZE.findall(block)],
                    "pulls": parse_pulls(pulls[1]) if pulls else None})
    if not out:
        for name in _HREF.findall(html or ""):
            if name not in seen:
                seen.add(name)
                out.append({"name": name, "caps": [], "sizes": [], "pulls": None})
    return out


def parse_tags_html(html, name):
    """Tags of an ollama.com/library/<name>/tags page."""
    tags = re.findall(r'href="/library/' + re.escape(name) + r':([a-z0-9][a-z0-9._-]*)"', html or "", re.I)
    return list(dict.fromkeys(tags))


def _page_category(url):
    return (urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("c") or [None])[0]


def _page_url(url, page):
    return url if page == 1 else url + ("&" if "?" in url else "?") + f"page={page}"


def _fetch_site_list(fetch, url, page_count):
    names, pos, chunks, local_notes = set(), 0, [], []
    for page in range(1, page_count + 1):
        status, _h, body = fetch(_page_url(url, page))
        if status != 200:
            if page == 1:
                local_notes.append(_("note.http", url=url, status=status or "—"))
            break
        found = parse_library_html(body.decode(errors="replace"))
        new = [f for f in found if f["name"] not in names]
        if not new:
            if page == 1:
                local_notes.append(_("note.no_models", url=url))
            break
        names.update(f["name"] for f in new)
        chunks.append((url, pos, new))
        pos += len(new)
    return chunks, local_notes


def _site_pages(fetch, notes):
    """(list url, position of its first model, models) for each page read.

    Pages after the first stop as soon as one brings no new model (or the
    site ignores the page number): never worse than one page.
    """
    d = CFG["discovery"]
    pages, page_count = d["search_pages"], d["search_page_count"]
    conc = int(d.get("concurrency") or 1)
    if conc > 1 and len(pages) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(conc, len(pages))) as pool:
            results = list(pool.map(lambda u: _fetch_site_list(fetch, u, page_count), pages))
    else:
        results = [_fetch_site_list(fetch, u, page_count) for u in pages]
    for chunks, local_notes in results:
        notes.extend(local_notes)
        for chunk in chunks:
            yield chunk


_HF_MOE_PARAMS = re.compile(r"(?<![a-z0-9])(\d+)x(\d+(?:\.\d+)?)b(?![a-z])", re.I)
_HF_PARAMS = re.compile(r"(?<![a-z0-9])(?:[ea])?(\d+(?:\.\d+)?)b(?![a-z])", re.I)
_HF_QUANT_RE = re.compile(
    r"(?<![a-z0-9])((?:ud-)?(?:[it]?q[1-8](?:_[01k](?:_[a-z0-9]+)?)?|mxfp4(?:_[a-z0-9]+)?))(?![a-z0-9]|_[a-z])",
    re.I,
)

_HF_SKIP_PIPELINES = {
    "feature-extraction", "sentence-similarity", "text-to-image", "text-to-video", "text-to-speech",
    "automatic-speech-recognition", "audio-to-audio", "image-classification", "object-detection",
    "zero-shot-classification", "text-classification", "token-classification", "fill-mask",
}

_HF_TRUSTED_OWNERS = {
    "unsloth", "ggml-org", "bartowski", "lmstudio-community", "mradermacher",
    "qwen", "mistralai", "google", "meta-llama", "microsoft", "nvidia", "zai-org",
    "liquidai", "allenai", "deepseek-ai", "openbmb", "minimaxai", "moonshotai",
}

_HF_BASE_REPO = re.compile(r"(?:^|[-_])(?:base|pt)(?:[-_.]gguf)?$", re.I)
_HF_INSTRUCT_REPO = re.compile(r"(?:^|[-_])(?:it|instruct|chat)(?:[-_.]|$)", re.I)


def _hf_repo_params(repo_name):
    moe = [float(a) * float(b) * 0.75 for a, b in _HF_MOE_PARAMS.findall(repo_name)]
    dense = [float(m) for m in _HF_PARAMS.findall(repo_name)]
    vals = moe + dense
    return max(vals) if vals else None


def _hf_list(fetch, notes, sort, limit, pipeline=None, author=None):
    """One Hugging Face model list (GGUF, optional pipeline/author), or []."""
    d = CFG["discovery"]
    q_pipe = f"&pipeline_tag={urllib.parse.quote(pipeline)}" if pipeline else ""
    q_auth = f"&author={urllib.parse.quote(author)}" if author else ""
    url = (f"{d['hf_api']}/api/models?library=gguf{q_pipe}{q_auth}&sort={sort}&direction=-1"
           f"&limit={limit}&expand%5B%5D=downloads&expand%5B%5D=tags&expand%5B%5D=siblings"
           f"&expand%5B%5D=pipeline_tag")
    status, _h, body = fetch(url)
    if status != 200:
        notes.append(_("note.http", url=url, status=status or "—"))
        return []
    try:
        items = json.loads(body)
    except ValueError:
        items = None
    if not isinstance(items, list):
        notes.append(_("note.no_models", url=url))
        return []
    return [i for i in items if isinstance(i, dict)]


def hf_quants(item):
    """Quantizations of a repository that Ollama can pull (hf_quants order),
    and whether it has a vision projector; (None, None) if its files are unknown."""
    files = [str(f.get("rfilename") or "") for f in item.get("siblings") or [] if isinstance(f, dict)]
    if not files:
        return None, None
    ggufs = [f.lower() for f in files if f.lower().endswith(".gguf")]
    is_proj = lambda f: "mmproj" in f or "projector" in f
    model_ggufs = [f for f in ggufs if not is_proj(f)]
    has_proj = any(is_proj(f) for f in ggufs)
    quants = [q for q in CFG["discovery"]["hf_quants"]
              if any(re.search((r"(?<![a-z0-9])" if q.lower().startswith("ud-") else r"(?<![a-z0-9])(?<!ud-)")
                               + re.escape(q.lower()) + r"(?![a-z0-9]|_[a-z])", f)
                     for f in model_ggufs)]
    if not quants:
        seen_q = {}
        for f in model_ggufs:
            for m in _HF_QUANT_RE.findall(f):
                q = m.upper()
                seen_q.setdefault(q, q)
        quants = sorted(seen_q, key=lambda q: (-_quant_min_gb_per_b(q), q))
    return quants, has_proj


def hf_families(fetch, notes):
    """GGUF repositories on Hugging Face that Ollama can run: the most
    downloaded, trending ones, and fresh releases from trusted quantizers
    (new models have few downloads yet), up to 3 uploaders per base model
    (trusted owners first), with a vision projector when vision is required."""
    d = CFG["discovery"]
    if not d["hf_search"]:
        return []
    vision = "vision" in d["required_capabilities"]
    n = int(d["hf_search"]) * 3
    if vision:
        specs = [("image-text-to-text", "downloads", False, False, None),
                 ("image-text-to-text", "trendingScore", True, False, None),
                 ("any-to-any", "downloads", False, False, None),
                 ("any-to-any", "trendingScore", True, False, None),
                 (None, "downloads", False, True, None),
                 (None, "trendingScore", True, True, None)]
    else:
        specs = [("text-generation", "downloads", False, False, None),
                 ("text-generation", "trendingScore", True, False, None),
                 ("image-text-to-text", "downloads", False, False, None),
                 ("image-text-to-text", "trendingScore", True, False, None),
                 ("any-to-any", "downloads", False, False, None),
                 ("any-to-any", "trendingScore", True, False, None)]
    for auth in d.get("hf_authors") or []:
        specs.append((None, "lastModified", True, vision, auth))

    def run_spec(spec):
        pipe, sort, is_trending, require_proj, author = spec
        local_notes = []
        limit = min(n, 40) if author else n
        items = _hf_list(fetch, local_notes, sort, limit, pipeline=pipe, author=author)
        if not is_trending:
            items = [i for i in items if (i.get("downloads") or 0) >= d["hf_min_downloads"]]
        return [(i, is_trending, require_proj) for i in items], local_notes

    conc = int(d.get("concurrency") or 1)
    if conc > 1 and len(specs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(conc, len(specs))) as pool:
            fetched = list(pool.map(run_spec, specs))
    else:
        fetched = [run_spec(s) for s in specs]
    lists = []
    for rows, local_notes in fetched:
        notes.extend(local_notes)
        lists.append(rows)
    merged, ids = [], set()
    for group in itertools.zip_longest(*lists):
        for entry in group:
            if not entry:
                continue
            item, is_trending, require_proj = entry
            repo = str(item.get("id") or item.get("modelId") or "")
            if repo and repo not in ids:
                ids.add(repo)
                merged.append((item, repo, is_trending, require_proj))
    min_bpp = min((_quant_min_gb_per_b(q) for q in d["hf_quants"]), default=0.35)
    out, base_counts = [], {}
    for item, repo, _is_trending, require_proj in merged:
        if "/" not in repo:
            continue
        pipe = str(item.get("pipeline_tag") or "").lower()
        if pipe in _HF_SKIP_PIPELINES or "embed" in repo.lower() or "rerank" in repo.lower():
            continue
        repo_name = repo.split("/", 1)[1]
        if _HF_BASE_REPO.search(repo_name) and not _HF_INSTRUCT_REPO.search(repo_name):
            continue
        tags = [str(t) for t in item.get("tags") or []]
        base = next((t.split(":")[-1] for t in tags if t.startswith("base_model:")), None) \
            or re.sub(r"[-_.]gguf$", "", repo_name, flags=re.I)
        base = base.lower()
        if base_counts.get(base, 0) >= 3:
            continue
        quants, projector = hf_quants(item)
        if quants is not None:     # files known: no request for what Ollama could not use
            if not quants or (vision and not projector):
                continue
        elif require_proj:
            continue
        if require_proj and not projector:
            continue
        params = _hf_repo_params(repo_name)
        is_moe = bool(_MOE.search(repo)) or any(t.lower() in ("moe", "mixture-of-experts") for t in tags)
        repo_min_bpp = min((_quant_min_gb_per_b(q) for q in quants), default=min_bpp) if quants else min_bpp
        if params and params * repo_min_bpp > d["vram_budget_gb"] + offload_gb(repo, is_moe=is_moe):
            continue
        base_counts[base] = base_counts.get(base, 0) + 1
        caps = ["vision"] if (vision or projector or pipe in ("image-text-to-text", "any-to-any")) else []
        out.append({"name": f"hf.co/{repo}", "caps": caps, "sizes": [], "moe": is_moe,
                    "pulls": item.get("downloads"), "source": "huggingface", "quants": quants, "base": base})
        if len(base_counts) >= d["hf_search"]:
            break
    # Keep each base's first-seen rank position while preferring trusted uploaders for that base.
    base_order, by_base = [], {}
    for entry in out:
        b = entry["base"]
        if b not in by_base:
            base_order.append(b)
            by_base[b] = []
        by_base[b].append(entry)
    ordered = []
    for b in base_order:
        group = by_base[b]
        group.sort(key=lambda e: e["name"].split("/", 2)[1].lower() not in _HF_TRUSTED_OWNERS)
        ordered.extend(group)
    return ordered


def discover_families(fetch=None):
    """[{name, caps, sizes, rank, source}]: curated families first, then the
    ollama.com pages (newest and popular interleaved), then Hugging Face.

    Curated families are proven general models: they come before the site's
    novelties, many of which are experimental repositories.
    """
    fetch = fetch or _default_fetch
    d = CFG["discovery"]
    families, notes = {}, []
    for i, name in enumerate(d["families"]):
        families[name] = {"name": name, "caps": [], "sizes": [], "pulls": None, "rank": i, "source": "curated"}
    site, newest_order, popular_items = {}, [], []
    for url, pos0, found in _site_pages(fetch, notes):
        cat = _page_category(url)
        is_newest = "o=newest" in url or "sort=newest" in url
        for pos, item in enumerate(found, pos0):
            caps = item["caps"]
            if cat and cat not in caps:          # the page is filtered on this capability
                caps = caps + [cat]
            prev = site.get(item["name"])
            if prev:
                prev["sizes"] = prev["sizes"] or item["sizes"]
                prev["pulls"] = prev["pulls"] or item.get("pulls")
                for c in caps:
                    if c not in prev["caps"]:
                        prev["caps"].append(c)
            else:
                site[item["name"]] = dict(item, caps=caps, pos=pos, source="ollama.com")
            if is_newest and item["name"] not in newest_order:
                newest_order.append(item["name"])
            elif not is_newest and item["name"] not in popular_items:
                popular_items.append(item["name"])
    for name, item in site.items():
        if name in families:
            families[name]["sizes"] = families[name]["sizes"] or item["sizes"]
            families[name]["pulls"] = item.get("pulls")
            if not families[name]["caps"] and item["caps"]:
                families[name]["caps"] = list(item["caps"])
            continue
        if item.get("pulls") is not None and item["pulls"] < d["min_pulls"]:
            notes.append(_("note.pulls", name=name, pulls=item["pulls"], min=int(d["min_pulls"])))
            continue
        families[name] = item
    pop_names = sorted((n for n in popular_items if n in families and families[n]["source"] != "curated"),
                       key=lambda n: (-(families[n].get("pulls") or 0), families[n].get("pos", 0)))
    new_names = [n for n in newest_order if n in families and families[n]["source"] != "curated"]
    ordered, seen_ord = [], set()
    for pair in itertools.zip_longest(pop_names, new_names):
        for n in pair:
            if n and n not in seen_ord:
                seen_ord.add(n)
                ordered.append(families[n])
    for fam in families.values():
        if fam["source"] != "curated" and fam["name"] not in seen_ord:
            ordered.append(fam)
    base_rank = max(100, len(d["families"]))
    for i, fam in enumerate(ordered):
        fam["rank"] = base_rank + 2 * i
    # Interleaved with ollama.com, each by its own rank.
    for i, fam in enumerate(hf_families(fetch, notes)):
        families.setdefault(fam["name"], dict(fam, rank=base_rank + 1 + 2 * i))
    return list(families.values()), notes


def wants_family(fam):
    """Rule out early what cannot replace the current model (known capabilities only)."""
    caps = fam.get("caps") or []
    if "embed" in fam["name"] or "embedding" in caps:
        return False
    need = [c for c in CFG["discovery"]["required_capabilities"] if c != "completion"]
    return not caps or all(c in caps for c in need)


def _registry_tags_status(name, fetch=None):
    """(tags_or_None, explicitly_absent_bool)."""
    fetch = fetch or _default_fetch
    d = CFG["discovery"]
    st1, _h, body1 = fetch(f"{d['registry']}/v2/library/{name}/tags/list")
    if st1 == 200:
        try:
            tags = json.loads(body1).get("tags") or []
            if tags:
                return tags, False
        except ValueError:
            pass
    st2, _h, body2 = fetch(f"{d['site']}/library/{name}/tags")
    if st2 == 200:
        tags = parse_tags_html(body2.decode(errors="replace"), name)
        if tags:
            return tags, False
    return None, (st1 == 404 and st2 == 404)


def registry_tags(name, fetch=None):
    """Tags of a family: registry, else the ollama.com page, else None."""
    return _registry_tags_status(name, fetch)[0]


# nvfp4 / fp8: Blackwell/Hopper formats; mlx: Apple. No need to pull them to
# find out they do not run on a consumer card. "-cloud": runs on Ollama's
# servers, not on your card.
_TAG_UNSUPPORTED = re.compile(r"(nvfp4|fp8|mlx|fp32|-text\b|-base\b|(?:^|[-_])cloud\b)", re.I)


_FAM_VER = re.compile(r"^([a-z][a-z0-9_-]*?)(\d+)(?:\.(\d+))?(-[a-z][a-z0-9_-]*)?$", re.I)


def successor_families(family):
    """Speculative next-generation family names derived from the incumbent family."""
    if not family or "/" in family:
        return []
    m = _FAM_VER.fullmatch(family.strip())
    if not m:
        return []
    prefix, maj_s, min_s, suffix = m[1], m[2], m[3], m[4] or ""
    maj = int(maj_s)
    out = []
    if min_s is not None:
        minor = int(min_s)
        out.extend([f"{prefix}{maj}.{minor + 1}{suffix}", f"{prefix}{maj + 1}{suffix}"])
    else:
        out.extend([f"{prefix}{maj + 1}{suffix}", f"{prefix}{maj}.5{suffix}"])
    if suffix:
        out.append(f"{prefix}{maj + 1}")
    return [x for x in dict.fromkeys(out) if x != family]


def _quant_min_gb_per_b(tag):
    t = tag.lower()
    if "fp16" in t or "bf16" in t:
        return 1.8
    if re.search(r"(?<![a-z0-9])q8", t):
        return 0.95
    if re.search(r"(?<![a-z0-9])(ud-)?q6", t):
        return 0.72
    if re.search(r"(?<![a-z0-9])(ud-)?q5", t):
        return 0.60
    if "mxfp4" in t:
        return 0.55
    if re.search(r"(?<![a-z0-9])(ud-|i)?q4", t):
        return 0.45
    if re.search(r"(?<![a-z0-9])(ud-|i)?q3", t):
        return 0.33
    if re.search(r"(?<![a-z0-9])(ud-|t|i)?q2", t):
        return 0.22
    if re.search(r"(?<![a-z0-9])(ud-|t|i)q1", t):
        return 0.20
    return 0.22


_MOE = re.compile(r"(?<![a-z0-9])(?:a\d+(?:\.\d+)?b|\d+x\d+(?:\.\d+)?b|moe|mixtral)(?![a-z0-9])", re.I)


def offload_gb(model, is_moe=None, free_ram_gb=None):
    """RAM this model may spill into: a mixture of experts (by name, HF tag,
    or GGUF expert_count), or any model when require_full_gpu is False,
    capped by available RAM minus ram_reserve_gb when measured."""
    cfg_off = float(CFG["discovery"]["offload_ram_gb"] or 0)
    if cfg_off <= 0:
        return 0.0
    allowed = (not CFG["decision"]["require_full_gpu"]) or (
        is_moe if is_moe is not None else bool(_MOE.search(model or ""))
    )
    if not allowed:
        return 0.0
    if free_ram_gb is not None:
        reserve = float(CFG["discovery"].get("ram_reserve_gb") or 0)
        return round(min(cfg_off, max(0.0, float(free_ram_gb) - reserve)), 2)
    return cfg_off


def is_moe_tag(tag):
    return bool(re.search(r"(?:^|[-_])\d+x\d+(?:\.\d+)?b(?:$|[-_])", tag, re.I))


def size_rank(tag):
    t = tag.lower()
    m = re.search(r"(?:^|[-_])(\d+)x(\d+(?:\.\d+)?)b(?:$|[-_])", t)
    if m:
        return float(m[1]) * float(m[2])
    bmatches = re.findall(r"(?:^|[-_])([ea]?)(\d+(?:\.\d+)?)b(?:$|[-_])", t)
    if bmatches:
        non_active = [float(num) for pfx, num in bmatches if pfx != "a"]
        return non_active[0] if non_active else float(bmatches[0][1])
    m = re.search(r"(?:^|[-_])(\d+(?:\.\d+)?)m(?:$|[-_])", t)
    if m:
        return float(m[1]) / 1000.0
    return 0.0


def size_bucket(tag):
    t = tag.lower()
    r = size_rank(t)
    if r == 0.0:
        return (0.0, t)
    if is_moe_tag(t):
        return (r, "moe")
    ma = re.search(r"(?:^|[-_])(a\d+(?:\.\d+)?b)(?:$|[-_])", t)
    if ma and not re.match(r"^a\d+(?:\.\d+)?b(?:$|[-_])", t):
        return (r, ma[1])
    m = re.search(r"(?:^|[-_])([ea])\d+(?:\.\d+)?b(?:$|[-_])", t)
    return (r, m[1] if m else "")


def plausible_tags(tags, budget_gb=None, free_ram_gb=None):
    """Tags worth measuring: normal sizes and quantizations that can plausibly fit the budget."""
    budget_gb = CFG["discovery"]["vram_budget_gb"] if budget_gb is None else budget_gb
    valid = [t for t in tags if not _TAG_UNSUPPORTED.search(t)]
    keep = [t for t in valid if t != "latest"
            and (re.match(r"^(?:mini|nano|small|flash|lite|tiny|edge|air|fast|bolt|lightning|scout|vision|vl)(?:$|[-_])", t, re.I)
                 or (size_rank(t) > 0
                     and (is_moe_tag(t)
                          or size_rank(t) * _quant_min_gb_per_b(t)
                          <= budget_gb + offload_gb(t, free_ram_gb=free_ram_gb))))]
    return (keep or valid)[:80]


def probe_tags(name, sizes, manifest_fn):
    """Existing tags guessed from the sizes when the tag list is unknown: the
    bare size first, its variants only if it exists."""
    sizes = [s for s in sizes
             if re.fullmatch(r"[ea]?\d+(?:\.\d+)?[bm](?:-a\d+(?:\.\d+)?[bm])?|\d+x\d+(?:\.\d+)?b|mini|nano|small|flash|lite|tiny|edge", s, re.I)] \
        or CFG["discovery"]["size_tags"]
    for size in sizes:
        if not manifest_fn(name, size):
            continue
        for suffix in CFG["discovery"]["tag_suffixes"]:
            yield size + suffix


def manifest_url(name, tag):
    """Manifest URL: Ollama's library, or Hugging Face for "hf.co/..."."""
    d = CFG["discovery"]
    for host in ("hf.co/", "huggingface.co/"):
        if name.startswith(host):
            return f"{d['hf_registry']}/v2/{name[len(host):]}/manifests/{tag}"
    path = name if "/" in name else f"library/{name}"
    return f"{d['registry']}/v2/{path}/manifests/{tag}"


def manifest_detail(name, tag, fetch=None):
    """(digest, size in bytes, config_digest) of a tag according to the registry, or None."""
    fetch = fetch or (lambda url: _default_fetch(url, {"Accept": "application/vnd.docker.distribution.manifest.v2+json"}))
    status, headers, body = fetch(manifest_url(name, tag))
    if status != 200:
        return None
    try:
        data = json.loads(body)
    except ValueError:
        return None
    size = sum(int(layer.get("size") or 0) for layer in data.get("layers") or [])
    if not size:
        return None
    digest = (headers.get("Docker-Content-Digest") if hasattr(headers, "get") else None) \
        or hashlib.sha256(body).hexdigest()
    cfg_digest = (data.get("config") or {}).get("digest")
    return ollama.norm_digest(digest), size, cfg_digest


def manifest(name, tag, fetch=None):
    """(digest, size in bytes) of a tag according to the registry, or None."""
    res = manifest_detail(name, tag, fetch)
    return (res[0], res[1]) if res else None


def model_requires(name, tag, fetch=None, config_digest=None):
    """Minimum Ollama version the model's config asks for ("requires"), or None."""
    fetch = fetch or (lambda url: _default_fetch(url, {"Accept": "application/vnd.docker.distribution.manifest.v2+json"}))
    url = manifest_url(name, tag)
    digest = config_digest
    if not digest:
        status, _h, body = fetch(url)
        if status != 200:
            return None
        try:
            digest = (json.loads(body).get("config") or {}).get("digest")
        except (ValueError, AttributeError):
            return None
    if not digest:
        return None
    status, _h, body = fetch(url.rsplit("/manifests/", 1)[0] + f"/blobs/{digest}")
    if status != 200:
        return None
    try:
        req = json.loads(body).get("requires")
    except (ValueError, AttributeError):
        return None
    return str(req) if req else None


_UNQUANTIZED_TAG = re.compile(r"(?:^|[-_])(?:fp16|bf16|f16)(?:$|[-_])", re.I)


def _bucket_rank(entry):
    tag = entry["model"].rsplit(":", 1)[-1]
    return (entry["tier"], 1 if _UNQUANTIZED_TAG.search(tag) else 0, -entry["size"])


def offload_limit(state):
    """Smallest model file size (GB) known to offload on this card at current num_ctx, or None."""
    if not CFG["decision"]["require_full_gpu"]:
        return None
    lim = state.get("vram_offload_gb")
    if not lim:
        return None
    ctx = state.get("vram_offload_ctx")
    if ctx and CFG["ollama"]["num_ctx"] < ctx:
        return None
    return float(lim)


def _vram_headroom_gb():
    ctx_gb = max(0.7, 0.7 * CFG["ollama"]["num_ctx"] / 8192)
    return ctx_gb, max(1.0, ctx_gb + 0.3)


def fits_budget(size_bytes, ceiling_gb=None, model="", offload_limit_gb=None, is_moe=None, free_ram_gb=None):
    """Does it fit? File size + context under the budget, and under
    the VRAM actually free as measured by previous runs (plus offload_ram_gb
    for a mixture of experts, capped by available RAM)."""
    d = CFG["discovery"]
    ctx_gb, headroom = _vram_headroom_gb()
    gb, extra = size_bytes / GIB, offload_gb(model, is_moe=is_moe, free_ram_gb=free_ram_gb)
    if ceiling_gb and gb * 1.05 + ctx_gb > ceiling_gb + extra:
        return False
    if offload_limit_gb and gb >= offload_limit_gb + extra - 0.05:
        return False
    return gb <= d["vram_budget_gb"] - headroom + extra and gb <= d["max_download_gb"]


def fit_reason(model, fit, is_moe=None, free_ram_gb=None):
    """Why the measured fit rules the model out, or None.

    A mixture of experts (or any model when require_full_gpu is False) may
    spill up to offload_ram_gb into RAM (capped by free RAM minus reserve):
    Ollama then takes only the VRAM that is free, so the VRAM budget does
    not apply.
    """
    size, vram = fit.get("size", 0), fit.get("size_vram", 0)
    moe_flag = is_moe if is_moe is not None else fit.get("is_moe")
    ram_free = free_ram_gb if free_ram_gb is not None else fit.get("ram_free_gb")
    eff_offload = offload_gb(model, is_moe=moe_flag, free_ram_gb=ram_free)
    if vram < size:
        if eff_offload > 0 and size - vram <= eff_offload * GIB:
            return None
        if offload_gb(model, is_moe=moe_flag) > 0 and ram_free is not None:
            return _("why.ram_offload", ram=fmt((size - vram) / GIB), limit=fmt(eff_offload))
        if CFG["decision"]["require_full_gpu"]:
            return ollama.offload_reason(fit)
    budget = CFG["discovery"]["vram_budget_gb"]
    if fit.get("vram_gb", 0) > budget:
        return _("why.vram", vram=fmt(fit["vram_gb"]), budget=fmt(budget))
    return None


def note_vram_ceiling(state, fit):
    """VRAM really available to Ollama, learnt from measurements: an
    offloaded model gives the limit, a model that fits raises it if needed."""
    if not fit or not fit.get("size"):
        return
    if fit.get("ram_free_gb") is not None:
        state["ram_free_gb"] = fit["ram_free_gb"]
    size_gb = round(fit["size"] / GIB, 2)
    if fit.get("free_gb") and state.get("vram_ceiling_gb") and fit["free_gb"] > state["vram_ceiling_gb"] + 0.5:
        state.pop("vram_offload_gb", None)
        state.pop("vram_offload_ctx", None)
    if fit["size_vram"] >= fit["size"]:
        if fit.get("vram_gb"):
            state["vram_max_fit_gb"] = max(state.get("vram_max_fit_gb") or 0, fit["vram_gb"])
        state["vram_max_fit_size_gb"] = max(state.get("vram_max_fit_size_gb") or 0, size_gb)
        if state.get("vram_offload_gb") and size_gb >= state["vram_offload_gb"]:
            state.pop("vram_offload_gb", None)
            state.pop("vram_offload_ctx", None)
    elif size_gb > (state.get("vram_max_fit_size_gb") or 0):
        prev = state.get("vram_offload_gb")
        state["vram_offload_gb"] = min(prev, size_gb) if prev else size_gb
        state["vram_offload_ctx"] = CFG["ollama"]["num_ctx"]
    if fit.get("free_gb"):             # measured directly: card empty of Ollama models
        state["vram_ceiling_gb"] = fit["free_gb"]
        return
    ceiling = state.get("vram_ceiling_gb")
    if fit["size_vram"] < fit["size"]:
        state["vram_ceiling_gb"] = max(fit["vram_gb"], state.get("vram_max_fit_gb") or 0)
    elif ceiling and fit["vram_gb"] > ceiling:
        state["vram_ceiling_gb"] = fit["vram_gb"]


def intrinsic_skip_reason(entry, state, model=""):
    """Re-evaluate a cached intrinsic rejection against current config; None if it should be retried."""
    if not isinstance(entry, dict):
        return None
    kind = entry.get("kind")
    if kind == "capability" and "capabilities" in entry:
        return ollama.capability_reason(entry["capabilities"])
    if kind == "vram" and isinstance(entry.get("fit"), dict):
        fit = entry["fit"]
        if entry.get("num_ctx") and CFG["ollama"]["num_ctx"] < entry["num_ctx"]:
            return None
        if CFG["decision"]["require_full_gpu"] and fit.get("size_vram", 0) < fit.get("size", 0):
            ceiling = state.get("vram_ceiling_gb")
            if ceiling and fit.get("free_gb") and ceiling > fit["free_gb"] + 0.5:
                return None
        return fit_reason(model, fit, free_ram_gb=state.get("ram_free_gb"))
    if kind == "speed":                # against another current model, or a looser ratio: retry
        inc, tps, inc_tps = state.get("_incumbent"), entry.get("tps"), entry.get("incumbent_tps")
        if (inc and entry.get("incumbent") != inc) or tps is None or not inc_tps \
                or tps >= CFG["decision"]["min_speed_ratio"] * inc_tps:
            return None
        return _("why.slow", tps=fmt(tps, 0), inc=fmt(inc_tps, 0))
    if kind == "prompt_speed":         # against another current model, or a looser/disabled ratio: retry
        inc, ptps, inc_ptps = state.get("_incumbent"), entry.get("prompt_tps"), entry.get("incumbent_prompt_tps")
        min_pr = CFG["decision"].get("min_prompt_speed_ratio", 0.0)
        if (inc and entry.get("incumbent") != inc) or min_pr <= 0 or ptps is None or not inc_ptps \
                or ptps >= min_pr * inc_ptps:
            return None
        return _("why.slow_prompt", tps=fmt(ptps, 0), inc=fmt(inc_ptps, 0))
    if kind == "load":                 # another Ollama may know this architecture
        have = state.get("ollama_version")
        return entry.get("reason") if not have or have == entry.get("ollama_version") else None
    return entry.get("reason")


def skip_reason(state, case_hash, model, digest, size, is_moe=None):
    """Why not (re)test this model; "previous" = already tested on other cases."""
    free_ram = state.get("ram_free_gb")
    if not fits_budget(size, model=model, is_moe=is_moe, free_ram_gb=free_ram) \
            or not fits_budget(size, state.get("vram_ceiling_gb"), model, offload_limit(state),
                               is_moe=is_moe, free_ram_gb=free_ram):
        return "budget"
    mfull = docker_env.full_name(model)
    keys = (f"{mfull}@{digest}", f"{model}@{digest}")
    if state["ignored"].get(mfull) in (digest, "*") or state["ignored"].get(model) in (digest, "*"):
        return _("skip.ignored")
    have = state.get("ollama_version")
    for k in keys:
        need = (state.get("needs_ollama") or {}).get(k)
        if need and (ollama.needs_newer(need, have) or not have):
            return _("skip.ollama", need=need, have=have or "?")
    for k in keys:
        if k in state["intrinsic"]:
            why = intrinsic_skip_reason(state["intrinsic"][k], state, model)
            if why:
                return why
    prev = next((state["results"][k] for k in keys if state["results"].get(k)), None)
    if prev and prev.get("case_hash") == case_hash and prev.get("suites"):
        return _("skip.done")
    return "previous" if (prev and prev.get("suites")) else None


def _order_picked(picked):
    """Sort candidates by (tier, nth), keeping priority items (rank < 0) first
    and interleaving curated vs automatically discovered sources at 2:1."""
    groups = {}
    for cand in picked:
        groups.setdefault((cand["tier"], cand.get("nth", 0)), []).append(cand)
    out = []
    for key in sorted(groups):
        grp = groups[key]
        priority = sorted((c for c in grp if c["rank"] < 0), key=lambda c: (c["rank"], -c["size"]))
        curated = sorted(
            (c for c in grp if c["rank"] >= 0 and c["source"] not in ("ollama.com", "huggingface")),
            key=lambda c: (c["rank"], -c["size"]),
        )
        auto = sorted(
            (c for c in grp if c["rank"] >= 0 and c["source"] in ("ollama.com", "huggingface")),
            key=lambda c: (c["rank"], -c["size"]),
        )
        interleaved = []
        ci = ai = 0
        while ci < len(curated) or ai < len(auto):
            for _step in range(2):
                if ci < len(curated):
                    interleaved.append(curated[ci])
                    ci += 1
            if ai < len(auto):
                interleaved.append(auto[ai])
                ai += 1
        out.extend(priority)
        out.extend(interleaved)
    return out


def discover(state, case_hash, incumbent, fetch=None, manifest_fn=None, limit=None, extras=None, installed=None):
    """This run's candidates, and what was seen on the way.

    Per family: the biggest tag that fits the budget (real size from the
    manifest), other than the current model, ignored models and evaluations
    already done on the same digest and the same cases. Extra models and
    the current family first, then curated families, then ollama.com.
    """
    d = CFG["discovery"]
    limit = d["max_candidates"] if limit is None else limit
    conc = max(1, int(d.get("concurrency") or 1))
    if installed is None:
        installed = state.get("_installed") or {}
    installed = {ollama.norm_digest(d_val): n for d_val, n in installed.items() if d_val}
    state = dict(state, _incumbent=docker_env.full_name(incumbent))
    man_cache, cfg_digests = {}, {}
    man_lock = threading.Lock()

    def get_manifest(name, tag):
        k = (name, tag)
        with man_lock:
            if k in man_cache:
                return man_cache[k]
        if manifest_fn:
            res = manifest_fn(name, tag)
            val = (res[0], res[1]) if res else None
            cfg_d = None
        else:
            res = manifest_detail(name, tag, fetch)
            val = (res[0], res[1]) if res else None
            cfg_d = res[2] if res else None
        with man_lock:
            man_cache[k] = val
            if cfg_d:
                cfg_digests[k] = cfg_d
        return val

    families, notes = discover_families(fetch)
    inc_family = docker_env.split_ref(docker_env.full_name(incumbent))[0]
    known_names = {f["name"] for f in families}
    if inc_family not in known_names:
        families.append({"name": inc_family, "caps": [], "sizes": [], "rank": 400, "source": "current family"})
        known_names.add(inc_family)
    for i, succ in enumerate(successor_families(inc_family)):
        if succ not in known_names:
            families.append({"name": succ, "caps": [], "sizes": [], "rank": -0.2 + i * 0.01, "source": "successor"})
            known_names.add(succ)
    ordered_fams = sorted(families, key=lambda f: (f["name"] != inc_family, f["rank"]))
    has_auto_fams = any(f.get("source") in ("ollama.com", "huggingface") for f in ordered_fams)
    wanted_non_hf = [f for f in ordered_fams if wants_family(f) and f.get("source") != "huggingface"]
    reg_cache = {}
    if conc > 1 and len(wanted_non_hf) > 1:
        prefetch = wanted_non_hf[:max(limit * 4, len(d["families"]) + 20)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            for fam, status in zip(prefetch, pool.map(lambda f: _registry_tags_status(f["name"], fetch), prefetch)):
                reg_cache[fam["name"]] = status

    seen, picked, hf_bases_covered = [], [], set()
    _ctx_gb, headroom = _vram_headroom_gb()
    free_ram = state.get("ram_free_gb")
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
        for fam in ordered_fams:
            curated_fams = {c["family"] for c in picked if c["tier"] == 0 and c["source"] not in ("ollama.com", "huggingface")}
            auto_fams = {c["family"] for c in picked if c["tier"] == 0 and c["source"] in ("ollama.com", "huggingface")}
            if len(auto_fams) >= 2 * limit:
                break
            if not has_auto_fams and len(curated_fams) >= 3 * limit:
                break
            if fam.get("source") == "curated" and len(curated_fams) >= 2 * limit:
                continue
            if not wants_family(fam):
                continue
            is_hf = fam.get("source") == "huggingface"
            fam_moe = fam.get("moe") if is_hf else None
            if is_hf:
                if fam.get("base") and fam["base"] in hf_bases_covered:
                    continue
                raw_names = fam.get("quants") or d["hf_quants"]
                hf_params = _hf_repo_params(fam["name"].split("/")[-1])
                cand_tags = [t for t in raw_names
                             if not (hf_params and hf_params * _quant_min_gb_per_b(t)
                                     > d["vram_budget_gb"] + offload_gb(fam["name"], is_moe=fam_moe, free_ram_gb=free_ram))]
                probed = False
            else:
                tags, absent = reg_cache.get(fam["name"]) or _registry_tags_status(fam["name"], fetch)
                if tags is not None:
                    cand_tags = [t for t in plausible_tags(tags, free_ram_gb=free_ram)
                                 if is_moe_tag(t) or size_rank(t) * _quant_min_gb_per_b(t)
                                 <= d["vram_budget_gb"] + offload_gb(t, free_ram_gb=free_ram)]
                    probed = False
                elif absent and not fam.get("sizes") and not get_manifest(fam["name"], "latest"):
                    cand_tags = []
                    probed = False
                else:
                    cand_tags = [t for t in probe_tags(fam["name"], fam.get("sizes") or (), get_manifest)
                                 if is_moe_tag(t) or size_rank(t) * _quant_min_gb_per_b(t)
                                 <= d["vram_budget_gb"] + offload_gb(t, free_ram_gb=free_ram)]
                    probed = True
            if conc > 1 and not is_hf and not probed and len(cand_tags) > 1:
                list(pool.map(lambda t: get_manifest(fam["name"], t), cand_tags))
            found = {}      # size_bucket -> best entry for that size
            exists, seen_before = False, len(seen)
            stopped_hf = False
            step = conc if (conc > 1 and is_hf) else len(cand_tags) or 1
            for start in range(0, len(cand_tags), step):
                chunk = cand_tags[start:start + step]
                if conc > 1 and is_hf and len(chunk) > 1:
                    list(pool.map(lambda t: get_manifest(fam["name"], t), chunk))
                for tag in chunk:
                    model = f"{fam['name']}:{tag}"
                    info = get_manifest(fam["name"], tag)
                    if not info:
                        continue
                    exists = True
                    digest, size = info
                    entry = {"model": model, "family": fam["name"], "digest": digest, "size": size,
                             "rank": -1 if fam["name"] == inc_family else fam["rank"], "source": fam["source"],
                             "caps": fam.get("caps") or [], "tier": 0}
                    if docker_env.full_name(model) == docker_env.full_name(incumbent):
                        continue
                    nd = ollama.norm_digest(digest)
                    if nd in installed and docker_env.full_name(installed[nd]) != docker_env.full_name(model):
                        seen.append(dict(entry, skip=_("skip.same", other=installed[nd])))
                        if is_hf:
                            if fam.get("base"):
                                hf_bases_covered.add(fam["base"])
                            stopped_hf = True
                            break
                        continue
                    if not fits_budget(size, model=model, is_moe=fam_moe, free_ram_gb=free_ram):
                        continue
                    if not fits_budget(size, state.get("vram_ceiling_gb"), model, offload_limit(state),
                                       is_moe=fam_moe, free_ram_gb=free_ram):
                        seen.append(dict(entry, skip=_("skip.too_big_free", gb=fmt(state.get("vram_ceiling_gb") or offload_limit(state)))))
                        continue
                    reason = skip_reason(state, case_hash, model, digest, size, is_moe=fam_moe)
                    if reason == "previous":
                        entry["tier"] = 1   # evaluated before, on other cases: only if there is room left
                    elif reason:
                        seen.append(dict(entry, skip=reason))
                        if is_hf:
                            ikind = ((state.get("intrinsic") or {}).get(f"{docker_env.full_name(model)}@{digest}")
                                     or (state.get("intrinsic") or {}).get(f"{model}@{digest}") or {}).get("kind")
                            if ikind != "vram":
                                if fam.get("base"):
                                    hf_bases_covered.add(fam["base"])
                                stopped_hf = True
                                break
                        continue
                    bkey = size_bucket(tag)
                    if bkey not in found or _bucket_rank(entry) < _bucket_rank(found[bkey]):
                        found[bkey] = entry
                    if is_hf:
                        if fam.get("base"):
                            hf_bases_covered.add(fam["base"])
                        stopped_hf = True
                        break                     # quantizations in order of preference
                if stopped_hf:
                    break
            for nth, key in enumerate(sorted(found, reverse=True)[:d["per_family"]]):
                picked.append(dict(found[key], nth=nth))
            if not found and len(seen) == seen_before and (exists or fam.get("source") != "successor"):
                why = (_("skip.no_fit", gb=fmt(min(d["vram_budget_gb"] - headroom, d["max_download_gb"])))
                       if exists else _("skip.no_tag"))
                seen.append({"model": fam["name"], "family": fam["name"], "source": fam["source"], "skip": why})
        # Asked for explicitly (discovery.extra_models): before the families.
        ext_refs = [docker_env.split_ref(r) for r in (extras if extras is not None else d["extra_models"])]
        if conc > 1 and len(ext_refs) > 1:
            list(pool.map(lambda nt: get_manifest(nt[0], nt[1]), ext_refs))
        for name, tag in ext_refs:
            model = f"{name}:{tag}"
            info = get_manifest(name, tag)
            if not info:
                notes.append(_("note.not_found", model=model))
                continue
            digest, size = info
            entry = {"model": model, "family": name, "digest": digest, "size": size, "rank": -0.5,
                     "source": "extra_models", "caps": [], "tier": 0}
            if docker_env.full_name(model) == docker_env.full_name(incumbent):
                continue
            nd = ollama.norm_digest(digest)
            if nd in installed and docker_env.full_name(installed[nd]) != docker_env.full_name(model):
                seen.append(dict(entry, skip=_("skip.same", other=installed[nd])))
                continue
            skip = skip_reason(state, case_hash, model, digest, size)
            if skip == "budget":
                lim_lbl = state.get("vram_ceiling_gb") or offload_limit(state)
                msg = (_("skip.too_big_free", gb=fmt(lim_lbl))
                       if fits_budget(size, model=model, free_ram_gb=free_ram) and lim_lbl
                       else _("skip.too_big", gb=fmt(size / GIB)))
                seen.append(dict(entry, skip=msg))
            elif skip == "previous":
                entry["tier"] = 1
                picked.append(entry)
            elif skip:
                seen.append(dict(entry, skip=skip))
            else:
                picked.append(entry)
        # Different models first: every family's biggest size before second sizes,
        # interleaving curated and automatically discovered sources (2:1).
        picked = _order_picked(picked)
        # Too new for this Ollama: known before pulling, the next ones take the slot.
        have, out, picked_digests = state.get("ollama_version"), [], {}
        reqs = {}
        if have and conc > 1 and len(picked) > 1:
            check_list = picked[:min(len(picked), max(limit * 2, limit))]

            def _req_for(cand):
                n, t = docker_env.split_ref(cand["model"])
                return cand["model"], model_requires(n, t, fetch, cfg_digests.get((n, t)))

            for m_key, req_val in pool.map(_req_for, check_list):
                reqs[m_key] = req_val
        for cand in picked:
            if len(out) >= limit:
                break
            nd = ollama.norm_digest(cand.get("digest"))
            if nd and nd in picked_digests:
                seen.append(dict(cand, skip=_("skip.same", other=picked_digests[nd])))
                continue
            if cand["model"] in reqs:
                need = reqs[cand["model"]]
            else:
                name, tag = docker_env.split_ref(cand["model"])
                need = model_requires(name, tag, fetch, cfg_digests.get((name, tag))) if have else None
            if need and ollama.needs_newer(need, have):
                seen.append(dict(cand, skip=_("skip.ollama", need=need, have=have), need_ollama=need))
                continue
            if nd:
                picked_digests[nd] = cand["model"]
            out.append(cand)
    return out, seen, notes
