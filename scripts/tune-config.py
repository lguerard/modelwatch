#!/usr/bin/env python3
"""Update modelwatch YAML config presets (gpu-only, moe-hybrid, cpu-hybrid)
and explicit settings while preserving comments and formatting.

Examples:
    python3 scripts/tune-config.py /config/modelwatch.yml --preset moe-hybrid --dry-run
    python3 scripts/tune-config.py /config/modelwatch.yml --preset moe-hybrid --ollama-container ollama
    python3 scripts/tune-config.py /config/modelwatch.yml --preset gpu-only --min-prompt-speed-ratio 0.3
"""

import argparse
import difflib
import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _format_val(val):
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        return str(int(val)) if val.is_integer() else f"{val:g}"
    return str(val)


def _parse_meminfo_gb(text):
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
    return (kb / (1024 * 1024)) if kb is not None else None


def detect_ram_gb(container=None):
    if container:
        try:
            proc = subprocess.run(["docker", "exec", container, "cat", "/proc/meminfo"],
                                  capture_output=True, text=True, timeout=15)
            if proc.returncode == 0:
                return _parse_meminfo_gb(proc.stdout)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return None
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            return _parse_meminfo_gb(f.read())
    except OSError:
        return None


def _auto_offload_gb(reserve_gb, container=None):
    free_gb = detect_ram_gb(container)
    if free_gb is None:
        return 12
    usable = math.floor(free_gb - reserve_gb)
    return max(4, min(24, usable))


def _section_bounds(lines, section):
    """Return (header_idx, end_idx) for a top-level YAML mapping key, or None."""
    pat = re.compile(rf"^{re.escape(section)}\s*:\s*(?:#.*)?$")
    start = None
    for i, line in enumerate(lines):
        if start is None:
            if pat.match(line.rstrip("\r\n")):
                start = i
            continue
        stripped = line.lstrip(" \t")
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(stripped)
        if indent == 0:
            return start, i
    if start is not None:
        return start, len(lines)
    return None


def _set_section_key(lines, section, key, value):
    """Update, uncomment, or append ``key: value`` inside ``section`` while keeping comments."""
    val_s = _format_val(value)
    bounds = _section_bounds(lines, section)
    if bounds is None:
        if lines and lines[-1].strip():
            lines.append("\n")
        lines.append(f"{section}:\n")
        lines.append(f"  {key}: {val_s}\n")
        return lines

    start, end = bounds
    active_re = re.compile(rf"^([ \t]+){re.escape(key)}\s*:([^#\r\n]*?)([ \t]+#.*)?(\r?\n?)$")
    comment_re = re.compile(rf"^([ \t]+)#\s*{re.escape(key)}\s*:([^#\r\n]*?)([ \t]+#.*)?(\r?\n?)$")
    indent = "  "
    last_key_idx = start

    for i in range(start + 1, end):
        m = active_re.match(lines[i])
        if m:
            indent, comment, nl = m[1], m[3] or "", m[4] or "\n"
            lines[i] = f"{indent}{key}: {val_s}{comment}{nl}"
            return lines
        raw = lines[i]
        stripped = raw.lstrip(" \t")
        if stripped and not stripped.startswith("#"):
            cur_indent = raw[:len(raw) - len(stripped)]
            if len(cur_indent) <= len(indent) or last_key_idx == start:
                indent = cur_indent
            last_key_idx = i

    for i in range(start + 1, end):
        m = comment_re.match(lines[i])
        if m:
            ind, comment, nl = m[1], m[3] or "", m[4] or "\n"
            lines[i] = f"{ind}{key}: {val_s}{comment}{nl}"
            return lines

    insert_at = last_key_idx + 1
    lines.insert(insert_at, f"{indent}{key}: {val_s}\n")
    return lines


def apply_updates(text, updates):
    lines = text.splitlines(keepends=True)
    for section, key, value in updates:
        lines = _set_section_key(lines, section, key, value)
    return "".join(lines)


def _validate_with_mw(path):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    try:
        from mw.config import build_config
        from mw.yaml_parser import load_data_file
    except ImportError:
        return None
    raw = load_data_file(path) or {}
    cfg = build_config(raw, environ=os.environ, path=path)
    return cfg


def _parse_bool_arg(text):
    low = str(text).strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def build_parser():
    p = argparse.ArgumentParser(description="Tune modelwatch YAML config for GPU-only, MoE-hybrid, or CPU-hybrid runs.")
    p.add_argument("config", help="Path to modelwatch.yml / .yaml")
    p.add_argument("--preset", choices=("gpu-only", "moe-hybrid", "cpu-hybrid"),
                   help="Apply a preset profile")
    p.add_argument("--ollama-container", help="Docker container name for RAM detection (docker exec ... /proc/meminfo)")
    p.add_argument("--vram-budget-gb", type=float)
    p.add_argument("--max-download-gb", type=float)
    p.add_argument("--offload-ram-gb", type=float)
    p.add_argument("--ram-reserve-gb", type=float)
    p.add_argument("--min-speed-ratio", type=float)
    p.add_argument("--min-prompt-speed-ratio", type=float)
    p.add_argument("--max-avg-seconds", type=float)
    p.add_argument("--require-full-gpu", type=_parse_bool_arg, metavar="{true,false}")
    p.add_argument("--think", choices=("false", "true", "low", "medium", "high"))
    p.add_argument("--confirm-close", type=_parse_bool_arg, metavar="{true,false}")
    p.add_argument("--dry-run", action="store_true", help="Print unified diff without modifying the file")
    p.add_argument("--no-backup", action="store_true", help="Do not create a .bak copy before writing")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not os.path.exists(args.config):
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 1

    updates = []
    reserve = args.ram_reserve_gb if args.ram_reserve_gb is not None else 4.0
    if args.preset == "gpu-only":
        updates.extend([
            ("discovery", "offload_ram_gb", 0),
            ("discovery", "max_download_gb", 12),
            ("decision", "require_full_gpu", True),
            ("decision", "min_prompt_speed_ratio", 0.3),
            ("decision", "max_avg_seconds", 30),
        ])
    elif args.preset in ("moe-hybrid", "cpu-hybrid"):
        offload = args.offload_ram_gb if args.offload_ram_gb is not None else _auto_offload_gb(
            reserve, args.ollama_container
        )
        updates.extend([
            ("discovery", "offload_ram_gb", offload),
            ("discovery", "ram_reserve_gb", reserve),
            ("discovery", "max_download_gb", 25),
            ("decision", "require_full_gpu", args.preset == "moe-hybrid"),
            ("decision", "min_prompt_speed_ratio", 0.3),
            ("decision", "max_avg_seconds", 30),
        ])

    explicit = [
        ("discovery", "vram_budget_gb", args.vram_budget_gb),
        ("discovery", "max_download_gb", args.max_download_gb),
        ("discovery", "offload_ram_gb", args.offload_ram_gb),
        ("discovery", "ram_reserve_gb", args.ram_reserve_gb),
        ("decision", "min_speed_ratio", args.min_speed_ratio),
        ("decision", "min_prompt_speed_ratio", args.min_prompt_speed_ratio),
        ("decision", "max_avg_seconds", args.max_avg_seconds),
        ("decision", "require_full_gpu", args.require_full_gpu),
        ("ollama", "think", args.think),
        ("decision", "confirm_close", args.confirm_close),
    ]
    for sec, key, val in explicit:
        if val is not None:
            updates.append((sec, key, val))

    if not updates:
        print("nothing to update: pass --preset or at least one setting override", file=sys.stderr)
        return 1

    # Deduplicate keeping last value per (section, key)
    dedup = {}
    for sec, key, val in updates:
        dedup[(sec, key)] = val
    final_updates = [(sec, key, val) for (sec, key), val in dedup.items()]

    with open(args.config, encoding="utf-8") as f:
        old_text = f.read()
    new_text = apply_updates(old_text, final_updates)

    diff = "".join(difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{os.path.basename(args.config)}",
        tofile=f"b/{os.path.basename(args.config)}",
    ))
    if args.dry_run:
        sys.stdout.write(diff or "(no changes)\n")
        return 0

    if not diff:
        print("no changes needed")
        return 0

    bak = args.config + ".bak"
    if not args.no_backup:
        shutil.copy2(args.config, bak)
    try:
        with open(args.config, "w", encoding="utf-8") as f:
            f.write(new_text)
        _validate_with_mw(args.config)
    except Exception as exc:
        if not args.no_backup and os.path.exists(bak):
            shutil.copy2(bak, args.config)
        print(f"error: validation failed ({exc})", file=sys.stderr)
        return 1

    sys.stdout.write(diff)
    print(f"updated {args.config}" + ("" if args.no_backup else f" (backup: {bak})"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
