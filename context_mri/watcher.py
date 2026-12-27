"""Zero-proxy real-time agent session watcher (`context-mri watch`) & SSE directory delta helper (v4.0).

Tails an active Codex CLI / Claude Code / OpenAI JSONL file via lightweight `(mtime_ns, size)` polling
and surfaces live health score, token burn velocity, KV cache hit rate, dangling call alerts, and
actionable prune-vs-hold guidance without any invasive MITM SSL proxy.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import BaseModel
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from .analyzer import analyze_trace
from .discover import discover_local_sessions
from .redactor import redact_report, redact_text, safe_display_source
from .surgeon import ALL_SURGERY_ACTIONS, apply_surgery

_IS_JUNCTION = getattr(os.path, "isjunction", lambda _p: False)


def _resolve_within_root(candidate: Union[str, Path], root_real: Path) -> Optional[Path]:
    """Return `realpath(candidate)` iff it stays strictly inside `root_real`, else `None`."""
    try:
        cand_real = Path(os.path.realpath(str(candidate)))
        cand_real.relative_to(root_real)
        return cand_real
    except (OSError, ValueError):
        return None


class WatchSnapshot(BaseModel):
    timestamp_utc: str
    trace_path: str
    session_id: str
    model_name: str
    total_turns: int
    total_blocks: int
    total_tokens: int
    delta_tokens: int = 0
    wasted_tokens: int
    health_score: int
    health_grade: str
    dangling_calls: int
    cache_hit_rate: float
    telemetry_grounded: bool
    cache_verdict: str
    break_even_turns: Optional[int]
    recommended_action: str  # HOLD_CACHE_WARM | CACHE_SAFE_ANCHOR | COMPACT_NOW | REPAIR_DANGLING


def poll_directory_changes(
    roots: Sequence[Union[str, Path]],
    prev_index: Mapping[str, tuple[int, int]],
    *,
    extensions: tuple[str, ...] = (".jsonl", ".json"),
    recursive: bool = True,
    max_files: int = 500,
    redact: bool = False,
) -> tuple[dict[str, tuple[int, int]], list[dict[str, Any]]]:
    """Compute a lightweight `(mtime_ns, size)` index and structured created/modified/deleted delta events."""
    ext_set = {e.lower() for e in extensions}
    current: dict[str, tuple[int, int]] = {}

    def _record_file(fp: Path, *, root_real: Optional[Path] = None) -> None:
        if len(current) >= max_files:
            return
        if ext_set and fp.suffix.lower() not in ext_set:
            return
        fp_str = str(fp)
        if root_real is not None:
            if os.path.islink(fp_str) or _IS_JUNCTION(fp_str):
                return
            if _resolve_within_root(fp_str, root_real) is None:
                return
        try:
            st = fp.stat()
        except OSError:
            return
        if not os.path.isfile(fp):
            return
        current[fp_str] = (st.st_mtime_ns, st.st_size)

    for raw_root in roots:
        if len(current) >= max_files:
            break
        root = Path(raw_root)
        if not root.exists():
            continue
        if root.is_file():
            _record_file(root)
            continue
        if not root.is_dir():
            continue
        try:
            root_real = Path(os.path.realpath(str(root)))
        except OSError:
            continue
        if not root_real.is_dir():
            continue
        if recursive:
            visited_dirs: set[str] = {os.path.normcase(str(root_real))}
            for dirpath, dirnames, filenames in os.walk(str(root), followlinks=False, onerror=lambda _e: None):
                safe_dirs: list[str] = []
                for dname in dirnames:
                    full = os.path.join(dirpath, dname)
                    if os.path.islink(full) or _IS_JUNCTION(full):
                        continue
                    sub_real = _resolve_within_root(full, root_real)
                    if sub_real is None:
                        continue
                    norm_sub = os.path.normcase(str(sub_real))
                    if norm_sub in visited_dirs:
                        continue
                    visited_dirs.add(norm_sub)
                    safe_dirs.append(dname)
                dirnames[:] = safe_dirs

                for fname in filenames:
                    if len(current) >= max_files:
                        break
                    _record_file(Path(dirpath) / fname, root_real=root_real)
                if len(current) >= max_files:
                    break
        else:
            try:
                with os.scandir(root) as it:
                    for entry in it:
                        if len(current) >= max_files:
                            break
                        if entry.is_symlink() or _IS_JUNCTION(entry.path):
                            continue
                        if entry.is_file(follow_symlinks=False):
                            _record_file(Path(entry.path), root_real=root_real)
            except OSError:
                continue

    events: list[dict[str, Any]] = []
    for path_str in sorted(current):
        mtime_ns, size = current[path_str]
        disp_path = safe_display_source(path_str) if redact else path_str
        disp_name = redact_text(Path(path_str).name)[0] if redact else Path(path_str).name
        prev = prev_index.get(path_str)
        if prev is None:
            events.append(
                {
                    "event": "created",
                    "path": disp_path,
                    "name": disp_name,
                    "mtime_ns": mtime_ns,
                    "size": size,
                }
            )
        elif prev != (mtime_ns, size):
            events.append(
                {
                    "event": "modified",
                    "path": disp_path,
                    "name": disp_name,
                    "mtime_ns": mtime_ns,
                    "size": size,
                    "prev_size": prev[1],
                    "delta_bytes": size - prev[1],
                }
            )

    for path_str in sorted(prev_index):
        if path_str not in current:
            disp_path = safe_display_source(path_str) if redact else path_str
            disp_name = redact_text(Path(path_str).name)[0] if redact else Path(path_str).name
            events.append(
                {
                    "event": "deleted",
                    "path": disp_path,
                    "name": disp_name,
                }
            )

    return current, events


def evaluate_watch_snapshot(
    trace_path: Path,
    *,
    prev_tokens: Optional[int] = None,
    model_override: Optional[str] = None,
    redact: bool = False,
) -> WatchSnapshot:
    """Compute one live diagnostic & KV-cache actionability snapshot for an active trace file."""
    rep = analyze_trace(trace_path, model_override=model_override)
    if redact:
        rep, _ = redact_report(rep)
    surg = apply_surgery(rep, list(ALL_SURGERY_ACTIONS), cache_mode="standard")
    ce = surg.cache_economics

    if rep.dangling_tool_call_ids:
        action = "REPAIR_DANGLING"
    elif rep.utilization_pct >= 70.0 or (
        rep.health_score < 65 and ce is not None and ce.verdict in {"NET_WIN_FAST", "AMORTIZES_IN_HORIZON"}
    ):
        action = "COMPACT_NOW"
    elif rep.health_score < 75 and ce is not None and ce.verdict == "CACHE_TRAP":
        action = "CACHE_SAFE_ANCHOR"
    else:
        action = "HOLD_CACHE_WARM"

    delta = (rep.total_tokens - prev_tokens) if prev_tokens is not None else 0
    display_trace_path = safe_display_source(str(trace_path)) if redact else str(trace_path)
    display_session_id = redact_text(rep.session_id)[0] if redact else rep.session_id

    return WatchSnapshot(
        timestamp_utc=datetime.now(tz=timezone.utc).strftime("%H:%M:%S UTC"),
        trace_path=display_trace_path,
        session_id=display_session_id,
        model_name=rep.model_name,
        total_turns=rep.total_turns,
        total_blocks=rep.total_blocks,
        total_tokens=rep.total_tokens,
        delta_tokens=delta,
        wasted_tokens=rep.wasted_tokens,
        health_score=rep.health_score,
        health_grade=rep.health_grade,
        dangling_calls=len(rep.dangling_tool_call_ids),
        cache_hit_rate=rep.cache_hit_rate_effective,
        telemetry_grounded=rep.telemetry.has_ground_truth,
        cache_verdict=ce.verdict if ce else "NO_OP",
        break_even_turns=ce.break_even_turns if ce else None,
        recommended_action=action,
    )


def resolve_latest_local_trace() -> Optional[Path]:
    """Locate the most recently modified local Codex CLI or Claude Code trace."""
    found = discover_local_sessions(limit=1, sort_by="recent", min_size_kb=0.1)
    return Path(found[0].path) if found else None


def render_watch_panel(snap: WatchSnapshot) -> Panel:
    action_style = {
        "HOLD_CACHE_WARM": "bold green",
        "CACHE_SAFE_ANCHOR": "bold cyan",
        "COMPACT_NOW": "bold yellow",
        "REPAIR_DANGLING": "bold red",
    }.get(snap.recommended_action, "bold white")

    tbl = Table(show_header=False, box=None, expand=True)
    tbl.add_column("K", style="dim", width=24)
    tbl.add_column("V")
    tbl.add_row("Session / Model", f"[bold]{snap.session_id}[/bold]  ({snap.model_name})")
    delta_str = f"  ([yellow]{snap.delta_tokens:+,} tok[/yellow])" if snap.delta_tokens else ""
    tbl.add_row("Tokens / Waste", f"[bold]{snap.total_tokens:,}[/bold] tok{delta_str}   |   Waste: [red]{snap.wasted_tokens:,}[/red] tok")
    tbl.add_row("Turns / Blocks / Health", f"{snap.total_turns} turns / {snap.total_blocks} blocks   |   Health: [bold]{snap.health_score}/100 ({snap.health_grade})[/bold]")
    be = f"{snap.break_even_turns}t" if snap.break_even_turns is not None else "N/A"
    hit_src = "telemetry" if snap.telemetry_grounded else "assumed"
    tbl.add_row("KV Cache Status", f"{snap.cache_hit_rate * 100:.1f}% hit ({hit_src})   |   Verdict: [bold]{snap.cache_verdict}[/bold] (break-even {be})")
    tbl.add_row("Dangling Tool Calls", f"[bold red]{snap.dangling_calls}[/bold red]" if snap.dangling_calls else "[green]0[/green]")
    tbl.add_row("Live Recommendation", f"[{action_style}]{snap.recommended_action}[/{action_style}]")
    return Panel(tbl, title=f"ContextMRI Live Watch | {snap.timestamp_utc}", border_style="cyan")


def run_watch_loop(
    trace_path: Optional[Path] = None,
    *,
    latest: bool = False,
    interval: float = 2.0,
    once: bool = False,
    json_stream: bool = False,
    model_override: Optional[str] = None,
    redact: bool = False,
    console: Optional[Console] = None,
) -> Optional[WatchSnapshot]:
    """Watch an active trace file live (or emit a single snapshot when `once=True`)."""
    con = console or Console()
    target = trace_path if trace_path is not None else (resolve_latest_local_trace() if latest else None)
    if target is None or not target.is_file():
        raise FileNotFoundError("No trace file provided or discovered locally. Pass TRACE_PATH or --latest.")

    if once:
        snap = evaluate_watch_snapshot(target, model_override=model_override, redact=redact)
        if json_stream:
            print(json.dumps(snap.model_dump(mode="json"), ensure_ascii=False))
        else:
            con.print(render_watch_panel(snap))
        return snap

    prev_sig: Optional[tuple[Path, int, int]] = None
    prev_tokens: Optional[int] = None
    last_snap: Optional[WatchSnapshot] = None

    try:
        if json_stream:
            while True:
                if latest:
                    newest = resolve_latest_local_trace()
                    if newest is not None:
                        target = newest
                st = target.stat()
                sig = (target, st.st_mtime_ns, st.st_size)
                if sig != prev_sig:
                    snap = evaluate_watch_snapshot(
                        target,
                        prev_tokens=prev_tokens,
                        model_override=model_override,
                        redact=redact,
                    )
                    prev_tokens = snap.total_tokens
                    prev_sig = sig
                    last_snap = snap
                    print(json.dumps(snap.model_dump(mode="json"), ensure_ascii=False), flush=True)
                time.sleep(max(0.3, interval))
        else:
            initial = evaluate_watch_snapshot(target, model_override=model_override, redact=redact)
            st0 = target.stat()
            prev_sig = (target, st0.st_mtime_ns, st0.st_size)
            prev_tokens = initial.total_tokens
            last_snap = initial
            with Live(render_watch_panel(initial), console=con, refresh_per_second=2) as live:
                while True:
                    time.sleep(max(0.3, interval))
                    if latest:
                        newest = resolve_latest_local_trace()
                        if newest is not None:
                            target = newest
                    st = target.stat()
                    sig = (target, st.st_mtime_ns, st.st_size)
                    if sig != prev_sig:
                        snap = evaluate_watch_snapshot(
                            target,
                            prev_tokens=prev_tokens,
                            model_override=model_override,
                            redact=redact,
                        )
                        prev_tokens = snap.total_tokens
                        prev_sig = sig
                        last_snap = snap
                        live.update(render_watch_panel(snap))
    except KeyboardInterrupt:
        return last_snap
