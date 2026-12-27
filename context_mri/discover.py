"""Local agent trace auto-discovery across Codex CLI, Claude Code, Gemini CLI, and custom trace folders.

Hardened against symlink and Windows NTFS Junction (`mklink /J`) root escapes via strict
`os.walk(..., followlinks=False)` + `os.path.realpath` containment verification.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Sequence

from pydantic import BaseModel

SourceKind = Literal["codex", "claude_code", "gemini_cli", "custom"]

_IS_JUNCTION = getattr(os.path, "isjunction", lambda _p: False)


class DiscoveredSession(BaseModel):
    """Lightweight metadata entry for a locally discovered agent session trace."""

    source: SourceKind
    path: str
    filename: str
    size_bytes: int
    size_kb: float
    modified_iso: str
    estimated_rough_tokens: int
    health_score: Optional[int] = None
    wasted_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    model_name: Optional[str] = None
    findings_count: Optional[int] = None


def default_trace_roots() -> list[tuple[SourceKind, Path]]:
    """Return canonical local Coding Agent session directories on Windows/macOS/Linux."""
    home = Path.home()
    roots: list[tuple[SourceKind, Path]] = [
        ("codex", home / ".codex" / "sessions"),
        ("claude_code", home / ".claude" / "projects"),
        ("gemini_cli", home / ".gemini" / "tmp"),
        ("gemini_cli", home / ".gemini" / "sessions"),
    ]
    return [(kind, p) for kind, p in roots if p.is_dir()]


def _resolve_within_root(candidate: str | Path, root_real: Path) -> Optional[Path]:
    """Return `realpath(candidate)` iff it stays strictly inside `root_real`, else `None`."""
    try:
        cand_real = Path(os.path.realpath(str(candidate)))
        cand_real.relative_to(root_real)
        return cand_real
    except (OSError, ValueError):
        return None


def _matches_source_filter(kind: SourceKind, root_name: str, rel_path: Path, filename: str) -> bool:
    low = filename.lower()
    if kind == "custom":
        return low.endswith(".jsonl") or low.endswith(".json")
    if kind == "gemini_cli":
        if root_name.lower() == "tmp":
            # Matches ~/.gemini/tmp/<project>/chats/*.json
            parts = rel_path.parts
            return low.endswith(".json") and len(parts) >= 3 and parts[-2].lower() == "chats"
        # Matches ~/.gemini/sessions/*.jsonl
        return low.endswith(".jsonl")
    return low.endswith(".jsonl")


def discover_local_sessions(
    *,
    extra_dirs: Optional[Sequence[Path]] = None,
    include_defaults: bool = True,
    min_size_kb: float = 20.0,
    limit: int = 20,
    sort_by: Literal["recent", "size"] = "size",
    deep_scan_top: int = 0,
) -> list[DiscoveredSession]:
    """Scan local Codex / Claude Code / Gemini CLI / custom trace roots and return ranked candidates.

    Strictly enforces `os.path.realpath` containment per root so symlinks and Windows NTFS Junctions
    (`mklink /J`) pointing outside a scanned root are never traversed or exposed.
    """
    roots: list[tuple[SourceKind, Path]] = default_trace_roots() if include_defaults else []
    if extra_dirs:
        for d in extra_dirs:
            p = Path(d)
            if p.is_dir():
                roots.append(("custom", p))

    min_bytes = int(max(0.0, min_size_kb) * 1024)
    seen_paths: set[str] = set()
    entries: list[tuple[float, int, DiscoveredSession]] = []

    for kind, root in roots:
        try:
            root_real = Path(os.path.realpath(str(root)))
        except OSError:
            continue
        if not root_real.is_dir():
            continue

        root_name = root.name
        visited_dirs: set[str] = {os.path.normcase(str(root_real))}

        for dirpath, dirnames, filenames in os.walk(str(root_real), followlinks=False):
            # Prune symlinks, Windows NTFS junctions, outside-root escapes, and duplicate dirs in-place
            safe_dirs: list[str] = []
            for dname in dirnames:
                sub_str = os.path.join(dirpath, dname)
                if os.path.islink(sub_str) or _IS_JUNCTION(sub_str):
                    continue
                sub_real = _resolve_within_root(sub_str, root_real)
                if sub_real is None:
                    continue
                norm_sub = os.path.normcase(str(sub_real))
                if norm_sub in visited_dirs:
                    continue
                visited_dirs.add(norm_sub)
                safe_dirs.append(dname)
            dirnames[:] = safe_dirs

            for fname in filenames:
                fp_str = os.path.join(dirpath, fname)
                if os.path.islink(fp_str) or _IS_JUNCTION(fp_str):
                    continue
                cand_real = _resolve_within_root(fp_str, root_real)
                if cand_real is None:
                    continue
                try:
                    rel_path = cand_real.relative_to(root_real)
                except ValueError:
                    continue
                if not _matches_source_filter(kind, root_name, rel_path, fname):
                    continue
                if not cand_real.is_file():
                    continue
                norm_key = os.path.normcase(str(cand_real))
                if norm_key in seen_paths:
                    continue
                seen_paths.add(norm_key)
                try:
                    st = cand_real.stat()
                except OSError:
                    continue
                if st.st_size < min_bytes:
                    continue
                mtime = st.st_mtime
                mod_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                # Rough JSONL byte-to-context-token heuristic (~22 bytes/effective token for verbose JSONL)
                rough_tok = max(1, int(st.st_size / 22))
                entries.append(
                    (
                        mtime,
                        st.st_size,
                        DiscoveredSession(
                            source=kind,
                            path=str(cand_real),
                            filename=cand_real.name,
                            size_bytes=st.st_size,
                            size_kb=round(st.st_size / 1024.0, 1),
                            modified_iso=mod_iso,
                            estimated_rough_tokens=rough_tok,
                        ),
                    )
                )

    if sort_by == "recent":
        entries.sort(key=lambda row: row[0], reverse=True)
    else:
        entries.sort(key=lambda row: row[1], reverse=True)

    sessions = [row[2] for row in entries[: max(1, limit)]]

    if deep_scan_top > 0 and sessions:
        from .analyzer import analyze_trace

        for idx in range(min(deep_scan_top, len(sessions))):
            s = sessions[idx]
            try:
                rep = analyze_trace(Path(s.path))
                sessions[idx] = s.model_copy(
                    update={
                        "health_score": rep.health_score,
                        "wasted_tokens": rep.wasted_tokens,
                        "total_tokens": rep.total_tokens,
                        "model_name": rep.model_name,
                        "findings_count": len(rep.findings),
                    }
                )
            except Exception:
                continue

    return sessions
