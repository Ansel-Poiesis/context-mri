"""Local agent trace auto-discovery across Codex CLI, Claude Code, and custom trace folders."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, Sequence

from pydantic import BaseModel

SourceKind = Literal["codex", "claude_code", "custom"]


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
    ]
    return [(kind, p) for kind, p in roots if p.is_dir()]


def discover_local_sessions(
    *,
    extra_dirs: Optional[Sequence[Path]] = None,
    include_defaults: bool = True,
    min_size_kb: float = 20.0,
    limit: int = 20,
    sort_by: Literal["recent", "size"] = "size",
    deep_scan_top: int = 0,
) -> list[DiscoveredSession]:
    """Scan local Codex / Claude Code / custom trace roots and return ranked candidates.

    When `deep_scan_top > 0`, runs ContextMRI's full scanner on the top N candidates to
    attach exact health scores, token counts, and wasted token rankings.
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
        patterns = ("*.jsonl", "*.json") if kind == "custom" else ("*.jsonl",)
        for pat in patterns:
            for fp in root.rglob(pat):
                if not fp.is_file():
                    continue
                resolved = str(fp.resolve())
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size < min_bytes:
                    continue
                mtime = st.st_mtime
                mod_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                # Rough JSONL byte-to-context-token heuristic (~18 bytes/effective token for verbose JSONL)
                rough_tok = max(1, int(st.st_size / 22))
                entries.append(
                    (
                        mtime,
                        st.st_size,
                        DiscoveredSession(
                            source=kind,
                            path=resolved,
                            filename=fp.name,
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
