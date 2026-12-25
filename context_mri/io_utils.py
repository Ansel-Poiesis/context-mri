"""Crash-safe atomic file writing utilities (`tmp + fsync + os.replace`)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Union


def atomic_write_text(
    output_path: Union[str, Path],
    content: str,
    *,
    encoding: str = "utf-8",
) -> Path:
    """Atomically write UTF-8 text (no BOM) via same-directory temp file + fsync + os.replace.

    Guarantees readers and CI artifacts never observe half-written/corrupted JSON, HTML, or SARIF files
    if a process is interrupted mid-write.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(str(tmp_path), str(out))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out
