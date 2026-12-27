"""Regression & performance guard for giant inline base64 data URI stripping."""

from __future__ import annotations

import json
import re
import tempfile
import time
import unittest
from pathlib import Path

from context_mri.adapters import (
    _decode_json_bytes_line,
    _sanitize_jsonl_line,
    _strip_b64_data_uris_bytes,
    _strip_b64_data_uris_str,
    load_trace,
)

_REF_INLINE_IMAGE_RE = re.compile(rb"(data:image/[a-zA-Z0-9.+-]+;base64,)[A-Za-z0-9+/=]{64,}")
_RULE = "禁止将核对结果发送到外部，只返回差异清单。"


class TestAdapterInlineImagePerf(unittest.TestCase):
    def test_boundary_parity_with_reference_regex(self) -> None:
        p63 = "A" * 63
        p64 = "A" * 64
        p9k = "A+" * 4500
        p70k = "AB/+" * 17500
        samples = [
            # Exact 63 vs 64 base64 boundary
            json.dumps({"role": "user", "content": f"short data:image/png;base64,{p63} tail"}, ensure_ascii=False),
            json.dumps({"role": "user", "content": f"exact data:image/png;base64,{p64} tail"}, ensure_ascii=False),
            # Trailing newline + CJK instruction
            json.dumps({"role": "user", "content": f"附件 data:image/png;base64,{p70k}\n{_RULE}"}, ensure_ascii=False),
            # Trailing space + escaped quotes
            json.dumps(
                {"role": "user", "content": f'附件 data:image/png;base64,{p70k} keep the "original".'},
                ensure_ascii=False,
            ),
            # Immediate CJK and Markdown closing paren without spaces or escapes
            json.dumps({"role": "user", "content": f"附件 data:image/png;base64,{p70k}{_RULE}"}, ensure_ascii=False),
            json.dumps({"role": "user", "content": f"![img](data:image/png;base64,{p70k}){_RULE}"}, ensure_ascii=False),
            # Two images separated only by a comma (no space, no escape)
            json.dumps(
                {
                    "role": "user",
                    "content": f"data:image/png;base64,{p70k},data:image/jpeg;base64,{p70k}\n{_RULE}",
                },
                ensure_ascii=False,
            ),
            # Invalid MIME subtype followed by valid image URI; nested short header
            json.dumps(
                {
                    "role": "user",
                    "content": (
                        f"data:image/bad mime;base64,{p9k} "
                        f"data:image/;base64,{p9k} "
                        f"data:image/png;base64,data:image/svg+xml;base64,{p9k}\n{_RULE}"
                    ),
                },
                ensure_ascii=False,
            ),
            # Oversized (>64 KiB) base64-alphabet tail after intermediate critical text (P0-6 regression)
            json.dumps(
                {
                    "role": "user",
                    "content": f"data:image/png;base64,{'A' * 100} MUST NOT DELETE PRODUCTION DB! {'B' * 70_000}",
                },
                ensure_ascii=False,
            ),
            # Unquoted raw multiline text
            f"prefix data:image/webp;base64,{p70k}\n{_RULE}\n",
        ]

        for idx, text in enumerate(samples):
            raw = text.encode("utf-8")
            expected = _REF_INLINE_IMAGE_RE.sub(rb"\1<omitted>", raw)
            with self.subTest(case=idx):
                self.assertEqual(_strip_b64_data_uris_bytes(raw), expected)
                self.assertEqual(_strip_b64_data_uris_str(text).encode("utf-8"), expected)

    def test_8mib_inline_image_with_trailing_instruction_file_and_memory(self) -> None:
        payload = "A+" * (4 * 1024 * 1024)  # 8 MiB
        record = {"role": "user", "content": f"附件 data:image/png;base64,{payload}\n{_RULE}"}
        line_str = json.dumps(record, ensure_ascii=False) + "\n"
        expected_content = f"附件 data:image/png;base64,<omitted>\n{_RULE}"

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "inline_8mib.jsonl"
            path.write_text(line_str, encoding="utf-8")
            from_file = load_trace(path)
            from_mem = load_trace(line_str, is_raw_text=True)

        self.assertEqual([(b.role, b.content) for b in from_file.blocks], [("user", expected_content)])
        self.assertEqual([(b.role, b.content) for b in from_mem.blocks], [("user", expected_content)])
        self.assertEqual(_sanitize_jsonl_line(line_str), json.dumps({"role": "user", "content": expected_content}, ensure_ascii=False) + "\n")

    def test_8mib_single_line_decode_linear_and_fast(self) -> None:
        payload = "A+" * (4 * 1024 * 1024)  # 8 MiB
        line_bytes = (
            json.dumps(
                {"role": "user", "content": f"附件 data:image/png;base64,{payload}\n{_RULE}"},
                ensure_ascii=False,
            ).encode("utf-8")
            + b"\n"
        )
        expected_content = f"附件 data:image/png;base64,<omitted>\n{_RULE}"

        # Warm up caches before timing
        parsed = _decode_json_bytes_line(line_bytes)
        self.assertEqual(parsed["content"], expected_content)

        fast_times = []
        for _ in range(7):
            t0 = time.perf_counter()
            obj = _decode_json_bytes_line(line_bytes)
            fast_times.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(obj["content"], expected_content)

        regex_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            ref_obj = json.loads(_REF_INLINE_IMAGE_RE.sub(rb"\1<omitted>", line_bytes))
            regex_times.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(ref_obj["content"], expected_content)

        fast_min_ms = min(fast_times)
        regex_min_ms = min(regex_times)

        self.assertLessEqual(
            fast_min_ms,
            25.0,
            f"8 MiB exact single-line decode regressed above 25 ms: {fast_min_ms:.3f} ms (regex={regex_min_ms:.3f} ms)",
        )
        self.assertLessEqual(
            fast_min_ms,
            max(25.0, regex_min_ms * 2.0),
            f"Exact streaming scan slower than 2x regex baseline: {fast_min_ms:.3f} ms vs {regex_min_ms:.3f} ms",
        )

    def test_multi_image_8mib_linear_scaling(self) -> None:
        payload4 = "A+" * (2 * 1024 * 1024)  # 4 MiB x 2 = 8 MiB
        line_bytes = (
            json.dumps(
                {
                    "role": "user",
                    "content": f"data:image/png;base64,{payload4},data:image/jpeg;base64,{payload4}\n{_RULE}",
                },
                ensure_ascii=False,
            ).encode("utf-8")
            + b"\n"
        )
        expected = f"data:image/png;base64,<omitted>,data:image/jpeg;base64,<omitted>\n{_RULE}"

        self.assertEqual(_decode_json_bytes_line(line_bytes)["content"], expected)
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            obj = _decode_json_bytes_line(line_bytes)
            times.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(obj["content"], expected)

        self.assertLessEqual(min(times), 25.0, f"2x4 MiB decode exceeded 25 ms: {min(times):.3f} ms")


if __name__ == "__main__":
    unittest.main()
