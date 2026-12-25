"""Unit tests for the 4 surgical operations, surgery matrix, and replay-valid messages export."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from context_mri.analyzer import analyze_trace
from context_mri.surgeon import (
    ALL_SURGERY_ACTIONS,
    apply_surgery,
    build_surgery_matrix,
    export_messages_json,
)

DEMO_TRACE = Path(__file__).resolve().parent.parent / "examples" / "bloated_agent_session.jsonl"


def _assert_valid_openai_tool_parity(test_case: unittest.TestCase, messages: list[dict]) -> None:
    """Verify every role='tool' message references an already-declared assistant tool_call_id."""
    declared_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        test_case.assertIn(role, {"system", "developer", "user", "assistant", "tool"})
        if role == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                declared_ids.add(tc["id"])
        if role == "tool":
            test_case.assertIn(msg.get("tool_call_id"), declared_ids)


class TestSurgeon(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = analyze_trace(DEMO_TRACE)

    def test_individual_surgeries(self) -> None:
        r_stale = apply_surgery(self.report, ["prune_stale_tools"])
        self.assertGreater(r_stale.tokens_saved, 800)
        self.assertIn("excised", r_stale.block_dispositions.values())
        _assert_valid_openai_tool_parity(self, r_stale.cleaned_messages)

        r_spiral = apply_surgery(self.report, ["collapse_retry_spirals"])
        self.assertGreater(r_spiral.tokens_saved, 150)
        self.assertIn("collapsed", r_spiral.block_dispositions.values())
        _assert_valid_openai_tool_parity(self, r_spiral.cleaned_messages)

        r_pin = apply_surgery(self.report, ["pin_constraints_to_edges"])
        self.assertGreater(r_pin.constraint_attention_after, r_pin.constraint_attention_before + 0.35)
        self.assertGreaterEqual(r_pin.constraint_attention_after, 0.85)
        _assert_valid_openai_tool_parity(self, r_pin.cleaned_messages)

        r_trim = apply_surgery(self.report, ["trim_verbose_tool_outputs"])
        self.assertGreater(r_trim.tokens_saved, 600)
        self.assertIn("trimmed", r_trim.block_dispositions.values())
        _assert_valid_openai_tool_parity(self, r_trim.cleaned_messages)

    def test_full_surgery_gains_and_export(self) -> None:
        full = apply_surgery(self.report, list(ALL_SURGERY_ACTIONS))
        self.assertGreater(full.reduction_pct, 35.0)
        self.assertGreater(full.signal_density_after, full.signal_density_before)
        self.assertGreater(full.constraint_attention_after, 0.85)
        self.assertGreater(full.health_score_after, full.health_score_before + 20)
        self.assertGreater(full.projected_session_savings_usd, 0.0)
        _assert_valid_openai_tool_parity(self, full.cleaned_messages)

        with tempfile.TemporaryDirectory() as td:
            out_path = export_messages_json(full, Path(td) / "cleaned.json")
            self.assertTrue(out_path.is_file())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema"], "context-mri/sanitized-messages/v1")
            self.assertEqual(len(loaded["messages"]), len(full.cleaned_messages))

    def test_16_state_surgery_matrix(self) -> None:
        matrix = build_surgery_matrix(self.report)
        self.assertEqual(len(matrix), 16)
        self.assertEqual(matrix["0000"].tokens_saved, 0)
        self.assertEqual(matrix["1111"].applied_actions, list(ALL_SURGERY_ACTIONS))
        self.assertGreater(matrix["1111"].tokens_saved, matrix["1000"].tokens_saved)
        for bits, res in matrix.items():
            _assert_valid_openai_tool_parity(self, res.cleaned_messages)


if __name__ == "__main__":
    unittest.main()
