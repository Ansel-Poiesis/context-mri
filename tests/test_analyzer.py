"""Unit tests for ContextMRI pathology detection engine."""

from __future__ import annotations

from pathlib import Path
import unittest

from context_mri.analyzer import analyze_trace, attention_u_curve

DEMO_TRACE = Path(__file__).resolve().parent.parent / "examples" / "bloated_agent_session.jsonl"


class TestAnalyzer(unittest.TestCase):
    def test_attention_u_curve_shape(self) -> None:
        primacy = attention_u_curve(0.02)
        middle = attention_u_curve(0.50)
        recency = attention_u_curve(0.98)
        self.assertGreater(primacy, 0.80)
        self.assertGreater(recency, 0.80)
        self.assertLess(middle, 0.30)
        self.assertLess(middle, primacy)
        self.assertLess(middle, recency)

    def test_demo_trace_detects_all_core_pathologies(self) -> None:
        report = analyze_trace(DEMO_TRACE)
        self.assertEqual(report.source_format, "anthropic_jsonl")
        self.assertGreaterEqual(report.total_turns, 18)
        self.assertGreater(report.total_tokens, 3000)

        found_types = {f.pathology_type for f in report.findings}
        self.assertIn("stale_tool_bloat", found_types)
        self.assertIn("retry_spiral", found_types)
        self.assertIn("buried_constraint", found_types)
        self.assertIn("verbose_tool_output", found_types)

        # Bloated session should show degraded/critical health & substantial waste
        self.assertLess(report.health_score, 72)
        self.assertGreater(report.wasted_tokens, 1500)
        self.assertGreater(report.compounded_session_tokens, report.total_tokens)
        self.assertLess(report.constraint_attention_avg, 0.55)

        # Verify streaming duplicate snapshot was evicted
        self.assertFalse(any(b.content == "我先读取核心结算逻辑 src/billing/settlement.py。" for b in report.blocks))


if __name__ == "__main__":
    unittest.main()
