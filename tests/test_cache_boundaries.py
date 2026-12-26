"""Synthetic, fixed-token prompts for checking the offline cache model."""

import unittest

from context_mri.analyzer import analyze_blocks
from context_mri.cache_economics import compute_cache_economics
from context_mri.models import ContextBlock
from context_mri.surgeon import apply_surgery


def block(index, tokens, content=None):
    text = content or f"segment {index}"
    return ContextBlock(
        index=index, block_id=f"blk_{index:03d}", role="user", block_type="user",
        content=text, char_count=len(text), tokens=tokens,
    )


def estimate(before, after, *, model="gpt-4.1", turns=10, hit=None, observed=None, dispositions=None):
    telemetry = None if observed is None else {
        "has_ground_truth": True, "input_tokens": 10_000, "cached_input_tokens": observed,
    }
    report = analyze_blocks(before, model_name=model, raw_telemetry=telemetry)
    return compute_cache_economics(
        report, cleaned_blocks=after, projected_turns=turns, assumed_cache_hit_rate=hit,
        applied_actions=["prune_stale_tools"], block_dispositions=dispositions or {},
        primacy_mutated=False,
    )


class CacheBoundaryTests(unittest.TestCase):
    def test_selected_actions_without_effect_are_no_op(self):
        report = analyze_blocks([block(0, 100)])
        for actions in (None, []):
            ce = apply_surgery(report, actions).cache_economics
            self.assertEqual(ce.verdict, "NO_OP")
            self.assertIsNone(ce.first_mutated_block_index)
            self.assertEqual(ce.prefix_preserved_pct, 100)
            self.assertEqual(ce.projected_net_cached_savings_usd, 0)

    def test_tail_deletion_preserves_only_the_surviving_prefix(self):
        before = [block(0, 300), block(1, 100)]
        ce = estimate(before, before[:1], hit=0.8, dispositions={1: "excised"})
        self.assertEqual(ce.first_mutated_block_index, 1)
        self.assertEqual(ce.prefix_preserved_pct, 75)
        self.assertEqual(ce.busted_prefix_tokens, 0)
        self.assertEqual(ce.verdict, "CACHE_SAFE_IMMEDIATE")
        self.assertAlmostEqual(ce.projected_net_cached_savings_usd, 0.0008)
        self.assertNotIn("100%", ce.explanation)
        self.assertNotIn("追加", ce.explanation)

    def test_appended_tokens_cost_money_without_busting_prefix(self):
        before = [block(0, 300)]
        ce = estimate(before, before + [block(1, 100)], hit=0.8)
        self.assertEqual(ce.verdict, "CACHE_SAFE_IMMEDIATE")
        self.assertEqual(ce.break_even_turns, 0)
        self.assertAlmostEqual(ce.projected_net_cached_savings_usd, -0.0008)

    def test_equal_length_rewrite_without_disposition_is_not_free(self):
        before = [block(0, 100), block(1, 500), block(2, 200)]
        after = [before[0], block(1, 500, "changed"), before[2]]
        ce = estimate(before, after, hit=0.8)
        self.assertEqual(ce.first_mutated_block_index, 1)
        self.assertEqual(ce.preserved_prefix_tokens, 100)
        self.assertEqual(ce.busted_prefix_tokens, 700)
        self.assertAlmostEqual(ce.cache_rebuild_penalty_usd, 0.00084)
        self.assertIsNone(ce.break_even_turns)
        self.assertEqual(ce.verdict, "CACHE_TRAP")

    def test_cold_cache_and_explicit_override(self):
        before = [block(0, 300), block(1, 400)]
        for observed, hit in ((0, None), (9950, 0)):
            ce = estimate(before, before[1:], observed=observed, hit=hit, dispositions={0: "excised"})
            self.assertEqual(ce.telemetry_grounded, hit is None)
            self.assertEqual(ce.assumed_cache_hit_rate, 0)
            self.assertEqual(ce.cache_rebuild_penalty_usd, 0)
            self.assertEqual(ce.break_even_turns, 0)
            self.assertEqual(ce.verdict, "CACHE_SAFE_IMMEDIATE")
            self.assertAlmostEqual(ce.projected_net_cached_savings_usd, 0.006)

    def test_horizon_takes_precedence_over_fast_payback(self):
        # $1.20/M rebuild on 400 tokens, $0.80/M saved on 300. Exactly two turns.
        before = [block(0, 300), block(1, 400)]
        for turns, verdict, net in ((0, "CACHE_TRAP", 0), (1, "CACHE_TRAP", -0.00024),
                                    (2, "NET_WIN_FAST", 0), (3, "NET_WIN_FAST", 0.00024)):
            ce = estimate(before, before[1:], turns=turns, hit=0.8, dispositions={0: "excised"})
            self.assertEqual(ce.break_even_turns, 2)
            self.assertEqual(ce.verdict, verdict)
            self.assertAlmostEqual(ce.projected_net_cached_savings_usd, net)

    def test_sub_microdollar_savings_are_not_rounded_before_payback(self):
        # $0.675 micro rebuild / $0.0825 micro saved each turn.
        before = [block(0, 1), block(1, 10)]
        ce = estimate(before, before[1:], hit=0.9, model="gpt-4o-mini", dispositions={0: "excised"})
        self.assertEqual(ce.break_even_turns, 9)
        self.assertEqual(ce.verdict, "AMORTIZES_IN_HORIZON")
        self.assertAlmostEqual(ce.per_turn_cached_savings_usd, 0.0825e-6, places=14)
        self.assertAlmostEqual(ce.projected_net_cached_savings_usd, 0.15e-6, places=14)

    def test_fully_cached_input_and_surcharged_write(self):
        # Sonnet $3.75/M write vs $0.30/M read. At 100% hit, 1,000 * 3.45 / (500 * .30) = 23.
        before = [block(0, 500), block(1, 1000)]
        ce = estimate(before, before[1:], model="claude-sonnet-4-5", observed=10000,
                      turns=23, dispositions={0: "excised"})
        self.assertEqual(ce.assumed_cache_hit_rate, 1)
        self.assertAlmostEqual(ce.cache_rebuild_penalty_usd, 0.00345)
        self.assertEqual(ce.break_even_turns, 23)
        self.assertEqual(ce.projected_net_cached_savings_usd, 0)

    def test_dangling_repair_reports_true_prefix_and_token_cost(self):
        tail_dangling = [
            block(0, 100),
            ContextBlock(
                index=1, block_id="blk_001", turn_index=1, role="assistant", block_type="tool_call",
                content='lookup({"id": 1})', char_count=len('lookup({"id": 1})'), tokens=12,
                tool_name="lookup", tool_call_id="lost_tail", metadata={"tool_input": {"id": 1}},
            ),
        ]
        tail_res = apply_surgery(analyze_blocks(tail_dangling, model_name="claude-sonnet-4-5"), [], projected_turns=5)
        self.assertEqual(tail_res.dangling_calls_repaired, 1)
        self.assertGreater(tail_res.cleaned_tokens, tail_res.original_tokens)
        self.assertEqual(tail_res.cache_economics.verdict, "CACHE_SAFE_IMMEDIATE")
        self.assertEqual(tail_res.cache_economics.prefix_preserved_pct, 100.0)
        self.assertEqual(tail_res.cache_economics.busted_prefix_tokens, 0)

        mid_dangling = [*tail_dangling, block(2, 400, "follow up " * 80)]
        mid_res = apply_surgery(analyze_blocks(mid_dangling, model_name="claude-sonnet-4-5"), [], projected_turns=5)
        self.assertEqual(mid_res.dangling_calls_repaired, 1)
        self.assertEqual(mid_res.cache_economics.first_mutated_block_index, 2)
        self.assertLess(mid_res.cache_economics.prefix_preserved_pct, 100.0)
        self.assertGreater(mid_res.cache_economics.busted_prefix_tokens, 0)
        self.assertEqual(mid_res.cache_economics.verdict, "CACHE_TRAP")
