"""Unit tests for the zero-dependency hybrid tokenizer & model pricing engine."""

from __future__ import annotations

import unittest

from context_mri.tokenizer import (
    IMAGE_TOKEN_ESTIMATE,
    estimate_cost_usd,
    estimate_tokens,
    get_model_spec,
)


class TestTokenizer(unittest.TestCase):
    def test_empty_and_whitespace(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("   \n\t  "), 0)
        self.assertEqual(estimate_tokens(None), 0)

    def test_cjk_is_not_undercounted(self) -> None:
        zh = "严禁直接对生产库核心账本表执行删除或覆写操作，必须先通过只读查询校验并生成补偿脚本。"
        # Naive chars//4 would yield ~10 tokens; real BPE yields ~24-35 tokens
        toks = estimate_tokens(zh, prefer_tiktoken=False)
        self.assertGreaterEqual(toks, 22)
        self.assertLessEqual(toks, 45)

    def test_english_and_code_hybrid(self) -> None:
        en = "The quick brown fox jumps over the lazy dog in a long agent context window."
        toks_en = estimate_tokens(en, prefer_tiktoken=False)
        self.assertGreaterEqual(toks_en, 12)
        self.assertLessEqual(toks_en, 24)

        code = 'def calculate_net_cents(rows: list[LedgerRow]) -> tuple[int, int]:\n    return sum(r.gross_cents for r in rows), 0'
        toks_code = estimate_tokens(code, prefer_tiktoken=False)
        self.assertGreaterEqual(toks_code, 22)

    def test_image_and_opaque_metadata_sanitization(self) -> None:
        fake_b64 = "A" * 50_000
        img_block = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": fake_b64}}
        toks = estimate_tokens([img_block], prefer_tiktoken=False)
        # Must use flat image estimate rather than stringifying 50k base64 chars
        self.assertGreaterEqual(toks, IMAGE_TOKEN_ESTIMATE)
        self.assertLess(toks, IMAGE_TOKEN_ESTIMATE + 120)

        thinking_with_sig = {
            "type": "thinking",
            "thinking": "Check schema first.",
            "signature": "X" * 10_000,
        }
        toks_think = estimate_tokens(thinking_with_sig, prefer_tiktoken=False)
        self.assertLess(toks_think, 80)

    def test_model_pricing_exact_and_fallback(self) -> None:
        exact = get_model_spec("gpt-5")
        self.assertEqual(exact.name, "gpt-5")
        fallback = get_model_spec("claude-opus-4-5-20260801")
        self.assertEqual(fallback.name, "claude-opus-4-5")
        cost = estimate_cost_usd(1_000_000, "claude-sonnet-4-5")
        self.assertAlmostEqual(cost, 3.0, places=4)


if __name__ == "__main__":
    unittest.main()
