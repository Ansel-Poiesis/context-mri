"""Runtime decisions must agree with replay validation on the original request."""

import unittest

from context_mri import ContextGuard
from context_mri.replay import verify_anthropic_protocol, verify_tool_pairing


REQUEST = {"role": "user", "content": "Compare the documents."}
FOLLOW_UP = {"role": "user", "content": "Keep both originals."}


def calls(*ids):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read", "arguments": "{}"}}
            for cid in ids
        ],
    }


def result(cid, text):
    return {"role": "tool", "tool_call_id": cid, "content": text}


class TestGuardPairing(unittest.TestCase):
    def test_chat_duplicate_does_not_pass_despite_complete_pair(self):
        messages = [REQUEST, calls("A"), result("A", "original"), result("A", "extra"), FOLLOW_UP]
        self.assertFalse(verify_tool_pairing(messages))
        for policy in ("repair_only", "auto"):
            with self.subTest(policy=policy):
                guard = ContextGuard(policy=policy)
                out, decision = guard.optimize_openai(messages)
                self.assertEqual(decision.decision, "DANGLING_REPAIR_ONLY")
                self.assertEqual(decision.dangling_calls_repaired, 0)
                self.assertTrue(verify_tool_pairing(out))
                self.assertEqual([m["content"] for m in out if m["role"] == "tool"], ["original"])
                self.assertEqual([m for m in out if m["role"] == "user"], [REQUEST, FOLLOW_UP])
                self.assertTrue(any("extra" in (m.get("content") or "") for m in out))
                again, second = guard.optimize_openai(out)
                self.assertEqual(second.decision, "PASS_THROUGH")
                self.assertEqual(again, out)

    def test_chat_orphan_duplicate_ids_and_late_replies(self):
        reply = result("A", "first")
        for bad in ([reply], [calls("A", "A"), reply, result("A", "second")], [calls("A"), FOLLOW_UP, reply]):
            with self.subTest(batch=bad):
                out, decision = ContextGuard(policy="repair_only").optimize_openai([REQUEST, *bad])
                self.assertEqual(decision.decision, "DANGLING_REPAIR_ONLY")
                self.assertTrue(verify_tool_pairing(out))

    def test_valid_parallel_and_reused_ids_pass_unchanged(self):
        messages = [
            REQUEST, calls("A", "B"), result("B", "b"), result("A", "a"),
            FOLLOW_UP, calls("A"), result("A", "updated"),
        ]
        out, decision = ContextGuard(policy="repair_only").optimize_openai(messages)
        self.assertEqual(decision.decision, "PASS_THROUGH")
        self.assertEqual(out, messages)

    def test_anthropic_takes_results_only_at_start_of_next_user_turn(self):
        use = {"role": "assistant", "content": [{"type": "tool_use", "id": "A", "name": "read", "input": {}}]}
        reply = {"type": "tool_result", "tool_use_id": "A", "content": "original"}
        text = {"type": "text", "text": FOLLOW_UP["content"]}
        for blocks, valid in [([reply, text], True), ([reply, reply, text], False), ([text, reply], False)]:
            with self.subTest(blocks=blocks):
                messages = [REQUEST, use, {"role": "user", "content": blocks}]
                guard = ContextGuard(policy="repair_only")
                out, decision = guard.optimize_anthropic(messages=messages, system="Use local files.")
                self.assertEqual(decision.decision, "PASS_THROUGH" if valid else "DANGLING_REPAIR_ONLY")
                self.assertTrue(verify_anthropic_protocol(out))
                if valid:
                    self.assertEqual(out, {"messages": messages, "system": "Use local files."})
                else:
                    self.assertTrue(any(text in m["content"] for m in out["messages"] if m["role"] == "user"))

    def test_repair_only_reports_accurate_prefix_and_token_delta(self):
        big_follow_up = {"role": "user", "content": "Continue analysis. " + ("detail " * 120)}
        messages = [REQUEST, calls("A"), big_follow_up]
        guard = ContextGuard(model="claude-sonnet-4-5", policy="repair_only", projected_turns=5)
        out, decision = guard.optimize_openai(messages)
        self.assertEqual(decision.decision, "DANGLING_REPAIR_ONLY")
        self.assertEqual(decision.dangling_calls_repaired, 1)
        self.assertTrue(verify_tool_pairing(out))
        self.assertGreater(decision.tokens_after, decision.tokens_before)
        self.assertLess(decision.prefix_preserved_pct, 100.0)
        self.assertEqual(decision.cache_verdict, "CACHE_TRAP")

    def test_anthropic_redact_pii_scrubs_messages_and_system(self):
        guard = ContextGuard(policy="repair_only", redact_pii=True)
        out, decision = guard.optimize_anthropic(
            system="Owner: ops@example.com key=sk-1234567890abcdefghijklmnop",
            messages=[{"role": "user", "content": "Contact alice@example.com with sk-1234567890abcdefghijklmnop"}],
        )
        self.assertEqual(decision.decision, "PASS_THROUGH")
        self.assertNotIn("sk-1234567890abcdefghijklmnop", str(out))
        self.assertNotIn("ops@example.com", str(out["system"]))
        self.assertNotIn("alice@example.com", str(out["messages"]))
