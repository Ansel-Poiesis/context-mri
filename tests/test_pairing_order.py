"""Replay invariants for parallel tools, interrupted batches, and reused IDs."""

import json
import unittest

from context_mri import (
    MRIScanReport,
    analyze_trace,
    apply_surgery,
    blocks_to_anthropic_payload,
    blocks_to_responses_payload,
    build_export_payload,
)
from context_mri.replay import run_ab_replay, verify_anthropic_protocol, verify_responses_protocol, verify_tool_pairing


USER = {"role": "user", "content": "Compare the two files."}
TEXT = {"type": "text", "text": "Keep the originals."}


def chat(calls, replies):
    return [
        {"role": "assistant", "tool_calls": [{"id": cid} for cid in calls]},
        *[{"role": "tool", "tool_call_id": cid} for cid in replies],
    ]


def anthropic(calls, replies):
    return [
        {"role": "assistant", "content": [{"type": "tool_use", "id": cid} for cid in calls]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid} for cid in replies]},
    ]


def responses(calls, replies):
    return [
        *[{"type": "function_call", "call_id": cid} for cid in calls],
        *[{"type": "function_call_output", "call_id": cid} for cid in replies],
    ]


class TestPairingOrder(unittest.TestCase):
    def assert_groups(self, expected, *groups):
        with self.subTest(protocol="chat", groups=groups):
            messages = [m for group in groups for m in chat(*group)]
            self.assertEqual(verify_tool_pairing([USER, *messages]), expected)
        with self.subTest(protocol="anthropic", groups=groups):
            messages = [m for group in groups for m in anthropic(*group)]
            self.assertEqual(verify_anthropic_protocol({"messages": [USER, *messages]}), expected)
        with self.subTest(protocol="responses", groups=groups):
            items = [item for group in groups for item in responses(*group)]
            self.assertEqual(verify_responses_protocol({"input": [USER, *items]}), expected)

    def test_parallel_reversed_then_reused_id(self):
        self.assert_groups(True, ("AB", "BA"), ("A", "A"))
        self.assert_groups(False, ("AB", "BA"), ("A", ""))

    def test_incomplete_or_ambiguous_batch(self):
        for calls, replies in [
            ("", "A"), ("AB", "A"), ("A", "AB"), ("A", "AA"),
            ("AA", "A"), ("AB", "AAB"), ("AB", "AA"),
        ]:
            self.assert_groups(False, (calls, replies))

    def test_invalid_identifiers(self):
        for bad in (None, "", " ", 123):
            self.assert_groups(False, ([bad], []))
            self.assert_groups(False, (["A"], ["A", bad]))

    def test_chat_requires_contiguous_replies(self):
        calls, first, last = chat("AB", "BA")
        for intervening in (USER, {"role": "assistant", "content": "Done."}, {"role": "system"}):
            self.assertFalse(verify_tool_pairing([USER, calls, first, intervening, last]))
        self.assertFalse(verify_tool_pairing([USER, first, calls, last, first]))

    def test_anthropic_results_must_lead_the_next_user_message(self):
        calls, results = anthropic("AB", "BA")
        for index in (0, 1, 2):
            blocks = results["content"].copy()
            blocks.insert(index, TEXT)
            payload = {"messages": [USER, calls, {"role": "user", "content": blocks}]}
            self.assertEqual(verify_anthropic_protocol(payload), index == 2)
        self.assertFalse(verify_anthropic_protocol({"messages": [USER, calls, USER]}))
        self.assertFalse(verify_anthropic_protocol({"messages": [results]}))
        self.assertFalse(verify_anthropic_protocol({"messages": [{**calls, "role": "user"}]}))
        self.assertFalse(verify_anthropic_protocol({"messages": [USER, {**results, "role": "assistant"}]}))

    def test_responses_distinguishes_reasoning_and_new_turns(self):
        call, reply = responses("A", "A")
        self.assertTrue(verify_responses_protocol({"input": "Compare the files."}))
        self.assertTrue(verify_responses_protocol({"input": [call, {"type": "reasoning"}, reply]}))
        for intervening in (USER, {"type": "message", "role": "assistant"}):
            self.assertFalse(verify_responses_protocol({"input": [call, intervening, reply]}))
        self.assertFalse(verify_responses_protocol({"input": [reply, call, reply]}))
        self.assertFalse(verify_responses_protocol({"input": responses("AB", "B") + responses("B", "AB")}))


class TestReplayRepairBoundary(unittest.TestCase):
    def test_before_sees_original_pairs_and_after_sees_repairs(self):
        call, reply = chat("A", "A")
        for case, messages, valid in [
            ("interrupted", [call], False),
            ("late", [call, USER, reply], False),
            ("intervening system", [call, {"role": "system", "content": "Stop."}, reply], False),
            ("intervening assistant", [call, {"role": "assistant", "content": "Done."}, reply], False),
            ("separate call messages", [call, *chat("B", "BA")], False),
            ("text and call in one message", [{**call, "content": "Reading."}, reply], True),
            ("orphan", [reply], False),
            ("duplicate", [call, reply, reply], False),
            ("same batch ID collision", chat("AA", "AA"), False),
            ("missing call ID", chat([None], ["call_001"]), False),
            ("blank call ID", chat([" "], [" "]), False),
            ("complete parallel batch and ID reuse", chat("AB", "BA") + [call, reply], True),
        ]:
            with self.subTest(case=case):
                report = analyze_trace(json.dumps({"messages": [USER, *messages]}), is_raw_text=True)
                replay = run_ab_replay(report, actions=[])
                for side, expected in ((replay.before, valid), (replay.after, True)):
                    self.assertEqual(side.tool_pairing_valid, expected)
                    self.assertEqual(side.anthropic_protocol_valid, expected)
                    self.assertEqual(side.responses_protocol_valid, expected)

    def test_anthropic_text_and_parallel_tools_in_one_message_are_valid(self):
        use, results = anthropic("AB", "BA")
        use["content"].insert(1, TEXT)
        messages = [USER, use, results]
        self.assertTrue(verify_anthropic_protocol({"messages": messages}))
        report = analyze_trace(json.dumps({"messages": messages}), is_raw_text=True)
        self.assertEqual(report.source_format, "anthropic_jsonl")
        replay = run_ab_replay(report, actions=[])
        for side in (replay.before, replay.after):
            self.assertTrue(side.tool_pairing_valid)
            self.assertTrue(side.anthropic_protocol_valid)
            self.assertTrue(side.responses_protocol_valid)

    def test_separate_anthropic_assistant_message_interrupts_a_call(self):
        use, results = anthropic("A", "A")
        messages = [USER, use, {"role": "assistant", "content": [TEXT]}, results]
        report = analyze_trace(json.dumps({"messages": messages}), is_raw_text=True)
        replay = run_ab_replay(report, actions=[])
        self.assertEqual(replay.before.message_count, 4)
        self.assertFalse(replay.before.tool_pairing_valid)
        self.assertFalse(replay.before.anthropic_protocol_valid)
        self.assertFalse(replay.before.responses_protocol_valid)
        self.assertTrue(replay.after.anthropic_protocol_valid)

    def test_responses_function_items_do_not_start_new_assistant_messages(self):
        report = analyze_trace(json.dumps({"input": [USER, *responses("AB", "BA")]}), is_raw_text=True)
        replay = run_ab_replay(report, actions=[])
        self.assertTrue(replay.before.responses_protocol_valid)
        self.assertTrue(replay.after.responses_protocol_valid)

    def test_boundary_flags_are_private_and_legacy_blocks_still_replay(self):
        report = analyze_trace(json.dumps({"messages": [USER, *chat("AB", "BA")]}), is_raw_text=True)
        self.assertTrue(report.blocks[1].starts_assistant_message)
        result = apply_surgery(report, [])
        key = "starts_assistant_message"
        self.assertNotIn(key, report.model_dump_json())
        self.assertNotIn(key, result.model_dump_json())
        for fmt in ("openai", "anthropic", "responses"):
            self.assertNotIn(key, json.dumps(build_export_payload(result, export_format=fmt)))
        legacy = MRIScanReport.model_validate_json(report.model_dump_json())
        self.assertFalse(legacy.blocks[1].starts_assistant_message)
        self.assertTrue(run_ab_replay(legacy, actions=[]).before.tool_pairing_valid)

    def test_missing_reply_id_cannot_match_a_placeholder(self):
        for cid, convert, verify in [
            ("toolu_000", blocks_to_anthropic_payload, verify_anthropic_protocol),
            ("fc_000", blocks_to_responses_payload, verify_responses_protocol),
        ]:
            with self.subTest(cid=cid):
                messages = [USER, *chat([cid], [None])]
                report = analyze_trace(json.dumps({"messages": messages}), is_raw_text=True)
                raw = convert(report.blocks, model_name=report.model_name, repair_dangling_calls=False)
                self.assertFalse(verify(raw))
                self.assertTrue(verify(convert(report.blocks, model_name=report.model_name)))

    def test_separate_assistant_messages_interrupt_calls_across_gemini_otel_and_langgraph(self):
        cases = [
            (
                "gemini",
                {
                    "contents": [
                        {"role": "user", "parts": [{"text": "Go"}]},
                        {"role": "model", "parts": [{"functionCall": {"id": "g1", "name": "read", "args": {}}}]},
                        {"role": "model", "parts": [{"text": "interrupted"}]},
                        {"role": "user", "parts": [{"functionResponse": {"id": "g1", "name": "read", "response": {"ok": 1}}}]},
                    ]
                },
            ),
            (
                "otel",
                {
                    "spans": [
                        {
                            "attributes": {
                                "gen_ai.input.messages": json.dumps([
                                    USER,
                                    {"role": "assistant", "tool_calls": [{"id": "o1", "function": {"name": "read", "arguments": "{}"}}]},
                                    {"role": "assistant", "content": "interrupted"},
                                    {"role": "tool", "tool_call_id": "o1", "content": "ok"},
                                ])
                            }
                        }
                    ]
                },
            ),
            (
                "langgraph",
                {
                    "channel_values": {
                        "messages": [
                            {"type": "human", "content": "Go"},
                            {"type": "ai", "content": "", "tool_calls": [{"id": "l1", "name": "read", "args": {}}]},
                            {"type": "ai", "content": "interrupted"},
                            {"type": "tool", "tool_call_id": "l1", "content": "ok"},
                        ]
                    }
                },
            ),
        ]
        for label, payload in cases:
            with self.subTest(ecosystem=label):
                report = analyze_trace(json.dumps(payload), is_raw_text=True)
                replay = run_ab_replay(report, actions=[])
                self.assertFalse(replay.before.tool_pairing_valid)
                self.assertFalse(replay.before.anthropic_protocol_valid)
                self.assertFalse(replay.before.responses_protocol_valid)
                self.assertTrue(replay.after.tool_pairing_valid)
                self.assertTrue(replay.after.anthropic_protocol_valid)
                self.assertTrue(replay.after.responses_protocol_valid)
