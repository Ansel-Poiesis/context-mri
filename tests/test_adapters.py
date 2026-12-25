"""Unit tests for OpenAI, Anthropic/Claude Code, and LangGraph trace adapters."""

from __future__ import annotations

import json
import unittest

from context_mri.adapters import load_trace


class TestAdapters(unittest.TestCase):
    def test_openai_chat_completions_format(self) -> None:
        payload = {
            "model": "gpt-4.1",
            "messages": [
                {"role": "system", "content": "You are a helpful SQL assistant."},
                {"role": "user", "content": "Inspect users table."},
                {
                    "role": "assistant",
                    "content": "Calling get_schema.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_schema", "arguments": '{"table": "users"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "get_schema", "content": "CREATE TABLE users (id INT);"},
            ],
        }
        trace = load_trace(json.dumps(payload), is_raw_text=True)
        self.assertEqual(trace.source_format, "openai_trace")
        self.assertEqual(trace.model_name, "gpt-4.1")
        self.assertEqual(len(trace.blocks), 5)
        res_blk = trace.blocks[-1]
        self.assertEqual(res_blk.block_type, "tool_result")
        self.assertEqual(res_blk.tool_target, "users")

    def test_codex_responses_jsonl_format(self) -> None:
        lines = [
            {"type": "session_meta", "payload": {"id": "codex_01", "model": "gpt-5"}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Read app.py"}]}},
            {"type": "response_item", "payload": {"type": "function_call", "call_id": "fc_1", "name": "read_file", "arguments": '{"path": "app.py"}'}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "fc_1", "output": "print('hello')"}},
        ]
        raw = "\n".join(json.dumps(x) for x in lines)
        trace = load_trace(raw, is_raw_text=True)
        self.assertEqual(trace.source_format, "openai_trace")
        self.assertEqual(trace.session_id, "codex_01")
        self.assertEqual(trace.model_name, "gpt-5")
        self.assertEqual([b.block_type for b in trace.blocks], ["user", "tool_call", "tool_result"])
        self.assertEqual(trace.blocks[-1].tool_target, "app.py")

    def test_anthropic_claude_code_streaming_dedup(self) -> None:
        lines = [
            {"type": "summary", "summary": "Should be ignored", "sessionId": "cc_99"},
            {
                "type": "user",
                "uuid": "u1",
                "sessionId": "cc_99",
                "message": {"role": "user", "content": [{"type": "text", "text": "Check config.yaml"}]},
            },
            # Partial streaming snapshot (same message.id -> must be evicted!)
            {
                "type": "assistant",
                "uuid": "a1_partial",
                "sessionId": "cc_99",
                "message": {"id": "msg_abc", "role": "assistant", "model": "claude-sonnet-4-5", "content": [{"type": "text", "text": "Reading..."}]},
            },
            # Final snapshot for message.id == msg_abc
            {
                "type": "assistant",
                "uuid": "a1_final",
                "sessionId": "cc_99",
                "message": {
                    "id": "msg_abc",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5",
                    "content": [
                        {"type": "text", "text": "Reading config.yaml now."},
                        {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"file_path": "config.yaml"}},
                    ],
                },
            },
            {
                "type": "user",
                "uuid": "u2",
                "sessionId": "cc_99",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "env: prod", "is_error": False}],
                },
            },
        ]
        raw = "\n".join(json.dumps(x) for x in lines)
        trace = load_trace(raw, is_raw_text=True)
        self.assertEqual(trace.source_format, "anthropic_jsonl")
        self.assertEqual(trace.session_id, "cc_99")
        # Must NOT contain the partial snapshot "Reading..."
        texts = [b.content for b in trace.blocks]
        self.assertNotIn("Reading...", texts)
        self.assertIn("Reading config.yaml now.", texts)
        self.assertEqual(trace.blocks[-1].tool_target, "config.yaml")

    def test_langgraph_checkpoint_format(self) -> None:
        checkpoint = {
            "thread_id": "lg_thread_07",
            "channel_values": {
                "messages": [
                    {"type": "system", "content": "You are a LangGraph triage agent."},
                    {"type": "human", "content": "Find failing test."},
                    {
                        "type": "ai",
                        "content": "Running pytest.",
                        "tool_calls": [{"id": "tc_9", "name": "bash", "args": {"command": "pytest -q"}}],
                    },
                    {"type": "tool", "tool_call_id": "tc_9", "name": "bash", "content": "AssertionError: exit code 1", "status": "error"},
                ]
            },
        }
        trace = load_trace(json.dumps(checkpoint), is_raw_text=True)
        self.assertEqual(trace.source_format, "langgraph_trace")
        self.assertEqual(trace.session_id, "lg_thread_07")
        self.assertEqual(len(trace.blocks), 5)
        self.assertTrue(trace.blocks[-1].is_error)
        self.assertEqual(trace.blocks[-1].tool_name, "bash")

    def test_source_code_read_not_misclassified_as_error(self) -> None:
        payload = {
            "model": "gpt-4.1",
            "messages": [
                {"role": "user", "content": "Read validator.py"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_src",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"file_path": "src/validator.py"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_src",
                    "name": "read_file",
                    "content": (
                        "# src/validator.py\n"
                        + "\n".join(f"def check_{i}(x):\n    if x < 0:\n        raise ValueError('bad')\n    return x" for i in range(20))
                    ),
                },
            ],
        }
        trace = load_trace(json.dumps(payload), is_raw_text=True)
        self.assertFalse(trace.blocks[-1].is_error)


if __name__ == "__main__":
    unittest.main()
