"""Message fidelity across the streaming loader and in-memory trace reader."""

import json
import tempfile
import unittest
from pathlib import Path

from context_mri.adapters import load_trace


class TraceRetentionTests(unittest.TestCase):
    def check_records(self, records, expected, source_format="openai_trace"):
        text = "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sample.jsonl"
            path.write_text(text, encoding="utf-8")
            for source, raw in ((path, False), (text, True)):
                with self.subTest(raw=raw):
                    parsed = load_trace(source, is_raw_text=raw)
                    self.assertEqual(parsed.source_format, source_format)
                    self.assertEqual([(b.role, b.content) for b in parsed.blocks], expected)

    def test_inline_images_do_not_swallow_following_instructions(self):
        uri = "data:image/png;base64,"
        payload = "A+" * 4500
        text = f"附件 {uri}{payload}\n禁止外发。\n{uri}{payload} keep the \"original\"."
        self.check_records(
            [{"role": "user", "content": text}, {"role": "assistant", "content": "收到"}],
            [("user", text.replace(payload, "<omitted>")), ("assistant", "收到")],
        )

    def test_long_otel_messages_with_shared_prefix_survive_repeated_snapshots(self):
        shared = "请根据附件复核条款。\n" * 36
        messages = [
            {"role": "user", "content": shared + "禁止外发。"},
            {"role": "assistant", "content": "已记录"},
            {"role": "user", "content": shared + "保留原件。"},
        ]
        spans = [{"attributes": {"gen_ai.input.messages": json.dumps(messages[:n])}} for n in (2, 3)]
        self.check_records(
            [{"spans": spans}], [(m["role"], m["content"]) for m in messages], "otel_genai"
        )

    def test_responses_string_input_keeps_instructions_separate(self):
        self.check_records(
            [{"instructions": "Never delete files.", "input": "列出差异。"}],
            [("system", "Never delete files."), ("user", "列出差异。")],
        )

    def test_one_line_chat_and_envelopes(self):
        user = {"role": "user", "content": "保留原件。"}
        expected = [("user", user["content"])]
        self.check_records([user], expected)
        self.check_records([{"type": "response_item", "payload": user}], expected)
        self.check_records([{"type": "user", "message": user}], expected, "anthropic_jsonl")
        self.check_records([{"role": "user", "parts": [{"text": user["content"]}]}], expected, "gemini_trace")
