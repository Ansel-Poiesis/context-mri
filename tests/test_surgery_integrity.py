"""Regression fixtures for tool history integrity across surgery and export."""

import json
import unittest

from context_mri.analyzer import analyze_trace
from context_mri.surgeon import apply_surgery, blocks_to_openai_messages, build_export_payload, build_surgery_matrix


def calls(*ids, name="read_file", **args):
    return {
        "role": "assistant",
        "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args or {"path": "src/a.py"})}}
            for cid in ids
        ],
    }


def reply(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def report(*messages):
    return analyze_trace(json.dumps({"messages": [{"role": "user", "content": "Inspect."}, *messages]}),
                         format_hint="openai", is_raw_text=True)


def tool_results(result):
    return [(m["tool_call_id"], m["content"]) for m in result.cleaned_messages if m["role"] == "tool"]


TEXT = "value = 1\n" * 36
FINAL = {"role": "user", "content": "严禁覆盖现有文件，请只返回变更说明。"}


class TestSurgeryIntegrity(unittest.TestCase):
    def assert_paired(self, result):
        pending = set()
        for m in result.cleaned_messages:
            if m["role"] == "tool":
                self.assertIn(m["tool_call_id"], pending)
                pending.remove(m["tool_call_id"])
            else:
                self.assertFalse(pending)
                for call in m.get("tool_calls", []):
                    self.assertNotIn(call["id"], pending)
                    pending.add(call["id"])
        self.assertFalse(pending)

    def test_exact_duplicate_retains_most_recent_pair(self):
        out = apply_surgery(report(calls("a"), reply("a", TEXT), calls("b"), reply("b", TEXT), FINAL))
        self.assertEqual(tool_results(out), [("b", TEXT.strip())])
        self.assertEqual(out.cleaned_messages[-1], FINAL)

    def test_interrupted_reread_keeps_last_success(self):
        out = apply_surgery(report(calls("a"), reply("a", TEXT), calls("lost"), FINAL))
        self.assertEqual(tool_results(out), [("a", TEXT.strip())])
        self.assertEqual(out.dangling_calls_repaired, 1)

    def test_different_ranges_are_not_duplicates(self):
        out = apply_surgery(report(calls("a", path="a", offset=0), reply("a", TEXT),
                                   calls("b", path="a", offset=100), reply("b", TEXT)))
        self.assertEqual(len(tool_results(out)), 2)

    def test_shell_ranges_with_same_target_are_distinct(self):
        out = apply_surgery(report(calls("a", name="exec", cmd="head a"), reply("a", TEXT),
                                   calls("b", name="exec", cmd="tail a"), reply("b", TEXT)))
        self.assertEqual(len(tool_results(out)), 2)

    def test_unknown_operations_are_not_idempotent(self):
        out = apply_surgery(report(calls("a", name="submit"), reply("a", TEXT),
                                   calls("b", name="submit"), reply("b", TEXT)))
        self.assertEqual(len(tool_results(out)), 2)

    def test_changed_query_results_preserve_both_snapshots(self):
        out = apply_surgery(report(calls("a", name="get_logs"), reply("a", TEXT),
                                   calls("b", name="get_logs"), reply("b", "new content")))
        self.assertEqual(len(tool_results(out)), 2)

    def test_reused_id_never_excises_the_fresh_pair(self):
        out = apply_surgery(report(calls("a"), reply("a", TEXT), calls("a"), reply("a", TEXT)))
        self.assertEqual(tool_results(out), [("a", TEXT.strip())])

    def test_parallel_failures_do_not_erase_success_or_fake_a_retry(self):
        rep = report(calls("x", "ok", "y"), reply("y", "Error: missing"),
                     reply("x", "Error: denied"), reply("ok", "verified"), FINAL)
        self.assertFalse(any(f.pathology_type == "retry_spiral" for f in rep.findings))
        for out in build_surgery_matrix(rep).values():
            self.assert_paired(out)
            self.assertIn(("ok", "verified"), tool_results(out))
            self.assertEqual(out.cleaned_messages[-1], FINAL)

    def test_sequential_retry_keeps_parallel_success_and_assistant_text(self):
        note = "Keep the staging branch unchanged."
        rep = report(calls("x"), reply("x", "Error: missing"),
                     {"role": "assistant", "content": note},
                     calls("ok", "y"), reply("y", "Error: denied"), reply("ok", "verified"), FINAL)
        for bits, out in build_surgery_matrix(rep).items():
            self.assert_paired(out)
            self.assertIn(("ok", "verified"), tool_results(out))
            self.assertEqual(out.cleaned_messages[-1], FINAL)
            if bits[1] == "1":
                self.assertEqual(len(tool_results(out)), 1)
                content = " ".join(m.get("content") or "" for m in out.cleaned_messages)
                for phrase in (note, "missing", "denied"):
                    self.assertIn(phrase, content)

    def test_duplicate_result_and_cross_turn_result_are_not_active_replies(self):
        rep = report(calls("a", "b"), reply("b", "first"), reply("b", "duplicate"),
                     FINAL, reply("a", "late"))
        out = apply_surgery(rep, [])
        self.assert_paired(out)
        self.assertEqual(out.dangling_calls_repaired, 1)
        self.assertEqual([m["content"] for m in out.cleaned_messages if m["role"] == "user"],
                         ["Inspect.", FINAL["content"]])
        for fmt in ("openai", "anthropic", "responses"):
            payload = json.dumps(build_export_payload(out, export_format=fmt))
            for phrase in ("first", "duplicate", "late"):
                self.assertIn(phrase, payload)

    def test_duplicate_id_across_turns_is_scoped_to_each_call(self):
        rep = report(calls("id"), reply("id", TEXT), FINAL, calls("id"))
        self.assertEqual(rep.dangling_tool_call_ids, ["id"])
        out = apply_surgery(rep, [])
        self.assert_paired(out)
        self.assertEqual(out.dangling_calls_repaired, 1)
        self.assertEqual(tool_results(apply_surgery(rep)), [("id", TEXT.strip())])

    def test_matrix_without_messages_still_exports(self):
        rep = report(calls("a", "b"), reply("b", "verified"), FINAL)
        compact = apply_surgery(rep, [], skip_messages=True)
        complete = apply_surgery(rep, [])
        self.assertFalse(compact.cleaned_messages)
        for fmt in ("openai", "anthropic", "responses"):
            self.assertEqual(build_export_payload(compact, export_format=fmt),
                             build_export_payload(complete, export_format=fmt))

    def test_rule_file_is_not_trimmed_away(self):
        body = ("INFO data\n" * 450) + "不得将用户数据复制到其他位置。" + ("\nINFO data" * 450)
        out = apply_surgery(report(calls("a", path="AGENTS.md"), reply("a", body)),
                            ["trim_verbose_tool_outputs"])
        self.assertEqual(tool_results(out)[0][1], body)

    def test_repeated_ids_in_one_batch_consume_each_result_once(self):
        rep = report(calls("a", "a", "call_002"), reply("a", "first"),
                     reply("call_002", "other"), reply("a", "second"), FINAL)
        out = apply_surgery(rep, [])
        self.assert_paired(out)
        self.assertEqual([text for _, text in tool_results(out)], ["first", "other", "second"])
        self.assertEqual(out.dangling_calls_repaired, 0)

    def test_incomplete_retry_batch_cannot_absorb_later_reused_id(self):
        for ids in (("dup", "x"), ("x", "dup")):
            with self.subTest(order=ids):
                first = calls(*ids)
                first["content"] = "Inspect both files."
                rep = report(first, reply("x", "Error: missing"),
                             calls("y"), reply("y", "Error: denied"),
                             calls("dup", name="get_logs"), reply("dup", "fresh payload"), FINAL)
                self.assertFalse(any(f.pathology_type == "retry_spiral" for f in rep.findings))
                for result in build_surgery_matrix(rep).values():
                    self.assert_paired(result)
                    messages = result.cleaned_messages
                    self.assertEqual(messages[1]["content"], first["content"])
                    self.assertIn("tool_calls", messages[1])
                    self.assertEqual(messages[-3]["tool_calls"][0]["function"]["name"], "get_logs")
                    self.assertEqual(messages[-2], {**reply("dup", "fresh payload"), "name": "get_logs"})
                    self.assertEqual(result.dangling_calls_repaired, 1)

    def test_closed_batches_may_reuse_id_without_rewriting_history(self):
        rep = report(calls("id"), reply("id", "first"), calls("id", name="get_logs"), reply("id", "second"))
        result = apply_surgery(rep, [])
        self.assert_paired(result)
        self.assertEqual(tool_results(result), [("id", "first"), ("id", "second")])
        self.assertEqual(result.cleaned_messages, blocks_to_openai_messages(rep.blocks, repair_dangling_calls=False)[0])

    def test_duplicate_id_with_distinct_tools_uses_paired_names(self):
        group = calls("id")
        group["tool_calls"].extend(calls("id", name="get_logs")["tool_calls"])
        rep = report(group, reply("id", "file"), reply("id", "log"))
        result = apply_surgery(rep, [])
        self.assert_paired(result)
        names = [(m["name"], m["content"]) for m in result.cleaned_messages if m["role"] == "tool"]
        self.assertEqual(names, [("read_file", "file"), ("get_logs", "log")])

    def test_diagnostic_export_preserves_orphan_status(self):
        rep = report(calls("a"), reply("a", "success"), FINAL, reply("a", "duplicate"))
        raw, count = blocks_to_openai_messages(rep.blocks, repair_dangling_calls=False)
        self.assertEqual(count, 0)
        self.assertEqual(raw[-1]["role"], "tool")
        self.assertEqual(raw[-1]["content"], "duplicate")
        self.assert_paired(apply_surgery(rep, []))

    def test_two_errors_followed_by_success_do_not_rewrite_final_user(self):
        rep = report(calls("a"), reply("a", "Error: missing"), calls("b"),
                     reply("b", "Error: denied"), calls("c"), reply("c", TEXT), FINAL)
        out = apply_surgery(rep)
        self.assertEqual(tool_results(out), [("c", TEXT.strip())])
        self.assertEqual(out.cleaned_messages[-1], FINAL)
        self.assert_paired(out)


if __name__ == "__main__":
    unittest.main()
