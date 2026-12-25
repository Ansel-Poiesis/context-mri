"""Unit & end-to-end tests for Rich/JSON/HTML reporters and Typer CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from rich.console import Console
from typer.testing import CliRunner

from context_mri.analyzer import analyze_trace
from context_mri.cli import app
from context_mri.reporter import export_report_json, render_html_report, render_terminal_report
from context_mri.surgeon import ALL_SURGERY_ACTIONS, apply_surgery

DEMO_TRACE = Path(__file__).resolve().parent.parent / "examples" / "bloated_agent_session.jsonl"


class TestReporterAndCLI(unittest.TestCase):
    def test_html_single_file_report(self) -> None:
        report = analyze_trace(DEMO_TRACE)
        html_doc = render_html_report(report)
        self.assertIn("<!DOCTYPE html>", html_doc)
        self.assertIn("const MRI_DATA =", html_doc)
        self.assertIn("Lost-in-the-Middle", html_doc)
        self.assertIn('"1111"', html_doc)
        self.assertIn('"0000"', html_doc)
        # Strict offline zero-CDN guarantee
        self.assertNotIn("https://cdn", html_doc)
        self.assertNotIn("http://cdn", html_doc)
        # Strict UI hygiene: no middle dot U+00B7 in UI chrome
        self.assertNotIn("·", html_doc)

    def test_terminal_and_json_report(self) -> None:
        report = analyze_trace(DEMO_TRACE)
        surgery = apply_surgery(report, list(ALL_SURGERY_ACTIONS))
        con = Console(record=True, width=120)
        render_terminal_report(report, surgery=surgery, console=con)
        rendered = con.export_text()
        self.assertIn("ContextMRI Scan Report", rendered)
        self.assertIn("Context Surgery Simulation Outcome", rendered)

        with tempfile.TemporaryDirectory() as td:
            jpath = export_report_json(report, Path(td) / "report.json", surgery=surgery)
            parsed = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertIn("scan_report", parsed)
            self.assertIn("surgery_result", parsed)

    def test_cli_scan_surgery_demo_e2e(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "demo_out"
            res_demo = runner.invoke(app, ["demo", "--out-dir", str(out_dir)])
            self.assertEqual(res_demo.exit_code, 0, msg=res_demo.output)
            self.assertTrue((out_dir / "context_mri_report.html").is_file())
            self.assertTrue((out_dir / "context_mri_report.json").is_file())
            self.assertTrue((out_dir / "cleaned_messages.json").is_file())

            scan_html = Path(td) / "scan.html"
            res_scan = runner.invoke(app, ["scan", str(DEMO_TRACE), "--html", str(scan_html)])
            self.assertEqual(res_scan.exit_code, 0, msg=res_scan.output)
            self.assertTrue(scan_html.is_file())

            clean_msg = Path(td) / "custom_cleaned.json"
            res_surg = runner.invoke(
                app,
                [
                    "surgery",
                    str(DEMO_TRACE),
                    "--actions",
                    "prune_stale_tools,pin_constraints_to_edges",
                    "--out",
                    str(clean_msg),
                ],
            )
            self.assertEqual(res_surg.exit_code, 0, msg=res_surg.output)
            self.assertTrue(clean_msg.is_file())


if __name__ == "__main__":
    unittest.main()
