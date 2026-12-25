# Contributing to ContextMRI

Thank you for your interest in contributing to **ContextMRI**!

## Development Setup

```bash
git clone https://github.com/Ansel-Poiesis/context-mri.git
cd context-mri
pip install -e .
```

## Running Tests & Verification

All pull requests must pass the full suite with `ResourceWarning` promoted to errors, plus MCP self-audit and reproducible benchmarks:

```bash
# Full unit & integration test suite (59+ tests)
python -B -X utf8 -W error::ResourceWarning -m unittest discover -s tests -v

# Self-audit ContextMRI's own stdio MCP server (must stay >= 95/100, 0 collisions)
python -B -X utf8 -m context_mri audit-mcp \
  --max-schema-tokens 1000 \
  --max-collisions 0 \
  --min-health 95 \
  -- python -B -X utf8 -m context_mri mcp

# Verify reproducible benchmarks
python -B -X utf8 benchmarks/run_benchmarks.py
```

## Adding a New Trace Adapter

1. Subclass `TraceAdapter` in `context_mri/adapters/<provider>_trace.py` implementing `sniff(data, lines) -> float` and `parse(...) -> ParsedTrace`.
2. Register the adapter and aliases in `context_mri/adapters/__init__.py`.
3. Add unit tests covering auto-sniffing, `tool_call`/`tool_result` pairing, dangling call detection, and KV cache usage telemetry extraction.

## Engineering Guardrails

- **Zero external CDNs** in all generated HTML/cockpit pages — everything must render offline cleanly.
- **Zero private paths or secrets** in example traces, tests (except synthetic redactor fixtures), or screenshots.
- **Atomic writes**: use `context_mri.io_utils.atomic_write_text` for all file exports.
- **Protocol fidelity**: exported OpenAI, Anthropic Messages, and Responses API payloads must pass all hard validators in `context_mri/replay.py`.
