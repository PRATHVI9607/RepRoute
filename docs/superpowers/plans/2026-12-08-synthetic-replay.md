# Synthetic Replay Implementation Plan

> **For agentic workers:** Use the executing-plans skill. Steps use checkbox syntax for tracking.

**Goal:** Exercise one simulated device and the existing cloud transport without an SHHS bundle.

**Architecture:** A standalone Python script generates deterministic synthetic windows and mock decisions, sends decision frames over localhost to the existing `CloudServer`, and writes explicitly synthetic per-window JSONL and a summary outside research outputs. It does not call the real model or selector.

**Tech Stack:** Python 3.12, asyncio, numpy, existing Kai frame and cloud transport, pytest.

**Spec:** Approved in chat: synthetic windows and mock decisions, localhost cloud transport, per-window outcomes and timing, separate output; no model, representation-selection, or certification claims.

## Global Constraints

- Do not modify the research core, existing artifacts, or SHHS download.
- Label results synthetic and uncertified; do not imply EEG performance.
- Use a user-specified output directory and do not silently overwrite outputs.

## Review Focus

- Zero or negative window counts must fail clearly.
- Existing output files must not be overwritten.
- Unexpected cloud replies must fail instead of being reported as successes.
- Connections must close even if a request fails.
- Tests must not rely on fixed localhost ports or timing values.

### Task 1: Synthetic localhost replay

**Files:**
- Create: `scripts/synthetic_replay.py`
- Create: `tests/test_synthetic_replay.py`

**Interfaces:**
- Produce: `async def replay(count: int) -> list[dict]` returning per-window IDs, synthetic decisions, cloud replies, wire-byte counts and measured round-trip milliseconds.
- Produce: CLI accepting `--count` and required `--out`, writing `windows.jsonl` and `summary.json` there.

- [ ] Write tests for deterministic decisions, matching reply IDs and decisions, byte counts, nonnegative timing, invalid counts, unexpected replies, and cleanup on errors.
- [ ] Run the tests and verify they fail because the script does not yet exist.
- [ ] Implement deterministic generated windows and mock decisions; use `Frame`, `DECISION_CODE`, `CloudServer.serve_client` and `read_reply` over an ephemeral localhost port. Do not initialize or run a model.
- [ ] Add CLI tests for explicit synthetic/uncertified labels, output contents, invalid count and refusal to overwrite existing outputs.
- [ ] Implement the CLI, reject existing output files before writing, and document a runnable example in its module docstring.
- [ ] Run the targeted tests, the script end to end with a temporary output directory, and `git diff --check`.
