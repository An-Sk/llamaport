# Docs

Start with `../README.md` for usage and setup. This folder holds the
material that does not belong in a README:

- `dev-log.md` — dated decisions, caveats, and surprises worth keeping.
  Coverage starts at the CLI addition (2026-12-16); earlier history is in
  `git log`.
- `design-notes.md` — why the pair is shaped the way it is, known
  limitations (state file, compatibility fragilities), and the server-side
  portability blockers that remain.
- `debugging_stt.md` — ordered runbook for local speech-to-text (llama.cpp +
  Qwen3-ASR + Hermes command provider): provider wiring, model launcher,
  ffmpeg mic self-test, browser mic check, duration limits, temp-file retention.
