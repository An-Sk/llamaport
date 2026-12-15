# Dev log

Records decisions, caveats, and surprises that commit messages cannot
capture. Commit subjects say *what* changed; this log says *why this shape*
and *what to watch out for*.

**Coverage starts at the CLI addition** (`fea357b`, 2026-12-16), when
`model_server_cli.py` entered this repo next to `main.py`. Earlier server
history is in `git log` only and is intentionally not backfilled here.

## 2026-12-16 — CLI joins the server repo

- The CLI was copied from `agno-pentest-agents/dev_tools/` (working-tree
  version, including its then-uncommitted port fix `8050 → 8181`), not from
  that repo's committed HEAD. Reason: the committed copy still carried the
  old default port after the server's port became configurable, which is
  exactly the cross-repo drift this move is meant to stop.
- One repo for the pair, even though the CLI will usually be *installed*
  alone on client machines. A repo is not an install unit: copying one file
  to a client stays possible. What the shared repo buys is atomic changes to
  the wire contract (routes, field names, defaults) — the CLI hardcodes
  several server response shapes, so the two must move together.
- Revisit trigger for splitting the CLI into its own repo: another project
  starts importing it as a library, or it needs a release cadence
  independent of the server.

## 2026-12-16 — Configuration: one shared `.env`

- Decision: a single `.env` beside both scripts, with namespaced variables
  (`MODEL_MANAGER_*` for the server, `MODEL_SERVER_*` for the CLI), rather
  than two files. Both scripts parse it with a small built-in loader (no
  `python-dotenv` dependency), searching `$LLAMAPORT_ENV_FILE`, then
  `./.env`, then `<script dir>/.env`; only the first found is loaded.
- Precedence, highest first: CLI flags > real environment > `.env` > built-in
  defaults. This is deliberate: a shell-exported value during debugging must
  not be silently overridden by a stale file.
- Behaviour change to be aware of: the CLI's built-in default server is now
  `http://127.0.0.1:8181`. There is deliberately no personal host/IP in the
  code anymore; set `MODEL_SERVER_URL` in `.env` (see `.env.example`) to
  restore addressing a specific machine.
- Loader limitations: plain `KEY=VALUE` lines only — no multi-line values, no
  interpolation; surrounding single/double quotes are stripped; malformed
  lines are ignored rather than fatal. The parser is duplicated in
  `main.py` and `model_server_cli.py` on purpose: the server must not depend
  on the CLI file (or vice versa) just to read config.
- The server-side loader shipped compile-checked but **not live-tested**
  (no FastAPI installed in the dev environment at the time; see Testing).

## 2026-12-16 — CLI correctness fixes

- **Flag placement bug.** `--server`/`--timeout` before the subcommand were
  silently discarded: the shared subparser parent's `default=None` overwrote
  the already-parsed top-level values. Fixed with
  `default=argparse.SUPPRESS` on the subparser side; when a flag is given in
  both positions, the after-subcommand value wins.
- **Timeouts are per-command, on purpose.** The old flat 120s CLI timeout
  could expire while the server was still inside its own 1800s
  `wait_healthy` for `llama-server`, losing the launch secret (the server
  only returns it once healthy — there is no way for the CLI to recover it
  on timeout, only to say so and point at `status`). Hence: 120s general,
  1860s launch, 1800s chat; flags and `MODEL_SERVER_TIMEOUT` still override.
- **Canonical launch values.** Launch state now records what the server
  returned (`api_base`, resolved `ctx`, cache types, secret) instead of
  reconstructing them from flags; an explicit `--endpoint` still wins for
  the saved endpoint, and `--secret` is now only a fallback. This matters
  when the address the CLI used to reach the server is not the address
  clients should use (e.g. different interfaces per machine).
- **`endpoint --env`** prints `LLAMAPORT_BASE_URL` / `LLAMAPORT_API_KEY` /
  `LLAMAPORT_MODEL` for both POSIX and PowerShell. The previous output was
  PowerShell-only and carried variable names belonging to one consumer
  project; the llamaport pair is consumer-agnostic.

## 2026-12-16 — Testing: mock server only

- `tests/test_model_server_cli.py` runs the CLI black-box against a stub
  HTTP server (16 tests). Chosen because no real manager/`llama-server` was
  available in the dev environment, and the CLI's contract is plain HTTP
  JSON — the stub records exactly what the CLI sends and replies with
  server-shaped payloads, including adversarial ones (canonical values
  differing from flags, content-parts chat replies, tool-call replies,
  delayed responses for timeouts).
- Consequence: nothing here proves the CLI against a live `main.py`. In
  particular the server's `.env` loading and all Windows-specific server
  paths remain unverified end-to-end (see `design-notes.md`).
