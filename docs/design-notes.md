# Design notes and known caveats

Decisions behind the current shape of the pair, and the gaps that are known
and deliberately left for later. Usage is in `../README.md`; history is in
`dev-log.md`.

## The pair

- `main.py` (server, FastAPI) runs on the model machine; it launches
  `llama-server` subprocesses and proxies OpenAI-compatible requests to them.
- `model_server_cli.py` (client) runs anywhere that can reach the server.
  It holds no model registry of its own: names, limits, speeds, and KV costs
  all come from the server over HTTP. That is the main portability property
  the CLI has — keep it that way.
- They live in one repo because they share a wire contract that changes
  together. They are *deployed* separately: server machine needs
  `requirements.txt` minus `requests`; a client machine needs only
  `model_server_cli.py` plus `requests` (and optionally a `.env`).

## Configuration

See `../README.md` (Configuration) and `.env.example`. Summary of the
decisions: one shared `.env`, namespaced variables, precedence
flag > real env > `.env` > built-in default, localhost as the CLI's
built-in default server. The `.env` loader is intentionally tiny (see
`dev-log.md` for its limits) and duplicated in both scripts.

One naming trap: `MODEL_MANAGER_PORT` (server) and the CLI's built-in
default (`127.0.0.1:8181`) must agree by convention only. If you change one,
change the other — or set `MODEL_SERVER_URL` explicitly.

## State file caveats (known, not yet fixed)

`launch` saves per-model entries (secret, endpoint, server, …) to
`.model_server_state.json` next to the CLI; `stop`/`endpoint`/`chat` re-read
it. The file contains secrets — it is gitignored, but treat it as sensitive
wherever it lives.

Known limitations, left as-is for now:

- Entries are keyed by **model name only**, not by server. Launching model
  `ornith` from two different servers overwrites/cross-reuses entries
  (the recorded `server` field is informational today). A per-server
  keying would fix this; it changes the state schema.
- `stop` does not clear the saved entry, so `endpoint`/`chat` can happily
  resurrect a stopped model's endpoint/secret until the next launch.
- `endpoint`/`chat` without `--model` use the *first* entry in the file,
  not the most recent launch. Pass `--model` when in doubt.

## Compatibility fragilities

The CLI matches the current server's responses exactly, but several shapes
are duplicated by hand and will drift silently if the server changes:

- `VALID_KV_DTYPES` in the CLI duplicates `VALID_KV_TYPES` in `main.py`.
- `estimate` output keys (preset names, `fits_full_gpu`/`fits_ram`,
  `partial_gpu` subfields) are hardcoded in the CLI's printers; unknown or
  renamed server fields degrade to `?` rather than an error.
- The server exposes no version/capability endpoint, so there is no
  negotiation: a mismatched CLI/server pair fails at runtime, not at
  handshake. Adding e.g. a `version` field to `GET /` would be the cheap
  place to start if this ever bites.

Deliberately not exposed by the CLI (server supports them): `threads` on
launch, and `prompt_tokens`/`output_tokens`/`gpu_layers`/`kv_dtype` on
`/estimate`. The CLI shows the server's precomputed tables and its
recommendation; it does not do per-parameter what-if estimates.

Error handling is uneven by history: `launch`/`estimate`/`chat` print a
short error and exit 1, while `status`/`stop`/`resources` let
`requests` exceptions (connection refused, HTTP errors) propagate as
tracebacks. A top-level handler would unify this; it was out of scope for
the CLI bring-up changes.

## Server-side portability blockers (context, not CLI tasks)

Making the pair run on an arbitrary machine is mostly a *server* job. Known
blockers in `main.py` today:

- Binary and model paths are hardcoded Windows paths (`D:\llms\…`,
  `BIN_CPU`/`BIN_VULKAN`, the `MODELS` registry). The intended direction is
  discovery/configuration (env or config file), not more literals.
- `ram_info()` uses `ctypes.windll` (`GlobalMemoryStatusEx`) and will raise
  on non-Windows; `ctx_note()` calls it for sub-advisory contexts, so a
  Linux launch can succeed yet fail to answer. VRAM probing loads
  `ggml-vulkan.dll` via `os.add_dll_directory` — Windows-only as written.
- Process management assumes Windows: `CREATE_NO_WINDOW` creation flag and
  a `taskkill` fallback in `stop_instance`.
- `/estimate` speed tables are static measurements from one specific
  machine (see comments in `main.py`); on different hardware they are
  wrong-but-labelled, and a model without measured samples breaks
  per-model estimates server-side.

Until those move, "universal pair" realistically means: *any Windows
machine configured like the original, plus a CLI that runs anywhere*.
