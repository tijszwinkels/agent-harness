# Agent Harness

**Chat-ops for coding agents — the service layer.**

Agent Harness is an HTTP/SSE service (plus the Python primitives behind it)
that puts a single, uniform API in front of CLI coding agents — Claude Code,
Codex, and pi. You create a *session*, start a *run*, stream *events*, and read
back *normalized messages* — the same way regardless of which agent CLI is
underneath.

It is the backend half of a two-part chat-ops stack. The frontend,
[mm-bridge](https://github.com/tijszwinkels/mm-bridge), turns Mattermost
messages into harness runs and streams the replies back into chat. Agent
Harness is the engine that actually drives the agents; mm-bridge is one client
of its API, and you can write others.

## What it does

- **One API for many agent CLIs.** Backends for `claude-code`, `codex`, and
  `pi`, all exposed through the same `/v1` session/run/event endpoints.
- **Hybrid orchestrator *and* observer.** Runs the harness launches itself are
  fully managed (subprocess lifecycle, queueing, interrupt, live output). Agent
  sessions started *outside* the harness are discovered by watching each
  backend's transcript files and surfaced through the *same* API and event
  schema. `Session.origin` / `Run.origin` distinguish `harness` from
  `external`.
- **Live event streaming.** A server-sent-events stream with monotonic
  sequence numbers, replay from any offset, and live subscription — so a client
  can reconnect and catch up without missing or double-counting events.
- **Normalized messages.** Per-backend transcript records are parsed into one
  shared message-block model (text, thinking, tool use, usage); see
  [`docs/transcript-normalization.md`](docs/transcript-normalization.md) for
  coverage and limits.
- **Durable or in-memory.** Runs against an in-memory repository by default, or
  a SQLite database (`--database`) for state that survives restarts.

## Architecture

```
                        ┌──────────────────────────────┐
   chat / other client  │        Agent Harness         │
   ───────────────────► │        FastAPI  /v1          │
     (e.g. mm-bridge)    │  sessions · runs · events    │
                        │        SSE  /v1/events        │
                        └───────┬───────────────┬───────┘
                                │               │
                    orchestrator│               │observer
                 (harness-owned │               │ (external sessions,
                    subprocess  │               │  watchfiles on
                    lifecycle)  │               │  transcript roots)
                                ▼               ▼
                       claude-code · codex · pi CLIs
                                │               │
                                └──── event bus ┘
                             (durable / in-memory,
                          monotonic seq, replay + live)
```

Everything a run produces — whether the harness launched it or merely observed
it — lands on one event bus and is materialized into the same repository, so
`GET /v1/sessions/{id}/messages` and the SSE stream look identical for both
origins.

Source modules: `api.py` (routes), `orchestrator.py` (harness-owned runs),
`observer.py` + `rollout_discovery.py` (external-session watching), `events.py`
(bus, sequencing, replay), `repository.py` / `storage.py` (in-memory + SQLite),
`backends.py` (per-CLI command builders), `models.py` (Pydantic v2 schema),
`usage.py` (token accounting).

## API surface

All application endpoints are under `/v1` (health is also exposed unversioned).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/v1/health` | Liveness plus transcript-observation state; 503 when configured observation has failed. |
| GET | `/v1/backends` | List available backends. |
| GET | `/v1/backends/{name}/models` | Backend model catalog (may be empty). |
| POST | `/v1/sessions` | Create a session. |
| GET | `/v1/sessions` | List sessions (`data`), with observation coverage (`observation`) and unexpired busy leases (`live_leases`). |
| GET | `/v1/sessions/{id}` | Fetch a session. |
| PATCH | `/v1/sessions/{id}` | Update a session (e.g. title). |
| DELETE | `/v1/sessions/{id}` | Archive a session. |
| POST | `/v1/sessions/{id}/runs` | Start (or append) a run. |
| GET | `/v1/sessions/{id}/runs` | List runs. |
| GET | `/v1/sessions/{id}/runs/{run_id}` | Fetch a run. |
| DELETE | `/v1/sessions/{id}/runs/{run_id}` | Interrupt a run. |
| GET | `/v1/sessions/{id}/messages` | Normalized messages. |
| GET | `/v1/sessions/{id}/events` | This session's events. |
| GET | `/v1/events` | Global SSE event stream. |
| GET | `/v1/events/max-sequence` | Highest sequence number (for replay/resume). |
| POST/GET | `/v1/sessions/{id}/mailbox` | Send / list worker messages (see [Worker messaging](#worker-messaging)). |
| POST | `/v1/sessions/{id}/mailbox/ack` | Mark inbox messages read. |
| GET | `/v1/mailbox/status` | Undelivered mail and active runs. |

The ASGI application import string is `agent_harness.api:app`.

## Requirements

- **Python ≥ 3.12.**
- **The agent CLIs you intend to drive, on `PATH`** — `claude`, `codex`, and/or
  `pi`. The harness invokes them by bare name (no wrapper, no configurable
  binary path).
- **Linux preferred.** The harness runs on macOS too, but process-group reaping
  and transcript observation are exercised primarily on Linux.
- For real execution, whatever each agent CLI itself needs (auth, network).

## Running the service

```bash
uv run agent-harness serve \
  --host 127.0.0.1 \
  --port 8000 \
  --database .agent-harness.db
```

Key flags:

- `--execute-runs` — actually launch backend CLI processes for
  `POST /v1/sessions/{id}/runs`. **Without it, run creation records the input
  message and publishes API events but does not invoke any CLI** — useful for
  API-shape testing.
- `--database PATH` — use SQLite for durable state (default: in-memory).
- `--no-observer` — disable automatic observation of transcript roots.
- `--observe-root PATH` — watch an additional transcript root (repeatable).
- `--codex-name-index PATH` — codex thread-name index to read. By default the
  harness reads `session_index.jsonl` beside an observed
  `<CODEX_HOME>/sessions` root; set this for a custom codex home or root.
- `--cors-origin ORIGIN` — allow a browser origin (repeatable).

By default the server observes the known Claude Code, Codex, and pi transcript
roots under `HOME` when those directories exist. Observed sessions take the
backend's own conversation name as their `title` (pi `/name`, claude
`/rename` or its generated title, codex thread names) unless a client set
one; see `specs/2026-10-07-native-title-coverage.md`.

### Security: the API is unauthenticated

The harness HTTP/SSE API has **no authentication** and spawns agent CLIs with
`--dangerously-skip-permissions`. Anyone who can reach the port can start
sessions and run arbitrary commands as the service user. Therefore:

- **Bind loopback (`--host 127.0.0.1`, the default).** The bridge and other
  local clients reach the harness over localhost.
- **Do not bind `0.0.0.0` on a public-IP host** — that is unauthenticated
  remote code execution. If you need remote access, firewall the port and put
  an authenticating reverse proxy in front. `serve` logs a prominent WARNING at
  startup whenever `--host` is not a loopback address.

## Observing external sessions

The observer watches each backend's transcript files with `watchfiles` and
replays their records through the same event bus as harness-owned runs.

Observation degrades without stopping. Unpaired UTF-16 surrogates in
conversation text (for example, half an emoji cut off by a tool) become U+FFFD.
A record whose data still can't be stored is skipped. The skip is counted and
logged as metadata only, at a rate-limited pace. A storage or I/O failure is
never skipped: that transcript waits at its cursor and is retried with backoff.
If the watcher itself fails, it restarts up to 3 times with backoff, then
catches up missed writes from the saved cursors. After a 4th consecutive
failure without progress it stays `failed` until the service is restarted.
`/health` and the `observation` field of `GET /v1/sessions` report this state,
so a session count is never presented as complete when observation is not.

> **The observer only sees the machine it runs on.** It is a filesystem
> watcher over local paths (`~/.claude/projects`, `~/.codex/sessions`,
> `~/.pi/agent/sessions`) — nothing about it reaches across a network. A
> terminal session on your laptop does **not** appear in a harness running on a
> server, no matter how the two are otherwise connected. To surface laptop
> sessions you need either (a) a harness + bridge running on the laptop itself,
> or (b) transport that lands the laptop's transcript files under an
> `--observe-root` on the harness host. Resume has the same constraint in
> reverse: the harness re-invokes the backend CLI *locally*, so it can only
> continue a conversation whose transcript is on its own disk.

To try it against a safe fake transcript instead of your real sessions:

```bash
mkdir -p /tmp/agent-harness-observer-demo
uv run agent-harness serve --port 8000 \
  --observe-root /tmp/agent-harness-observer-demo
# in another shell:
python examples/python/observer_external.py \
  --base-url http://127.0.0.1:8000 --root /tmp/agent-harness-observer-demo
```

See [`examples/`](examples/) for curl and Python clients.

## Appending and resume semantics

Appending to an observed external session uses the same run endpoint. With
`--execute-runs` enabled:

- `codex_<uuid>` sessions launch `codex exec resume --json --model <model>
  <uuid> <message>`.
- `claude_<uuid>` sessions launch `claude --print --output-format stream-json
  --include-partial-messages --model <model> --resume <uuid> <message>`.
- pi `ses_<32hex>` sessions launch `pi -p [--model <provider/model>]
  --session <transcript-path> <message>` from the session's project path,
  resuming the exact transcript the observer read. pi appends to the *same*
  file the terminal created rather than branching into a new one, so this is
  headless continuation of one conversation — not a fork, and not remote
  control of a live pi TUI.

  **Close the terminal's pi session before continuing it from elsewhere, and
  reload it before going back.** An open pi keeps its own in-memory copy of the
  conversation; headless turns and terminal turns then become *sibling
  branches* of the same parent, and whoever reopens the file next sees only the
  branch appended last — the other side's turns are silently absent from the
  model's context.

  Both pi resume forms are create-if-missing: an unknown `--session-id`, or a
  `--session` path that doesn't exist, starts a *new* conversation instead of
  failing. So before creating the run the harness checks the recorded
  transcript exists and that its `session` header names this session, and
  returns `409 Conflict` otherwise rather than handing back an answer with no
  memory of the thread.

Harness-created sessions launch a fresh non-interactive backend process and
bind the backend's own session id from its output so subsequent turns resume
in-context.

## Worker messaging

Agents can delegate to each other on one machine with three backend-neutral
calls (details: [`docs/worker-messaging.md`](docs/worker-messaging.md)):

```bash
agent-harness worker spawn --backend codex "Review this branch; reply with findings."
agent-harness worker send <address> "text"
agent-harness worker inbox
```

- `spawn` starts a worker in a **fresh** session and returns its address at
  once. `send` returns as soon as the message is stored.
- `spawn --no-brief` only creates the worker; its first message, sent later
  with `send`, starts its first turn like any follow-up.
- **Turn-based workers** (sessions this harness launched) exit after each
  turn. A message to one resumes the **same conversation in a new process**;
  if it is busy, the message waits until the current run ends.
- **Interactive sessions** (observed `origin=external` sessions, e.g. a TUI)
  are never resumed: their messages are stored and read with `inbox`.
- Every harness-launched run gets `AGENT_HARNESS_SESSION` (its own address)
  and `AGENT_HARNESS_URL`, so a worker can reply with no configuration.
- A worker inherits its spawner's permission bypass (restricted when there
  is no harness spawner); `--bypass-permissions` / `--no-bypass-permissions`
  choose explicitly.
- `agent-harness up` / `down --task <id>` let a task launcher reuse or start
  a loopback-only harness and, on close, wait for pending deliveries and stop
  only a harness it started.

## Installation

A standalone install runbook for the harness is planned but not yet written.
For now, the full-stack install guide — provisioning Mattermost, the harness,
and the bridge together — lives in mm-bridge's
[`INSTALL.md`](https://github.com/tijszwinkels/mm-bridge); its harness-side
steps stand on their own if you only want the service.

To install the CLI from a checkout:

```bash
uv tool install .        # provides the `agent-harness` command
agent-harness serve --help
```

## Development

```bash
uv run pytest
```

## License

[MIT](LICENSE) © 2026 Tijs Zwinkels
