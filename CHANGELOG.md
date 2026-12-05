# Changelog

## 0.3.3 — 2026-12-05

- `team_delete` (sync and async), mirroring the new MCP tool. Memory
  sources stay where they are.

## 0.3.2 — 2026-12-05

Release plumbing only: the publish workflow now uses a PyPI token secret
instead of trusted publishing (no publisher is configured on the project).

## 0.3.1 — 2026-12-05

- REST data-plane helpers with no MCP counterpart: `list_sources`,
  `edit_source`, `feedback`, `export_partition`, `import_bundle`,
  `wipe_partition`, `subscribe_events`, `list_event_subscriptions`,
  `unsubscribe_events` (sync and async)
- `EvidenceRef.console_url` carries the console link for a source.

## 0.3.0 — 2026-12-04

- Add methods for lessons, sessions, skills, teams, presence, artifacts,
  timelines, delegated keys and usage, mirroring the new MCP tools.
- Blocking and async clients stay signature-identical.

## 0.2.3 — pre-release

- Fixed the async client: its default retry sleep was the sync helper, so
  `await`ing it raised `TypeError` on the first retried call.

## 0.2.2 — pre-release

- `RecallResult.memory_state` exposes what the memory plane did (`recalled` or
  `empty`) instead of leaving it in `raw`.

## 0.2.1 — pre-release

- Added tested `patch_openai`, `patch_anthropic`, and `auto` helpers.
- Synchronised the official SDK client's internal HTTP transport, URL, and
  authentication headers; changing `base_url` requires an explicit SPM key.
- Made OpenAI `/v1` URL handling idempotent.
- Added optional `[integrations]` dependencies for official OpenAI and
  Anthropic clients.
- PyPI publication is pending legal release approval.

## 0.2.0

- Hosted memory, gateway chat/session, receipts, and offline evidence
  verification surfaces.
