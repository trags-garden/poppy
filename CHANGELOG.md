# Changelog

All notable changes to Poppy are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A `daily_use` telemetry event, for people who turned telemetry on. It records, at most once a day each, that memories were saved and that memories were given back, including through MCP lookups, automatic capture and hooks. It carries two fixed values and never any content. The README lists it with the other events.
- If you have never answered the usage events question, Poppy now tells you once at the start of a Claude Code or Codex session that they are off and how to allow or decline them. They stay off unless you turn them on.
- **Poppy asks before sync uploads anything.** `poppy setup trags` shows your projects and asks which to leave out, before it connects. Without a terminal, pass `--all` or `--leave-out NAME`. Nothing is uploaded until the question is answered, also with a key set by hand or through `POPPY_TRAGS_API_KEY`: run `poppy sync choose`. Machines that already sync keep syncing everything. Going back to an older Poppy loses the list, and that version then uploads every project.
- `poppy sync projects`, `poppy sync leave-out` and `poppy sync include` show and change what syncs. A left-out project stays on this machine in both directions, except that forgetting a memory Trags already has still deletes it there, without sending its text. When you leave a project out, Poppy offers to remove what this machine already synced from Trags, and keeps the copies here. Including the project again puts them back.
- `poppy autocapture model` chooses the model that reads a chat when its app's own tool is missing or fails: a hosted model with your own key, or a local one such as Ollama. It names who will receive the text before you confirm. `poppy setup claude-code`, `cursor` and `codex` offer the same choice when it is needed.
- **Poppy can save memories when a Hermes Agent chat ends, using the model Hermes itself uses.** Run `poppy setup hermes-agent` again to get it. Setup asks first, separately from the other apps, and nothing is sent until you say yes. `auxiliary.poppy_capture` in Hermes' `config.yaml` picks another model for it.
- **Poppy also syncs when a session starts** in Claude Code, Cursor or Codex, so a memory saved on another device can be found without a local change or `poppy sync run`. It runs in the background and follows the same rules: nothing happens without a Trags key or with `auto-sync` off, nothing is uploaded before you chose what to sync, and left-out projects stay out.
- `poppy setup hermes-agent --project NAME` sets a default project for memories from a Hermes profile.
- `poppy autocapture status` shows which app tools were found and the model you chose, and `poppy doctor` warns for each app whose chats cannot be saved.

### Changed

- **Automatic capture sends a chat only to the AI tool you had it with, or to a model you chose yourself.** Before, when that tool was not installed, Poppy sent Cursor, Codex, Gemini and unrecognized chats to Claude Code if `claude` was installed, and checked every new memory for conflicts with `claude` first. Now those chats are not sent or saved until you install the app's tool or run `poppy autocapture model`, and session start tells you so. The consent text now says exactly where conversations go.
- A model setting counts only when both the model and its address are set in Poppy, and a hosted one also needs a key. `OPENAI_BASE_URL` is no longer read, and `OPENAI_API_KEY` is sent only to `api.openai.com`. If you set only `consolidate-model` before, run `poppy autocapture model` to finish the choice. A complete choice now turns capture on without an app tool, once you have given consent.
- `POPPY_CONSOLIDATE=1` no longer turns capture on when there is no tool or model that may read the chat.
- `consolidate-api-key` is stored in the OS keychain, like the Trags key. A key already in `config.json` is moved there. A key belongs to one address and is never sent to another; one saved without an address has to be given again, and `poppy config set consolidate-api-key` now needs `consolidate-base-url` to be set first. Neither can be changed while `POPPY_CONSOLIDATE_BASE_URL` is set, because the variable would win.
- `consolidate-base-url` must be an http or https address without a username or password in it.
- The help text and warnings of `poppy ui --allow-remote` now say that anyone who can reach the port can read every memory, not only edit and delete them.
- `poppy setup cursor` and `poppy setup codex` now ask for capture consent, as `poppy setup claude-code` does.
- When a conflict check on a memory you save has no tool or model it may use, the memory is saved and Poppy says the check was skipped.
- `poppy setup trags` starts the first sync itself.
- Automatic capture applies secret redaction, including your own `poppy redaction` entries, to the chat text before extraction as well as to the memories that come back. The README lists both points.

### Fixed

- **Secrets in memories an agent saves or edits itself are now masked.** Before, only automatic capture did this, so a key or password an agent put in a memory was saved as written, and uploaded with sync on. This covers the MCP tools and the Hermes plugin; run `poppy setup hermes-agent` again to get it there. `poppy remember` still stores what you type, unless you pass the new `--redact`. Memories saved earlier are not changed.
- **The last few messages of a session are no longer lost.** Automatic capture skipped up to three messages that were left when a Claude Code or Cursor session, or a Hermes chat it had already read a part of, ended. This can add one request to the extraction model per session.
- Search now finds a memory by its exact words even when hundreds of expired, older or differently typed memories match them better. Memories that score the same also come back in the same order every time.
- A first sync of more than 120 memories now finishes by itself. Poppy waits when Trags asks it to slow down, instead of stopping until the next saved memory.
- **Disconnecting from Trags, or turning `auto-sync` off, now also stops a sync that is already running.** Before, it finished with the old key and could still upload memories. The command waits until it has stopped, and says so when it could not confirm that.

## [0.4.1] - 2026-11-04

### Fixed

- Repeated keyword-only searches no longer accumulate fallback notices in the daemon's memory.
- The Claude Code plugin's hook launcher now passes a stop signal on to poppy and waits for it, so a hook that Claude Code times out no longer leaves poppy running in the background.
- `poppy doctor` now says when the plugin's launcher has lost its executable bit, instead of reporting that it cannot find poppy.
- `poppy setup claude-code` prints a one-line error instead of a traceback when CLAUDE.md cannot be written.

## [0.4.0] - 2026-11-03

### Changed

- **Engine choice is retired: Poppy now uses one retrieval pipeline.** `poppy engines use` and `poppy config set engine` no longer change anything. Keyword-only search remains the fallback when ML dependencies or models are unavailable. Offline with no downloaded models, Poppy saves and searches with keyword-only search and embeds those memories once models are available. The next call retries the full pipeline without a restart.
- Old `engine` settings are ignored and can stay in your config file.
- Memories written through hooks or the keyword-only fallback get embedded automatically by the daemon once models are available.

### Fixed

- `poppy sync pull` now keeps a memory's creation date in step with the cloud copy.
- MCP edit and forget no longer stall other requests while waiting for another writer.
- Sync now clears expired Trash entries even when an upload hits the memory limit.
- Automatic capture now saves a new memory when the memory it was replacing has disappeared.
- Keyword-only recall now finds matching memories even when higher-ranked matches are excluded by filters.
- The first-use model download notice stays quiet in offline mode and no longer promises a successful download.
- On case-sensitive filesystems such as most Linux setups, Poppy now recognises an already downloaded embedding model, so it no longer reports a first-run download on every command.
- `poppy migrate-engine` now repairs old text enrichment and embeds the same text a fresh write does.
- JSON lists that aren't conversations keep their text searchable, including after automatic backfill.
- Retrieval models load on first use, keeping startup and storage-only commands independent of the model cache.
- Automatic backfill retries unavailable models quietly and continues past individual memories that cannot be embedded.
- Setup's unresolved `poppy` path warning now mentions hooks only for Claude Code, Cursor and Codex.
- `poppy doctor` now warns when Codex has not captured since its hooks changed and asks you to re-trust the hooks.
- Windows setup now writes hook commands that preserve executable paths in Git Bash, including paths without spaces.
- Claude Code setup no longer adds a duplicate Poppy hook when a mixed group already runs it with the current matcher.
- Claude Code setup now removes Poppy-owned groups left on a former default matcher. Custom matchers are kept.
- Goose setup now keeps the executable shim path instead of resolving its symlink, matching other clients and surviving upgrades.
- Setup no longer rewrites hooks for unrelated executables such as `poppy-2fa`; versioned names such as `poppy-0.3.3` remain recognised.
- A new device no longer uploads every memory it just pulled on its first `poppy sync push`. Rows created or edited locally are still sent.
- `poppy sync pull` now names the memories whose remote version it discarded because the local copy, an edit or a deletion, is newer.
- `poppy remember --help` no longer claims `--project` is detected from the working directory. Without the flag, the memory is stored with no project.

## [0.3.7] - 2026-11-02

### Added

- `poppy setup claude-code`, `poppy setup cursor` and `poppy setup codex` now accept `--remove` to remove Poppy's MCP entry, hooks and managed primer before uninstalling the CLI. The README documents the full uninstall order.

### Changed

- The README now lists every MCP tool, states that `remember`, `forget` and `edit` are not gated by capture consent, and documents the remaining user-facing environment variables.
- Capture and duplicate checks that run through `claude -p` now use the `haiku` model instead of your interactive default model, and no longer load your Claude Code settings, `CLAUDE.md`, auto-memory, skills, MCP servers or hooks.

### Fixed

- `poppy setup trags` now shows how long a pairing code is valid, offers a fresh code after expiry in a terminal, and distinguishes expired codes from codes that were not recognized or were already used.
- Setup now preserves symlinked instruction and Goose and Hermes config files, refuses broken links before making changes, and keeps links when removing an empty managed block. Saving Poppy's own config also preserves its symlink.
- Codex capture now sends large transcript windows over stdin, disables Poppy's MCP server, and avoids saving extra session files when Codex supports it.
- Malformed Poppy configuration now stops commands with a clear error and repair advice instead of a traceback. `poppy doctor` reports the config failure and skips the remaining checks.
- Auto-capture no longer remains marked inactive after upgrading because of a failure streak recorded by an older Poppy version.

## [0.3.6] - 2026-10-25

### Added

- The package now installs a `poppy-memory` console script alongside `poppy`, and Poppy is listed in the MCP Registry as `ai.trags/poppy` (stdio, run with `uvx poppy-memory serve`).

### Changed

- `poppy setup trags` now suggests `poppy sync run` (pull, then push) after linking.
- The daemon now logs which step failed and the exception type when inference fails, never the error text or request content.

### Fixed

- `poppy daemon install` now keeps the `POPPY_DIR` and `POPPY_DAEMON_PORT` overrides set at install time in the launchd and systemd service, so the service uses the same store and port as your shell.
- Client setup now pins `POPPY_DIR` in each client's MCP registration when it is set, and on macOS and Linux in the installed hook commands, so a custom store location is used by every client.
- `trags-api-url` now accepts `https://` for any host and `http://` only for loopback, and refuses anything else before saving it.
- Superseding a memory is now atomic. The new memory is embedded before anything is deleted, and archive and insert happen in one transaction, so a failed embed or write leaves the old memory live.
- Keyword search errors are no longer reported as no results. Only an empty match set means no results; database errors are raised, and a row with an unreadable timestamp is skipped.
- Probing a missing store no longer creates an empty file.
- MCP recall no longer applies the semantic score floor to keyword-only engine scores.

## [0.3.5] - 2026-10-25

### Added

- Poppy ships a Claude Code plugin and a marketplace in this repository. `claude plugin marketplace add trags-garden/poppy` and `claude plugin install poppy@trags-garden` give Claude Code the MCP server, the capture hooks and the memory primer without `poppy setup claude-code`. With the plugin installed, `poppy setup claude-code` adds no MCP server or hooks, and adds the CLAUDE.md block only when `--claude-md` is passed. `poppy doctor` accepts the plugin, fails when the plugin cannot find `poppy`, and warns when setup's entries are also present.

### Removed

- The `poppy build mcpb` command and the `.mcpb` bundle source were removed. The bundle was never published. Claude Desktop users run `poppy setup claude-desktop`.

### Changed

- The MCP `remember` tool now rejects an unknown `memory_type` instead of storing it as `fact`.
- The MCP `consolidate` tool now rejects a blank summary or a blank item before storing anything, so a bad entry no longer leaves a partial write.
- MCP tool failures (an invalid `ttl` or `since`, an unknown `supersedes` or `edit` ID) are now returned as tool errors instead of success text that starts with `Error:`. Error text names the MCP parameters, such as `ttl` and `expires_at`, instead of CLI flags.
- The capture journal no longer stores content previews; counts and types remain. It is written atomically with mode 0600, and `poppy forget` removes previews left by older versions.

### Fixed

- `poppy remember` and the MCP `remember` tool now reject empty or whitespace-only content. The CLI exits non-zero.
- Memory text and types are flattened to one line in session context, prompt and file hooks and the MCP `context` tool, so a stored or synced memory can no longer break out of its bullet or add a heading.
- MCP `recall_full` now lists the IDs it could not find.
- MCP `context` for a project with no memories now names that project instead of saying no memories are stored.
- The MCP server now reports Poppy's version in `serverInfo.version` instead of the MCP SDK's.
- `poppy doctor` now fails when the embedding models cannot load from the local cache, with the same fix that `remember` and `recall` print, instead of reporting the engine as OK. The check never downloads models.
- `poppy doctor` and `poppy encrypt repair` now check that an encrypted store can actually be read instead of trusting its marker, so a corrupt store is reported.
- `poppy encrypt status --deep` with a wrong key still shows encryption as on and reports the key or corruption problem in the warning line.

## [0.3.4] - 2026-10-21

### Fixed

- Automatic capture through Codex now works in folders that are not git repositories and runs with a read-only sandbox.
- Setup no longer changes another file's permissions when a backup is replaced by a symlink while setup runs.
- `poppy forget` now reports unknown memory IDs as errors, matching `poppy edit`.
- `poppy sync run` now suggests `poppy setup trags` before manual API-key configuration when unpaired.
- Setup now writes hooks with the full path to `poppy`, like the MCP entry, so they work when `poppy` is not on the agent's PATH. Re-running setup replaces older hook entries, and `poppy doctor` fails when a hook's command cannot be found. Codex asks once to approve the rewritten hooks after setup is re-run.
- `poppy doctor` now reports the running executable and warns when shell commands would use a different Poppy install on PATH.
- Concurrent settings changes no longer overwrite each other or erase a telemetry consent answer.
- Automatic capture now cleans up old unused lock files and waits for an active capture at session end so the final turns are saved.
- Automatic sync now starts correctly from Claude Desktop bundles and logs worker startup failures.
- Sync now reports unexpected server response shapes as a clear error instead of a traceback.
- Sync now sends later deletions after an unreadable successful upload reply and shows unreadable pull replies in `poppy sync status`.

### Changed

- Removed the unused `obsidian-vault` setting; existing config files still load.
- Sync and `poppy setup trags` now default to `https://api.trags.ai` instead of
  `https://trags.ai`. An install that already synced with `https://trags.ai`
  without setting `trags-api-url` keeps using it: the first run after upgrading
  writes `https://trags.ai` into `config.json`, so nothing is uploaded again and
  no sync history is lost. An explicitly set `trags-api-url` is never changed.
  Downgrading to an older Poppy after syncing with `https://api.trags.ai` by
  default sends sync back to `https://trags.ai`, which it treats as a new server.

## [0.3.3] - 2026-10-07

### Changed

- PyPI now lists Trags as the package author.

### Removed

- The Hermes plugin no longer runs `poppy consolidate` when a session ends or
  before Hermes compresses context. Poppy has no `consolidate` command, so the
  call always failed silently and never stored anything. The plugin's
  `plugin.yaml` no longer lists those two hooks. Rerun
  `poppy setup hermes-agent` to update an installed plugin. Memories still
  reach Poppy through the plugin's tools and mirrored `MEMORY.md` / `USER.md`
  writes.

### Fixed

- `poppy doctor` no longer crashes on a corrupt capture lock file.
- A capture lock file synced from another machine no longer makes
  `poppy doctor` send a console interrupt on Windows.
- On Linux, daemon start timeouts now point to the systemd journal instead of
  a log file that does not receive systemd output.
- Automatic sync no longer leaves a write waiting for the next trigger when it lands just as the previous sync finishes.
- The Hermes plugin no longer drops memories and searches whose text starts with a dash.
- Sync pull no longer turns a stored confidence of 0.0 into 1.0.
- A deletion the sync server refuses no longer retries on every sync. It leaves
  Trash after seven days, and the memory does not come back on a later sync.
- Trash no longer waits on a sync server you have stopped using.
- `poppy build mcpb` outside a source checkout now says it needs one and points
  to `poppy setup claude-desktop`, instead of crashing or suggesting npm tooling.
- Claude Desktop bundles no longer install development dependencies on startup.
- Claude Desktop bundles now exclude cached Python bytecode from the server shim.
- Claude Desktop bundles now list Trags as the author.
- The dashboard's restore and supersede actions now refuse requests that are
  not sent as `application/json` (HTTP 415), so a page on another site can no
  longer trigger them from your browser without a CORS preflight. The
  dashboard itself already sends JSON and is unaffected.
- The README telemetry table no longer says automatic capture sends
  `memory_write`. The row now lists the paths that do send it (`poppy
  remember` and the MCP `remember` and `consolidate` tools) and the ones that
  do not (automatic capture, imports, and memories edited or superseded in
  `poppy ui`), and says the `ui` and importer `source` values appear only
  when the MCP server's `--source` setting or the connecting client's own
  name is one of them.
- Expected sync, setup, telemetry, daemon, and consolidation failures now use
  the CLI's clean error handler instead of escaping as Python tracebacks.
- Sync reports invalid JSON responses cleanly. An unreadable write response
  leaves the row pending for retry, says how many rows this run sent, and warns
  that the write may have completed. Three unreadable replies in a row stop the
  push, as three network failures do. An unreadable page while pulling stops the
  sync before anything is pushed, exits non-zero, and auto-sync retries later.
- `poppy setup trags` reports malformed setup and authorization replies as
  errors instead of Python tracebacks, and refuses a poll interval that is not
  a number above 0 and at most 60 seconds.
- `poppy setup --daemon` now keeps the daemon token private in more cases.
  New configs are written through an unpredictable temporary file, and a
  backup slot that is a symlink is refused, so a planted symlink can no longer
  redirect either write onto another file. A config owned by another user is
  refused even when its mode is already 0600. On macOS, every new file that
  receives the token (the config, its backups, the copy taken before a
  symlinked config is rewritten) is created in a private folder that holds no
  access control list, so it never inherits one that would let another user
  open it before the token is written. An access control list on an existing
  file is removed before the token is written, and setup refuses if it cannot
  remove one. A volume that cannot hold access control lists (FAT, exFAT) no
  longer stops setup.
- A file or symlink that appears at a free backup slot, at the copy taken
  before a symlinked config is rewritten, or at a config that did not exist
  yet, while setup is writing it, is no longer replaced: setup refuses and
  names it. A symlink already at that copy's name is refused too. Existing
  configs and a reused backup slot are still replaced by rename, which never
  writes through a link.
- A symlinked config is still rewritten in place, so another user's program
  that already had it open can still read it. When the file was readable by
  others before, setup now says so instead of only reporting it as owner-only.
  The same goes for older backups whose permissions setup narrows.
- A backup Poppy cannot read is no longer described as holding a daemon token;
  the warning now says it could not be checked, and only mentions other users
  when its permissions or an access control list let them in.

## [0.3.2] - 2026-10-05

### Added

- `poppy restore MEMORY_ID` brings a forgotten memory back from Trash. Trash
  keeps it for at least 7 days; a memory whose own expiry has passed is not
  restored. `poppy forget` now prints the command to undo it when the memory's
  own expiry has not passed.

### Changed

- `poppy list` and `poppy recall` now show each memory's id at the end of its
  metadata line, and `poppy remember` prints the new memory's id, so you can
  pass it to `poppy edit`, `poppy forget` or `poppy remember --supersedes`
  without `--json`. `--json` output is unchanged. Memories the Hermes
  integration recalls into context now carry their ids too.
- The README now documents `poppy daemon`: a command-table row and a section
  on what the shared MCP daemon is, how `poppy setup --daemon` uses it, its
  subcommands, and the files it keeps.
- `seed` relevance scores now rise with relevance (each is one minus its old
  value), so scores shown by `poppy recall --json`, MCP recall and the dashboard
  change value on `seed`. A positive `recall_min_score` set while using `seed`
  should be revisited.

### Removed

- The `[llm]` install extra and its unused `anthropic` SDK dependency. Nothing
  used the SDK. `pip install 'poppy-memory[llm]'` now installs plain Poppy with
  a pip warning that the extra is not provided.

### Fixed

- `poppy setup claude-code` now registers memory tools inside `CLAUDE_CONFIG_DIR`
  when it is set, including when the folder is named `.claude`. `poppy doctor`
  checks the same file. If you set it to such a folder before, re-run
  `poppy setup claude-code`; the old entry in the `.claude.json` beside that
  folder is no longer read and can be removed.
- Memory write telemetry now reports the source only when it is a name Poppy
  knows (such as `manual` or `claude-code`), and `other` for any unknown client
  name. The memory itself still keeps the original source, locally and in sync.
- Automatic memory capture no longer lets a second capture start for the same
  session while a long one is still running, so large batches and slow model
  endpoints no longer cause overlapping captures. The capture lock is now held
  by the operating system and is released as soon as a capture finishes or its
  process exits. A capture started by an older version is still respected
  while you upgrade. `poppy doctor` reports captures in flight and no longer
  warns about stale locks. HTTP fallback calls now also stop at a total
  deadline and close their connection when they time out, and a response that
  arrives just as the deadline passes is no longer reported as a timeout.
- An oversized `--ttl` or `--since` duration is now reported as an invalid value
  instead of a traceback.
- `poppy setup hermes-agent` no longer hangs when Hermes' `config.yaml` has a
  long `memory:` block without a `provider:` key.
- MCP recall on the `seed` engine now lists the best match first.
- Opening the local dashboard no longer discards old Trash entries whose
  deletion is still waiting to reach the cloud when the OS keychain cannot be
  read or the sync key has been removed. This keeps a later sync from bringing
  forgotten memories back. With sync configured, the dashboard clears entries
  older than seven days only when every cloud destination known to hold the
  memory has acknowledged the deletion, and leaves the rest to sync. Without a
  resolvable sync key, entries with no known cloud destination still age out
  after seven days.
- Compaction and session-end debug logs now respect capture consent and the
  per-project off switch. Compaction entries store only metadata, never summary
  text. Old summary text is removed from `~/.poppy/postcompact-debug.log` the
  next time a compaction is logged with capture on. With capture off, the file
  is left untouched and can be deleted.
- `poppy serve` no longer drops the connection when an MCP client sends a
  request before the handshake. Some clients open with a discovery probe, which
  the daemon has no session for yet; that probe is now answered with a
  "method not found" error instead of taking the connection down, a `ping` sent
  that early is answered on the spot, a notification or stray reply that early
  is dropped rather than forwarded, and the client's `initialize` goes through
  as usual.
- `poppy stats` and the dashboard's memory total no longer count memories whose
  TTL has already run out. Those memories are hidden from `poppy list` and from
  the dashboard list the moment they expire, but the total kept counting them
  until the next purge removed them, so the number on screen was larger than the
  list beneath it. The expired memories themselves are untouched: they are still
  on disk, still shown by `poppy list --include-expired`, and still removed by
  `poppy expire --yes`.
- Opening a store from several processes at the same moment no longer fails with
  "database is locked" or "duplicate column name". The first open after an
  upgrade is where it showed: that open applies the pending schema changes, so
  the CLI, the MCP server, the daemon and the dashboard starting together could
  collide on them. Openers of a store that still needs its upgrade now take the
  store's write lock, so they run one at a time, and an open that fails that way
  is retried once. A store that is already up to date opens as before, without
  taking the lock, so ordinary commands and hooks never wait on a writer. The
  store itself was never damaged by these failures.

## [0.3.1] - 2026-09-22

### Changed

- `poppy sync push|pull|run --dry-run` no longer refuses to run on a store that
  has not been upgraded yet. Opening a store always applies its pending one-time
  upgrades, as every other command already did, so a dry run now previews the
  sync instead of stopping. It still sends nothing and receives nothing.
- Anonymous usage telemetry is off until you turn it on. Poppy asks once, on
  the first run in a terminal, and the default is no; `poppy telemetry on|off`
  answers it too. Nothing is sent, and the daily PyPI update check does not
  run either, while the question is unanswered, so a fresh install makes no
  network request until you say yes. The question is only asked when someone
  can answer it: hooks, the MCP server, daemon commands, detached workers,
  `--json` output, `--help`, any piped or redirected run, and any terminal
  driven by a coding agent or a CI runner are never interrupted by it.
  `poppy telemetry status` reports "not answered yet" separately from a choice
  you made.
- Removed experimental local ONNX model-file overrides. Bloom always uses its
  pinned models, including cached models when offline.
- The local web UI now runs the same design system as the trags.ai dashboard
  (the anthotype: one chlorophyll pigment on a warm cream sheet). Palette,
  type scale, topbar, facet rail, list rows, cards, buttons and empty states
  are the hosted dashboard's, and the small-type tier lifts to an 11px floor
  on a phone. Poppy keeps its own name and mark in the masthead.
- The facet rail is reachable on a phone: a Filters sheet opens it, and
  picking a memory opens the detail over the list with a way back.
- The chrome link now points at trags.ai instead of the source repository.
- A conversation transcript is now stored as one memory. Earlier versions also
  derived a separate copy of each speaker's turns, and nothing derives those any
  more. A store that ingested multi-speaker transcripts under 0.3.0 or earlier
  may still hold those copies. They are ordinary memories now, listed,
  searchable and synced like any other, so they are uploaded on the next sync
  if you have Trags sync on. `poppy forget <id>` removes any you do not want.

### Fixed

- Removed em dashes from user-facing CLI, dashboard, setup prompt, and MCP
  copy. `poppy doctor` status lines now read `label: OK, detail` where they
  used a dash.
- The OpenAI-compatible backend works on a default install. It called the
  endpoint through an SDK that Poppy does not depend on, so configuring a model
  and an API key produced empty consolidation and conflict results behind one
  generic log line. It now uses the HTTP client Poppy already ships, and names
  what actually went wrong (connection refused, authentication failed, rate
  limited, an unreadable response) in the worker log and in `poppy doctor`,
  never writing the credential to either. A host CLI and this fallback now
  share one time budget per call rather than taking one each, keeping a capture
  pass inside its lock. Short conflict checks still leave extraction-backend
  health unchanged. In `poppy doctor` a single failed call reads as
  information and only a run of them warns, matching how a host CLI is
  reported.
- Hardened that same path against a hostile or broken endpoint. Requests do not
  follow redirects, so the key is never replayed to a host the endpoint names.
  A model server on this machine bypasses any proxy set in the environment,
  which would otherwise be handed the key; a plaintext endpoint anywhere else
  warns that the key crosses the network in clear text. An answer that quotes
  the configured key back is discarded whole, rather than edited, so neither
  the credential nor a rewritten version of your own words can be stored. The
  response is read under a wall-clock deadline and an 8MB cap, and connecting
  gets a short cap of its own, so a server that stalls, drips bytes or never
  stops cannot outlast the capture lock or fill memory. A malformed endpoint
  URL, and model output with a number where text belongs, are now reported
  instead of ending the capture pass with a traceback.
- Conflict detection now reaches a backend and keeps the answer it gets back, so
  `remember --check-conflicts` reports real candidates and auto-supersede
  replaces a contradicted memory instead of quietly storing both. It picks a
  coding-agent CLI from PATH when there is no session transcript to name one,
  and no longer discards every verdict while parsing the response. A verdict
  gets a short timeout of its own, so a slow or wedged CLI cannot hold up a
  background capture pass, and a verdict that runs out of time is logged without
  counting against the backend, so a slow CLI cannot make a working install
  report itself as inactive.
- A client config that receives the loopback daemon's token now ends up readable
  only by its owner (mode 0600), even when it was group- or world-readable
  before, so no other user on the machine can read the token and talk to the
  memory daemon. Symlinked dotfiles configs and rotated backups are covered too.
  Setup also narrows backups left behind by earlier versions, which copied the
  config's own permissions and so can still hold a working token in a readable
  file. Setup reports each change it makes, and refuses to write the token at
  all to a file whose permissions it cannot narrow. Configs that carry no token
  keep the permissions you gave them.
- `poppy setup` now refuses unparseable or structurally invalid client configs
  before changing files or starting the daemon, preserving Claude Code settings
  instead of silently replacing user permissions, environment, model and hooks
  with Poppy's hooks.
  Cursor's existing hooks backup and replacement behavior is preserved for
  malformed JSON; non-UTF-8 configs are refused without changes.
- `poppy telemetry off` now also disables the daily PyPI update check in
  `poppy doctor`, honoring the persistent telemetry opt-out.
- A hand-edited `"telemetry_enabled": "false"` or `"off"` in `config.json` no
  longer reads as an opt-in. Only a real JSON boolean counts as an answer now;
  anything else leaves the question unanswered, which is off.
- Trags API keys stay in config.json as a fallback unless an OS keychain write
  can be read back in the same session, preventing background jobs from losing
  access to their configured key. `poppy doctor` now reports the key source, and
  both doctor and `poppy sync status` explain unreadable keychains and how to
  configure access for background jobs. A plaintext key in config.json now takes
  priority over the keychain because it is only there when the keychain could
  not be verified.
- `poppy encrypt enable` now reads the new encryption key back from the OS
  keychain before it touches the store, and refuses with a clear message when
  the key cannot be verified. A session that is allowed to write to the
  keychain but not read from it (a background launchd or cron job) can no
  longer create an encrypted store whose key it cannot resolve.
- `poppy encrypt` now checks that the OS keychain really works in this session
  by writing and reading a throwaway entry, so a locked login keychain (ssh,
  launchd, background jobs) makes `encrypt enable` stop with one line pointing
  at `POPPY_DB_KEY` instead of a raw keychain error code. `encrypt status` no
  longer calls such a keychain available: it reports it as present but unusable
  in this session, which is a different thing from no keychain at all. The check
  is skipped when `POPPY_DB_KEY` is set, so `encrypt status` and `poppy doctor`
  still reach no credential store at all on a headless or CI machine.
  `encrypt disable` with no key now prints the same "no usable key was found"
  line as recall and remember, and names the keychain error when there was one,
  so a merely locked keychain is not mistaken for a store encrypted on another
  machine. The wrong-key error states the store path and the reason only once.
- `poppy doctor` now warns when the Trags API key sits in plaintext in
  config.json, names the reason the keychain was not used and reports the
  file's real permissions, pointing at `chmod 600` when it is readable beyond
  the owner. The warning fires even with `POPPY_TRAGS_API_KEY` set, because the
  environment decides which key is used, not whether one sits on disk, so an
  upgrade that quietly fell back to the file no longer goes unnoticed.
- When the Trags key falls back to plaintext config.json, `poppy config set
  trags-api-key` now names the step that actually failed (no backend, a
  rejected write, or a write that could not be read back), `poppy doctor`
  explains the same fallback the same way, and both print the real config file
  path instead of a literal `~/.poppy/config.json`.
- `poppy config set trags-api-key ""` no longer reports a clean clear when the
  OS keychain refuses the delete. Poppy now checks whether the entry survived
  the delete and says the key is still active, naming the keychain item to
  remove.
- `poppy sync push|pull|run` now records a rejected API key the way the
  auto-sync worker does, so `poppy sync status` shows a `last error:` line
  naming the 401 instead of looking healthy. A push with nothing new to send
  also makes one cheap authenticated request, so a revoked key or a deleted
  account is reported rather than counted as a clean sync. A transient failure
  of that check (a 5xx, an offline laptop) is recorded on its own and cleared by
  the next healthy sync instead of wedging every later push, and a full
  `sync run` reuses the pull's request rather than making a second one.
- `poppy sync` no longer re-applies a deletion it already holds. A tombstone
  this device pushed comes back on the next pull, and re-recording it made every
  later `poppy sync run` report a tombstone applied on a store that had already
  converged. A deletion carrying something the store has not seen, such as a
  corrected body or a different supersede target, still applies, and `--dry-run`
  now reports the same outcome as the real run.
- Deletions travel only for memories the remote is known to hold. Per-ID,
  per-remote provenance is recorded on successful uploads and live pulls, with
  a one-time upgrade backfill treating every existing memory and tombstone as
  known to each remote in sync state, preserving the old deletion behavior.
  Unreadable sync state stops migration until repaired; absent state means no
  remotes and an empty backfill. Legacy deletions re-send once, without trusting
  old watermarks as acknowledgements. Unrelated uploads cannot
  unlock a deletion; sent marks retry failures without changing the live-upload
  watermark, and pulled deletions are not re-announced. Dry runs include IDs
  their pull would discover. Deletions carry the full snapshot, including local
  edits, for Trash restore elsewhere. Residuals: an upload whose response was
  lost stays unknown until a pull sees the row (incremental pull cannot see it
  below the pull cursor). A deletion carries the local snapshot, including
  edits never pushed. Pre-upgrade memories are treated as known, so the guarantee
  applies in full only to memories created after upgrade or in stores that had
  no remote at upgrade.
- A memory whose `updated_at` is in the future (a skewed clock, a bad import) no
  longer stops `poppy sync` from pushing anything else. The push watermark now
  stays on writes that have already happened, so later memories, edits and
  restores still reach the cloud. A watermark an earlier client already moved
  into the future cannot be recognised once the clock passes it, so the first
  push after this upgrade re-sends the whole store once per remote and recovers
  anything that was skipped. Every upload is an idempotent update the server's
  freshness gate settles, and later pushes are incremental again.
- A sync against an unreachable Trags host now prints one offline line and exits
  non-zero instead of dumping an httpx traceback. The line names the host and
  what that run had already done before it stopped answering, so a sync that
  applied pulled changes or sent part of its backlog is never reported as
  "nothing happened"; a lost response is reported as an unknown outcome rather
  than guessed either way. Watermarks stay frozen so every pending row retries,
  a dead host stops the push after three failed rows rather than working through
  the whole backlog, an offline `--dry-run` exits non-zero with the same
  explanation instead of a bare error counter, and the auto-sync worker still
  retries with backoff and keeps its pending flag when the pull is the only
  thing a cycle had to do.
- Auto-capture no longer sends a conversation to a configured remote model when
  the local host CLI already answered that there was nothing worth keeping. An
  empty array from the local extractor now ends the run, so the paid backend
  stays reserved for the case where the local CLI could not answer at all: no
  CLI on PATH, a crash or timeout, or output that is not a usable array.
- A host CLI that is installed but broken (for example a `claude` that is on
  PATH but logged out) no longer reports as healthy. After three failed
  extractions in a row from the same backend the session banner turns INACTIVE
  and names it, and `poppy doctor` warns on the `auto-capture` line with the
  last error from the CLI, with any credential in it masked. Each backend is
  counted separately, so two broken CLIs used in turn cannot hide each other,
  and the next successful capture through a backend clears its warning.
- Editing or re-ingesting a memory on the `bloom` engine no longer leaves the
  old text behind in the search index, where it stayed findable after the
  memory itself had been rewritten or redacted.
- The README now documents that an existing `consolidate-enabled true` setting
  from an earlier version counts as recorded consent, and that
  `POPPY_CONSOLIDATE=1` bypasses the consent check entirely.
- The 0.3.0 Upgrading section now says to upgrade every device on an account
  in the same sitting with auto-sync off, to back up `~/.poppy` first, and to
  never run an older Poppy against a store 0.3.0 has already opened.
- `poppy sync status` on an unconfigured store now offers `poppy setup trags`
  first, and the `poppy setup trags` success line prints the config file it
  actually wrote, which matters when `POPPY_DIR` moves the store.
- `poppy encrypt repair` now escapes the store path in the read-only plaintext
  check it runs before deleting a key. A `?` or `#` in the data directory could
  make a corrupt store pass that check (and leave a stray empty database next to
  it), and a `%` could make a healthy store fail it.
- `sync_state.json` and `analytics.json` are now written atomically (temp file,
  fsync, rename) and created owner-only. A crash, kill or full disk mid-save
  used to leave a truncated file that loaded as empty state, silently resetting
  every remote's sync watermarks and the telemetry device id.
- The local web UI's content-security-policy no longer allows `unsafe-inline`
  for scripts or styles. The one inline style it used has moved into a CSS
  class.

### Upgrading

The first `poppy sync` after this upgrade may re-send every memory once per
configured remote while the push watermark recovers; the server keeps the
newest version of each memory, so nothing is overwritten and nothing is
duplicated. Devices that share a Trags account should be upgraded together,
as the 0.3.0 Upgrading note says.

## [0.3.0] - 2026-09-12

### Changed

- **Poppy now ships two engines: `bloom` and `seed`.** `bloom` is the hybrid
  retrieval engine: FTS5 + bge-small embeddings + RRF into a cross-encoder
  rerank, with per-speaker content expansion. `seed` is the FTS5-only floor
  and automatic fallback. Picking a retrieval engine used to mean choosing among
  four; there is now one ML engine and one floor.
- `bloom` runs on local ONNX models, so the default engine works on a plain
  `pip install poppy-memory` with no extra selected. The default engine's
  dependencies can no longer be missing on a fresh install; the first semantic
  query still performs a one-time model download.
- The engine formerly named `petal` **is** the new `bloom`: same architecture,
  same models, same `model_id`. A config that says `petal` keeps working
  silently, and a store indexed by `petal` needs no re-embedding.

### Removed

- The torch-backed `bloom` and `sprout` engines, and with them the `[torch]`
  install extra and its `ml` alias. `sentence-transformers` and torch are no
  longer dependencies of poppy-memory in any configuration. These engines live
  on in a separate experiments repository; if a future evaluation shows the
  torch stack materially better, it can come back with published results
  behind it.

### Fixed

- Restoring a deleted memory from the dashboard now reaches the cloud. The
  restored row kept its original `updated_at`, which sits below sync's push
  watermark, so the cloud row stayed deleted and the next pull deleted the
  memory again locally.
- Deleting a memory with a TTL and restoring it keeps its expiry. The tombstone
  table never stored `expires_at`, so a restored memory came back permanent and
  pushed a null expiry to the cloud. A memory whose TTL ran out while it was
  deleted is no longer brought back at all: the dashboard reports that it
  expired, rather than resurrecting data that was scheduled to disappear. Its
  tombstone is left to age out of the restore window on its own, so nothing is
  destroyed by the attempt.

### Security

- The daemon's MCP endpoint now requires a bearer token however the daemon is
  started. `poppy daemon run`/`daemon start` previously served `/mcp` (every MCP
  tool, including `forget`) and `/status` (which exposed the store path) with no
  authentication unless a token had been created by `setup <client> --daemon`,
  leaving them open to any local process. The daemon now mints a token on start,
  and an existing token is never overwritten by a transient `POPPY_DAEMON_TOKEN`.
- Forgetting, deleting, or editing the text of a multi-speaker memory now
  removes the per-speaker copies the default engine derives from it, including
  any it adopted from an older version. An edit that only changes metadata, such
  as the project, keeps them. Those copies duplicate
  the memory's text, and previously survived a redaction: the "forgotten" text
  stayed recallable, and synced to the cloud as live rows of its own. They are
  now identified by a marker the engine writes when it creates them, so the
  removal is reliable whatever the memory's id looks like, and a real memory
  whose id merely resembles one is never hidden or deleted. Existing stores are
  upgraded on first open, and how much is done to each copy depends on how
  certain it is: one whose text still matches its memory is simply marked, one
  whose text has drifted is marked but left untouched otherwise, and one whose
  memory is gone is not touched at all. `poppy doctor` reports the last two so
  they can be repaired deliberately rather than on a guess. A store that has only
  ever used the fallback engine is left alone entirely, since nothing in it ever
  made a copy. Marked copies are local to each
  device and stay out of sync in both directions, so nothing arriving from the
  cloud can turn one back into an ordinary memory or delete one this device
  still needs, and a deletion sends the cloud a removal that carries no memory
  text at all.
- A memory whose id happens to match one the engine would derive keeps that id
  and is left alone: it is not overwritten, hidden, deleted or synced as a copy.
  Ids Poppy mints cannot collide that way, so this only arises for ids supplied
  through the web API, an importer or a research harness. The one consequence is
  that if this device already derives a copy at an id, a cloud memory arriving
  later under the same id is not pulled down here; the local copy keeps the id.
- Per-speaker copies that an older Poppy had uploaded are cleaned out of the
  cloud on the first sync after upgrading: each is announced once as deleted,
  carrying no memory text, and retried until the server accepts it. Copies
  created from this release on are purely local, so nothing is ever sent for
  them. This clean-up is best effort. The deletion carries the copy's original
  timestamp, which is what stops it from overwriting a newer memory another
  device wrote at the same id, and the side effect is that a device which has
  already synced past that point will not see it. Removing such copies for good
  across every device is done from the server side.
- A store shared with an older Poppy (for example a 0.2.4 install beside this
  one, both using `~/.poppy`) can end up holding per-speaker copies this version
  has not marked. Those are listed and synced like ordinary memories and a
  redaction will not reach them. `poppy doctor` reports how many there are; the
  fix is to use one Poppy version against a store.
- A deletion pulled from another device is dated from when it happened there,
  not from when this device received it, and a deletion carrying the same
  timestamp as the local memory now applies, matching the server's rule. The
  seven-day Trash window is therefore measured from the deletion itself, so a
  device that was offline longer than that sees such deletions age out on its
  next sync rather than gaining a fresh window.
- Deleted memories now stay in Trash until sync confirms the deletion reached
  the cloud, so a device that is offline or has a rejected API key keeps them
  past the seven-day window rather than dropping a deletion that never
  propagated. A store with no cloud account configured is unaffected: nothing is
  waiting on those deletions, so they age out on the window as before.

### Upgrading

- **If you sync across more than one device on the same Trags account:**
  upgrade all of them in the same sitting, with auto-sync off until every
  device is on 0.3.0. Back up `~/.poppy` before you start. Do not run an
  older Poppy against a store this version has opened, since old versions do
  not use the per-speaker markers, deletion timestamps, or key storage this
  release relies on. The cross-device clean-up of old per-speaker copies
  described above is best effort and finishes server-side.
- **If your engine was `petal` or `seed`:** nothing to do. Your stored vectors
  are unchanged.
- **If your memories were embedded by the torch `bloom` (including via the
  `best` or `speaker_closet` aliases) or by `sprout`:** the name now resolves to
  the ONNX `bloom` (with a one-line notice for `sprout`). Those memories were
  embedded by a different bi-encoder, so they stay searchable by keyword but sit
  out the vector channel until you re-embed them:

  ```
  poppy migrate-engine
  ```

  `poppy doctor` reports how many memories are waiting. Nothing is deleted and
  no memory becomes unreachable in the meantime.

## [0.2.4] - 2026-07-23

### Added

- `poppy setup cursor` now installs native global Cursor hooks plus a Cursor
  transcript adapter for cadence capture, pre-compaction flushes, and a real
  session-end backstop. `poppy doctor` checks hook validity and Cursor capture
  liveness, including the server-side account flag when installed hooks stay silent.
- `poppy setup codex` now installs merge-safe Codex hooks and a rollout
  transcript adapter for cadence-only zero-touch capture. Setup and
  `poppy doctor` explain Codex's one-time interactive hook trust gate.
- Custom automatic-capture redaction with `poppy redaction add`, `remove`, and
  `list`. Exact literals and the current values of named environment variables
  are masked in place alongside the six built-in secret pattern families.

### Changed

- The Trags API key is now stored in the OS keychain on a standard install, not
  only when the `encryption` extra is present. `keyring` moved from the
  `encryption` extra into the base dependencies, so sync-only installs keep the
  key in the OS credential store instead of a plaintext `config.json`. Headless
  hosts with no usable keychain backend still fall back to `config.json` (0600),
  and `POPPY_TRAGS_API_KEY` still overrides both.
- Configuration keys are now driven by a single internal registry. Invalid
  `poppy config set` values are rejected with a clean error before anything is
  written, instead of a traceback, and `telemetry` now appears in the valid
  settings listing.

### Fixed

- `poppy setup claude-desktop` now resolves the config file at
  `$XDG_CONFIG_HOME/Claude/claude_desktop_config.json` (default
  `~/.config/Claude/`) on Linux, matching the first-party apt build of Claude
  Desktop. Previously it fell back to the macOS path on every non-Windows
  platform, which pointed at a location the Linux app never reads.
- Human-facing CLI commands now report when an unavailable configured retrieval
  engine falls back to another engine, throttled to once per day, while hooks,
  MCP serving, and the daemon remain quiet. Torch engine dependency checks now
  perform a real import and include the underlying import failure in diagnostics.

## [0.2.3] - 2026-07-18

### Added

- Poppy can now run as a single shared background daemon, so many concurrent
  editor and CLI sessions reuse one resident set of retrieval models instead of
  each loading its own. `poppy serve` gains `--transport http` and
  `--transport streamable-http` (the default stays `stdio` and is byte-for-byte
  unchanged), listening on `127.0.0.1:7679` with optional bearer-token
  authentication. A `poppy daemon` command group (`run`, `start`, `stop`,
  `restart`, `status`, `install`, `uninstall`) installs and controls the daemon
  as a launchd user agent on macOS or a systemd user unit on Linux; installing
  and starting are idempotent, so re-running setup is safe. An authenticated
  `/status` endpoint reports version, uptime, the active engine, and model
  residency. `poppy setup <client> --daemon` points a client at the daemon and
  mints a `0600` token, supported for Claude Code, Cursor, VS Code, Codex, and
  Gemini. A plain stdio `poppy serve` self-heals onto a running daemon (starting
  an installed one if needed and forwarding transparently) and falls back to an
  in-process server when no daemon is reachable, so it never hard-fails. Capture
  workers reuse the daemon's resident models instead of cold-loading the
  embedding stack on every event. The daemon is opt-in: plain stdio setup
  remains the default.
- Added an anonymous, daily PyPI update check to `poppy doctor` and a cached,
  once-per-version upgrade hint for interactive CLI commands. Both have a
  dedicated opt-out and honor the umbrella telemetry opt-out.
- Experimental, opt-in ONNX model-file override seam in the fastembed loader.
  `POPPY_ONNX_BI_MODEL_DIR`/`POPPY_ONNX_BI_MODEL_FILE` and
  `POPPY_ONNX_CE_MODEL_DIR`/`POPPY_ONNX_CE_MODEL_FILE` run alternate local ONNX
  bi-encoder and cross-encoder files for latency probes. Left unset, the stock
  model pins are byte-identical; invalid override paths fail closed with an
  actionable error rather than silently reverting to the stock model. The
  shipped model pins are unchanged, and an overridden bi-encoder reuses the
  existing embedding keyspace, so this is valid for probing only, not for
  shipping a model swap.

### Changed

- `poppy autocapture` is now the primary automatic-capture control, combining
  global consent and per-project scope. `poppy consent` remains visible and
  compatible for now, while `poppy capture` remains as a hidden deprecated
  alias. Both aliases will be retained for at least one minor release.

### Fixed

- `poppy serve` no longer balloons memory when many sessions run at once.
  Retrieval models load lazily on first use instead of at startup and unload
  after an idle period (`POPPY_MODEL_IDLE_S`, default 600 seconds), and the ONNX
  cross-encoder reranks in smaller batches; in measurements this cut resident
  memory and steady recall latency with identical scores. Listing or
  constructing an engine no longer imports torch, and a present-but-broken
  torch install now surfaces an actionable error naming
  `poppy engines use petal` instead of a raw traceback.
- The `torch` and `ml` install extras now cap `tokenizers` below 0.23. A fresh
  resolve had begun pulling tokenizers 0.23.1, which transformers rejects at
  import time, breaking the bloom engine on a clean install of the extra.
- A failed engine initialization no longer leaves an open write transaction
  behind. Every engine constructor now rolls back and closes its database
  connection on any failure path, so a partway-through init (for example a
  broken torch import after a startup migration) can no longer strand a lock and
  wedge every later command with "database is locked". The daemon's `/status`
  also gains an `engine_error` field, so a degraded engine is visible to health
  checks instead of reporting healthy.

## [0.2.2] - 2026-07-15

### Changed

- Relicensed from AGPL-3.0-or-later to Apache-2.0. The LICENSE file, package
  metadata, and MCP bundle manifest now carry the Apache-2.0 terms.
- The local browse UI adopts the herbarium treatment (paper chrome, forest
  data-ink) to match the hosted Trags dashboard.
- The documented telemetry event table is now enforced by a test: the emit
  call sites in code, the canonical event list, and the README table must
  agree, so the "complete list" claim cannot silently drift.
- The README now documents all four shipped engines: `petal` (the
  ONNX/fastembed architecture, no torch) had been missing even though it is
  what a slim base install runs and the automatic fallback when the torch
  engines are unavailable.
- Internal consolidation with no behavior change: the three capture entry
  points now share one orchestrator, Remember/Forget flows share one write
  core, reconcile decisions run behind a single seam, and transcript reading
  goes through a per-client adapter.

### Fixed

- Closed-loop telemetry no longer counts bulk-imported memories, and funnel
  milestone latches are now atomic across concurrent Poppy processes.
- The README install line now uses the canonical install URL
  (`https://trags.ai/install/poppy`) instead of the raw GitHub URL.
- The README now documents two shipped capture features that were undocumented:
  the per-project capture off switch (`poppy capture --off/--on/--status`, a
  deny-list layered on top of the global consent) and secret redaction, which
  masks secret-shaped tokens in automatically captured memories before they are
  stored, journalled, or synced. `poppy capture` is now in the command table.
- The README telemetry section now lists every event Poppy emits. It claimed to
  be a complete list while documenting 4 of the 9 events; the 5 one-time funnel
  milestones (`setup_completed`, `consent_granted`, `consent_pending_shown`,
  `first_autocapture_stored`, `closed_loop`) were undisclosed, and the
  `memory_write` row understated where it fires. No telemetry behavior changed;
  the properties were always content-free.
- `poppy setup codex` now registers the MCP server in `~/.codex/config.toml`
  and installs an AGENTS.md primer; the previous setup wrote configs Codex
  never read.
- copilot-cli and pi primers are written to the files those clients actually
  read, with environment overrides for nonstandard install paths.
- The hermes primer moved to SOUL.md and now references the plugin's real
  `poppy_*` tool names.
- Goose setup now tags captured memories with `goose` provenance and honors
  `GOOSE_PATH_ROOT`. Existing installs must re-run `poppy setup goose` to update
  the managed extension entry.
- MCP configs register poppy by absolute path, so GUI-launched clients
  (including the Claude Desktop MSIX install on Windows) work without shell
  PATH. Existing installs: re-run `poppy setup <client>` to refresh entries.
- Claude Code setup refreshes the PreToolUse hook matcher and installs the
  PostCompact hook that earlier versions promised but never wrote.
- CLI help no longer leaks internal tracker ids, and `-v` works as a version
  alias.

## [0.2.1] - 2026-07-06

### Added

- Optional encryption at rest for the local store (`poppy encrypt enable` /
  `status` / `disable` / `repair`), installable via the
  `poppy-memory[encryption]` extra. Encrypts the whole SQLite database with
  SQLCipher (content, FTS5 index, embedding vectors, and the `-wal` sidecar's
  frame contents; the `-shm` wal-index holds no database content), with a random
  256-bit key held in the OS keychain (macOS Keychain, Linux Secret Service,
  Windows Credential Locker). Existing plaintext stores are migrated in place
  under an exclusive lock with before/after verification, and migration refuses
  when a live writer is detected; the CLI, MCP server, and web UI work
  unchanged. Off by default. This is local encryption at rest, not
  zero-knowledge or end-to-end encryption. Set `POPPY_DB_KEY` to supply the key
  on a headless host with no keychain.
- Per-project auto-capture off switch: `poppy capture --off` / `--on` keeps a
  sensitive repo out of automatic capture without changing global consent or
  breaking recall in that project.
- Secret redaction of captured content: auto-captured memories are scanned for
  credentials and secrets and masked before they are written to the store.
- `-h` as an alias for `--help` on every command.
- The Trags API key is now stored in the OS keychain instead of a plaintext
  config file.
- Configurable recall relevance floor with abstention, so low-confidence
  matches can be withheld rather than returned.
- Activation-funnel telemetry: at-most-once milestone events (setup → consent →
  first auto-capture → closed loop) to measure onboarding, respecting the same
  opt-out as all other telemetry.

### Changed

- SessionStart hook injection is now bounded. The project memory snapshot is
  selected by recency, truncated per memory (300 chars), and held under a total
  block budget (~2 KB), with a marker line when memories are dropped to fit.
  Previously a single long memory could balloon the injected block to ~17 KB.
- Consent-pending and INACTIVE capture banners now surface through the hook
  `systemMessage` channel so Claude Code renders them to the developer; the
  reassuring ACTIVE line stays agent-context only.
- The default retrieval backend is now a slim ONNX/fastembed petal engine;
  heavyweight PyTorch is moved to the `poppy-memory[torch]` extra so the base
  install ships without large ML dependencies.
- Auto-captured memories are stamped with the source app of the host CLI.

### Fixed

- The `poppy consent` help text no longer references a dead pre-migration issue
  id.
- `poppy forget` now tombstones deletes on both the CLI and the MCP server, and
  sync pull consults tombstones, so a later sync can no longer resurrect a
  deleted memory.
- Correctness and hardening pass across the CLI.

### Security

- Web UI: escaped a stored-XSS vector, added a Content-Security-Policy and Host
  allowlist, and bounded MCP output size.

## [0.2.0] - 2026-06-14

First public release of `poppy-memory`.

### Added

- Core memory CLI: `remember`, `recall`, `list`, `edit`, `forget`, `expire`,
  `stats`, with types (fact, decision, preference, lesson), projects, TTLs,
  supersede chains, and LLM conflict detection (`--check-conflicts`,
  `--auto-supersede`).
- Three retrieval engines with a floating default tier: `bloom` (hybrid FTS5 +
  bge-small embeddings + cross-encoder rerank), `sprout` (lighter bi-encoder),
  `seed` (FTS5 only, zero ML deps). Switch with `poppy engines use`, re-embed
  with `poppy migrate-engine`.
- MCP server (`poppy serve`) plus one-command setup for Claude Code (MCP,
  lifecycle hooks, CLAUDE.md primer), Claude Desktop, Cursor, Windsurf, Codex,
  Copilot CLI, Pi, Goose, and Hermes Agent. `poppy doctor` verifies the whole
  installation.
- Claude Desktop Extension bundle builder (`poppy build mcpb`); the build
  stamps the pyproject version into the bundle manifest.
- Optional Trags cloud sync: device-code onboarding (`poppy setup trags`),
  `poppy sync push|pull|run|status`, and auto-sync after local writes.
- Imports from existing stores: `poppy import claude-memories` and
  `poppy import hermes-memories`.
- Local web UI (`poppy ui`) for browsing, editing, and restoring memories.
- `--since` filter on `recall`/`list` accepting ISO dates or durations such as
  `7d` and `1w3d`.
- Telemetry disclosure and first-class opt-out: `poppy telemetry
  status|on|off` persisting to `~/.poppy/config.json`, a one-time first-run
  notice on stderr, and a README section listing every event and property
  sent. `POPPY_TELEMETRY_OFF=1` always wins.
- `poppy --version`, single-sourced from `pyproject.toml`.
- Zero-touch capture: consent-gated automatic memory extraction from coding
  sessions. Mid-session captures fire every Nth prompt under a single-flight
  lock with a per-session soft cap; a SessionEnd backstop and PostCompact
  re-extraction cover whatever the cadence missed. An incremental transcript
  window (watermark-based, compaction-safe) feeds extraction, and a
  dedup-on-capture reconciler decides ADD / SUPERSEDE / SKIP before anything
  is written. Extraction runs locally through the user's own host CLI
  (claude/codex/gemini); a remote-only backend is never auto-spent.
- `poppy consent --enable/--disable/--status` plus a one-time consent prompt
  in `poppy setup claude-code` (and a `--yes` flag): nothing is captured
  until consent is granted, and an opt-out persists.
- SessionStart status banner (active / inactive / consent pending) and
  expanded `poppy doctor` capture reporting: granular consent and backend
  status, last-capture freshness, journal count, and watermark/lock state.
- Source-app provenance on MCP writes: memories record the real client app
  (for example `claude-code` or `cursor`) from `poppy serve --source` or the
  connecting client's `clientInfo`, never the bare transport string `mcp`.
- Legacy engine names in an existing `config.json` keep working:
  `speaker_closet` and `best` map silently to `bloom`, `baseline` to `seed`.
- `since` filter on the MCP `recall` tool, accepting the same values as the
  CLI `--since` (ISO date or a duration such as `7d`).
- Offline-safe retrieval model loading: already-downloaded models load with
  `local_files_only`, so recall keeps working with the network down; a cold
  cache with no network exits with a one-line actionable error instead of a
  HuggingFace traceback; a one-time stderr notice announces the first-run
  model download.

### Fixed

- `--since` on `recall`/`list` was accepted but silently ignored; it now
  filters and rejects invalid values with a usage error.
- `recall`/`list` no longer print the misleading "No memories found." when
  memories exist but active `--since`/`--project`/`--type` filters excluded
  them; they say the filters matched nothing instead.
- Recall telemetry reported a stale hardcoded engine name instead of the
  engine that actually served the query.
- The `memory_write` telemetry event sent the raw project name; it now sends
  only a `has_project` boolean.

### Security

- License set to AGPL-3.0-or-later.
- `~/.poppy/config.json` (holds API keys) is written 0600 inside a 0700
  directory, atomically, so secrets never land world-readable.
- The `poppy setup trags` device-code flow encrypts the returned API key to an
  ephemeral RSA keypair, so the key never crosses the wire in plaintext.
- Runtime SQLite connections enable WAL and a busy timeout, preventing
  lock-related corruption under concurrent hook/CLI access.
