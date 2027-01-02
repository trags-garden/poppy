<!-- mcp-name: ai.trags/poppy -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://trags.ai/images/poppy/readme-header-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://trags.ai/images/poppy/readme-header-light.svg">
  <img src="https://trags.ai/images/poppy/readme-header-light.svg" alt="poppy: remember what matters" width="640">
</picture>

Poppy is a developer memory CLI and MCP server. Your AI coding agent stores
decisions, preferences, and lessons in a local SQLite store, then recalls
them when they're relevant. No cloud, no API keys, no per-query cost.

```bash
pipx install poppy-memory
```

Then wire up your agent, and restart it:

```bash
poppy setup claude-code   # or: claude-desktop, cursor, vscode, windsurf, codex,
                          #     gemini, copilot-cli, pi, goose, hermes-agent
```

The package on PyPI is `poppy-memory`; the command it installs is `poppy`.
No pipx? See [Install](#install) for the other ways in, and for the one PATH
check that saves most first-day trouble.

## First ten minutes

The order a new user walks, each step linking to its section:

1. **Install** Poppy with pipx, uv, or the one-line installer. See
   [Install](#install).
2. **Check that `poppy` is on your PATH**: `command -v poppy` should print a
   path. See [Check your PATH](#check-your-path).
3. **Wire up your agent** with `poppy setup <client>`. See
   [Supported clients](#supported-clients).
4. **Restart the agent** so it loads the MCP server and hooks. See
   [Restart the agent after setup](#restart-the-agent-after-setup).
5. **Store and recall once** with `poppy remember` and `poppy recall`. See
   [What it does](#what-it-does).
6. **Pair with Trags** (optional) with `poppy setup trags`, and approve it in
   the browser within five minutes. See
   [Sync to Trags](#sync-to-trags-optional).
7. **Install the daemon** (optional) with `poppy daemon install`. See
   [MCP daemon](#mcp-daemon).
8. **Run `poppy doctor`** to check engine, storage, MCP config, and hooks. See
   [Commands](#commands).

## Install

Use the first option your machine already has:

- **pipx**: `pipx install poppy-memory`. Needs pipx and Python 3.11 or newer.
- **uv**: `uv tool install poppy-memory`. Needs only uv, which fetches its own
  Python. A fresh Mac has neither pipx nor uv.
- **One-line installer**: `curl -fsSL https://trags.ai/install/poppy | sh`.
  Needs Python 3.11 or newer. It uses pipx or uv when it finds one and
  otherwise installs into its own virtualenv.

### Check your PATH

pipx and uv put the `poppy` command in `~/.local/bin`. A fresh Mac often does
not have that folder on its PATH, and the install still succeeds: uv only
prints a warning. Check:

```bash
command -v poppy    # prints a path such as /Users/you/.local/bin/poppy
```

If it prints nothing, add the folder to your shell profile and open a new
terminal (`pipx ensurepath` or `uv tool update-shell` do the same):

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
```

This matters for your agent too. The hooks call `poppy` by name, so an agent
that cannot find it fails every hook with `poppy: command not found`. An agent
keeps the PATH it started with, so restart it after you fix PATH. `poppy doctor`
checks only the PATH of the terminal you run it in, so it can report the hooks
as fine while your agent still cannot find `poppy`.

### Restart the agent after setup

`poppy setup <client>` ends with `Restart <client> to activate.` Do that.
Agents read their MCP servers and hooks only when they start, so a session
that was already open does not see Poppy until you quit and reopen it.

## What it does

- **`remember`** stores a fact, decision, preference, or lesson.
- **`recall`** pulls the few memories most relevant to a query.
- **MCP server**: agents call the tools in [MCP tools](#mcp-tools)
  directly. Works with Claude Code, Claude Desktop, Cursor, VS Code, Windsurf,
  Codex, Gemini CLI, Copilot CLI, Pi, and Goose. Hermes Agent gets a memory
  provider plugin instead.
- **Hooks**: Claude Code, Cursor, and Codex hooks surface relevant memories and
  capture new ones. They look in the current project, then in memories saved
  without a project, and never in other projects. A git worktree counts as its
  main project. See [Folders with the same name](#folders-with-the-same-name).
  Claude Code and Cursor use
  end-of-session and compaction backstops; Codex uses cadence-only capture.
- **Zero-touch capture**: with your one-time consent, Poppy extracts
  durable memories from your sessions automatically, using the same AI tool you
  had the session with, or a model you choose. See
  [Zero-touch capture](#zero-touch-capture).
- **One retrieval pipeline**: hybrid search and reranking run locally, with a
  built-in keyword-only fallback when ML dependencies or models are unavailable. See [Engines](#engines).

```bash
poppy remember "we always use uv for python deps" --type preference
poppy recall "python package manager"
#   we always use uv for python deps
#     preference | 2026-05-25 | score: 0.91 | mem_3f9a1c2b7d4e
```

## Supported clients

`poppy setup <client>` wires Poppy into a coding agent. Eleven clients have an
integration today:

- **MCP server plus zero-touch capture hooks**: Claude Code, Cursor, Codex.
- **MCP server**: Claude Desktop, VS Code, Windsurf, Gemini CLI, GitHub Copilot
  CLI, Pi, Goose. Most also get a short primer file so the agent knows the
  memory tools are there.
- **Memory provider plugin** that calls the Poppy CLI: Hermes Agent. It can also
  save memories when a chat ends, see [Hermes Agent](#hermes-agent).

What supported means here: each integration is verified against its client at
release time, and maintained best-effort between releases. These clients change
on their own schedule, so when one of them breaks Poppy, that is a bug worth
reporting as a
[GitHub issue](https://github.com/trags-garden/poppy/issues/new/choose) rather
than something that holds the next release back.

`poppy doctor` checks the integrations installed on your machine.

Setup treats any hook command of the form `<path>/poppy hook <event>` (including
a versioned executable name such as `poppy-0.3.3`) as Poppy's own. It rewrites
these commands to the current executable, so a deliberate pin to a development
install is overwritten on the next setup and removed by `--remove`. Before
downgrading, run `poppy setup <client> --remove` with the current version, then
set up again with the older version. Older versions do not recognise
absolute-path hook entries and would add duplicates.

### Claude Code plugin

Claude Code can also load Poppy as a plugin, in place of
`poppy setup claude-code`. Install `poppy-memory` first, as above. The plugin
only connects Claude Code to the `poppy` command you already have.

```bash
claude plugin marketplace add trags-garden/poppy
claude plugin install poppy@trags-garden
```

Restart Claude Code afterwards.

The plugin gives Claude Code the same MCP server and the same five hooks that
setup writes. It looks for `poppy` on the PATH and then in the folders pipx,
uv and `pip install --user` install into, so it works when `~/.local/bin` is
not on Claude Code's PATH. In place of the CLAUDE.md block it ships a `memory`
skill with the same text. Claude loads the skill when memory is relevant, and
you can run it yourself with `/poppy:memory`. The plugin needs macOS or Linux.
On Windows, use `poppy setup claude-code`.

Use the plugin or setup, not both. With the plugin installed, `poppy setup
claude-code` does not add the MCP server or hooks and says so. Pass
`--claude-md` to add the CLAUDE.md block next to the skill, so the primer loads
in every session. If you ran setup before installing the plugin, run
`poppy setup claude-code --remove` to remove setup's entries, or every hook runs
twice. `poppy doctor` warns when it finds both, and fails when the plugin
cannot find `poppy`.

The plugin does not ask for capture consent the way setup does. Answer the
notice at session start, or run `poppy autocapture on --global`.

## Uninstall

Remove client integrations before uninstalling the CLI, so leftover hooks do
not fail with `poppy: command not found` on every session.

1. Run the following for each client you set up:

   ```bash
   poppy setup claude-code --remove
   poppy setup cursor --remove
   poppy setup codex --remove
   ```

   This removes Poppy's MCP entry, hooks and managed primer blocks while
   preserving your other settings. If you installed the Claude Code plugin,
   also run `claude plugin uninstall poppy@trags-garden`.
   Other clients still need their Poppy entry and primer removed by hand:
   Claude Desktop's `claude_desktop_config.json`, VS Code's user-profile
   `mcp.json`, Windsurf, Gemini CLI, GitHub Copilot CLI
   (`$COPILOT_HOME/mcp-config.json` and `copilot-instructions.md`, default
   `~/.copilot`), Pi (`$PI_CODING_AGENT_DIR/mcp.json` and `AGENTS.md`, default
   `~/.pi/agent`), Goose, and Hermes Agent (plugin and `SOUL.md` guidance).
2. If you installed the daemon service, run `poppy daemon uninstall`.
3. Run `pipx uninstall poppy-memory`, or `uv tool uninstall poppy-memory` if
   you installed it with uv.
4. Optionally run `rm -rf ~/.poppy`. **This permanently deletes your memories**
   and local Poppy settings. If you use a custom `POPPY_DIR`, your data lives
   there instead.

`--remove` leaves your memory store, daemon service, Trags key, capture consent
and chosen model untouched; `poppy autocapture model --clear` removes the model
and its key. It also keeps the `.pre-poppy.bak` backups that setup and
removal write next to each client file; delete those too if you are removing
Poppy for good, since a backup can hold the daemon token. Use it on its own, without installation flags such as
`--daemon`, `--hooks`, `--claude-md` or `--yes`.

## Zero-touch capture

With the Claude Code, Cursor, or Codex hooks installed, Poppy can also extract durable
memories from your sessions automatically: decisions, preferences, and
lessons that would help a future session, written one sentence each.

**Nothing is captured without your consent.** Capture ships enabled by
default but stays inert until you record a one-time consent. If you already
had `consolidate-enabled true` set from an earlier version, that setting
counts as your recorded consent and capture stays active with no new prompt.
Setting `POPPY_CONSOLIDATE=1` overrides the consent check, but never chooses who
reads your chats (see [Who reads your chats](#who-reads-your-chats)). The unified
command reports the resolved effect, the project and global layers, and where
chats can go:

```bash
poppy autocapture                 # show resolved, project, and global status
poppy autocapture on --global     # turn automatic capture on everywhere
poppy autocapture off --global    # opt out everywhere (persists across upgrades)
poppy autocapture model           # choose a model for chats whose own tool is missing
```

`poppy setup claude-code`, `cursor` and `codex` ask once on a TTY (pass `--yes` to
`poppy setup claude-code` for non-interactive installs). Until you decide, every session start shows a
short notice and nothing runs. Opting out persists permanently; a later
default change can never silently re-enable capture you turned off.

What fires when, once automatic capture is enabled globally:

- **Every 3rd prompt**, a detached background worker reads only the
  transcript turns added since the last capture and extracts memories
  from that window. It never blocks your prompt, captures no turn twice,
  and stops at a per-session soft cap in Claude Code and Cursor. Codex has no
  soft cap because it has no end-of-session flush.
- **At session end in Claude Code and Cursor**, a backstop pass flushes whatever
  the mid-session loop has not captured yet, down to a single message. Codex `Stop` fires after each turn,
  so Poppy uses it only as a liveness signal and never as a flush.
- **Around context compaction**, Claude Code consolidates the compact summary;
  Cursor flushes the live transcript at `preCompact` before compaction begins.

### Who reads your chats

To find what is worth remembering, Poppy sends parts of a conversation to an AI
model. Only two receivers are possible:

1. **The tool of the app you had the chat with**, on your existing login:

   | App | Its command line tool |
   |---|---|
   | Claude Code | `claude` |
   | Cursor | `cursor-agent` |
   | Codex | `codex` |
   | Gemini | `gemini` |
   | Hermes Agent | none: the plugin asks the model Hermes uses, from inside Hermes |

2. **A model you chose yourself**, when that tool is missing or fails.

Poppy never switches to another AI tool because it happens to be installed. If the
app's own tool is missing and you have not chosen a model, nothing is sent or
saved, and session start and `poppy doctor` say so.

Choose a model with `poppy autocapture model`. It asks for a hosted model with your
own key or a local one, names who will receive the text, and asks you to confirm.
Any server with an OpenAI-compatible API works:

```bash
poppy autocapture model                                  # ask, or show the current choice
poppy autocapture model --url http://localhost:11434/v1 --model qwen3:8b
poppy autocapture model --url https://llm.example.com/v1 --model NAME --key-stdin < key.txt
poppy autocapture model --clear                          # remove the choice and its key
```

- A server on your own machine needs no key. If an Ollama model name ends in
  `:cloud` or `-cloud`, Ollama runs it in its cloud, so the text leaves your
  machine; Poppy warns you before you choose one.
- The key is stored like the Trags key: in the operating system's keychain, or in
  `config.json` (readable only by you) when no keychain can be used. It belongs to
  one address, so Poppy never sends it to another one, and removes it when you
  change the address.
- Choosing a model does not turn capture on. That still needs your consent.
- `OPENAI_API_KEY` is used only when the address is `api.openai.com`, and
  `OPENAI_BASE_URL` is ignored. They were set for other programs.

The same rule covers conflict checks, which compare a new memory with the ones you
have. During capture they use the chat's own tool, or the model you chose. When an agent saves a
memory with a conflict check, the tool of its app is used, or the model you chose.
`poppy remember` in a terminal belongs to no app, so its check uses only the model
you chose. With neither, the check is skipped, the memory is still saved, and Poppy
says so.

The store, your memories, and retrieval stay on your machine; retrieval runs on
local ONNX models. Poppy sends nothing to Trags unless you turn sync on.

### Hermes Agent

`poppy setup hermes-agent` asks separately whether Poppy may save from Hermes chats,
because the model Hermes uses can cost money per request. A yes for the other apps
does not count for Hermes, and a yes for Hermes does not count for them. Pass `--yes`
when there is no terminal to ask in. `poppy autocapture off --global` turns saving off
for Hermes too.

- When a chat ends, or Hermes shortens a long one, the plugin sends the part Poppy has
  not read yet to Hermes' model, in one request without tools. Chats with fewer than
  four messages are skipped, and so are scheduled jobs and subagents. Once a part of a
  chat was read, any new message from you is enough for the next request.
- A chat that starts or ends in the folder of a project you turned off is not sent.
- To use a cheaper model for this, set `auxiliary.poppy_capture` in Hermes'
  `config.yaml`. If the request fails, Hermes applies its own fallback settings. If
  there is still no answer, the model you chose in Poppy is used, or nothing is saved.
- Hermes cannot compare new memories with old ones for Poppy. Without a model chosen in
  Poppy, only clear duplicates are skipped and the rest is added.
- `poppy setup hermes-agent --project NAME` sets the project for memories from this
  Hermes profile that name none. It is kept in `$HERMES_HOME/poppy/project`.

### Before a memory is written

Before anything is written, a reconciler dedups each candidate against
the closest memories in the same project, whatever their type. Clear
duplicates are skipped. The model that read the chat then checks, in one
request per capture, which older memories a new one repeats or makes untrue, and
those move to Trash. An older memory that still adds something stays, and
everything uncertain is added rather than merged.

When an agent saves a memory itself, Poppy answers with up to three older ones
close to it, and the agent can replace one with `forget` and `replaced_by`.
No extra model is asked.

A replaced memory stays in Trash, and `poppy restore` can bring it back, for as
long as the memory that replaced it exists or until its own expiry. Run
`poppy forget` on it to let it go after 7 days like any other. Trags wipes its own
copy of the text after 7 days, so after that only a device that still holds the
text can restore it.

### Folders with the same name

A project is named after its folder. When two folders share a name, such as
`client-a/api` and `client-b/api`, Poppy keeps them apart by the address of their
git remote `origin`. Copies of one repository share their memories. Some memories
still show up in both folders:

- memories saved before this version, because nothing tells where they came from
- memories synced from a computer with an older version of Poppy
- memories saved outside an agent's hooks and tools, such as in `poppy ui`
- everything, when one of the folders has no git remote

`poppy list`, `poppy ui`, and the lists of projects you turned off or don't sync
go by the name alone.

If you sync, the address (such as `client-a/api`) goes to Trags with the memory, so
your other computers can tell the folders apart too. The folder's path, the host and
any token in the address stay on this computer. Use the same `origin` on each
computer: a fork and the original count as two projects.

### Turning capture off for one project

Consent is global and one-time, but you can keep a single sensitive repo
(employer or client code) out of memory without turning capture off
everywhere:

```bash
poppy autocapture off        # in the repo: choose this project or everywhere
poppy autocapture on         # capture this project again
poppy autocapture status     # show the resolved, project, and global state
poppy autocapture off --project NAME   # target a project by name instead
```

The project is auto-detected from the current directory (a repo with a
`.git`, `CLAUDE.md`, `pyproject.toml`, `package.json`, ...); pass
`--project` if you're outside it. Disabled projects are stored as a
deny-list in `~/.poppy/config.json` (`disabled_projects`), and the switch
sits above consent: a disabled project stays out of capture no matter
what the global consent says. Only automatic capture stops. Recall keeps
working in that project, and `poppy remember` still writes there, so you
stay in control of what gets stored. Session start shows a one-line
reminder that capture is off for the project.

### Secret redaction

Automatic capture masks secret-shaped tokens in place with `[REDACTED]`. It
does so at two points, in every capture path (mid-session, session end,
compaction, and the end of a Hermes chat):

1. **In the chat text, before it is sent to the model that reads it.**
2. **In each memory that model returns, before it is saved.** The raw value
   never reaches the store, the capture journal, or Trags sync.

Masked today: private-key blocks (`-----BEGIN ... PRIVATE KEY-----`),
passwords in connection-string URLs, `Bearer` tokens, AWS access key ids
(`AKIA...` / `ASIA...`), OpenAI-style `sk-` keys, and GitHub tokens
(`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`). The memory itself is always
kept, with only the secret masked, so a lesson does not get thrown away
over one token.

#### Customizing redaction

Add exact values or environment-variable names when your project uses secrets
that do not match the built-in shapes:

```bash
poppy redaction add "company-specific-secret"
poppy redaction add --env INTERNAL_API_TOKEN
poppy redaction list
poppy redaction remove "company-specific-secret"
poppy redaction remove --env INTERNAL_API_TOKEN
```

Literal entries are case-sensitive and match anywhere in the chat text and in captured memories.
Environment-variable entries look up the variable's current value when Poppy
redacts a capture; `poppy redaction list` shows only the variable name, never
its value. Configured literals are secrets themselves, so `list` hides their
values too unless you pass `--show`. Literals and resolved environment values
must be at least four characters long. The six built-in pattern families always stay on, and custom
matches are masked in place with the same `[REDACTED]` marker.

This is a deliberately narrow deny-list of high-signal shapes, not a
general secret scanner: it will not catch every credential your session
touches, so treat it as a safety net rather than a guarantee. If a repo
is sensitive enough that this matters, turn capture off for that project
(above). Redaction applies to automatic capture only; a memory you write
yourself with `poppy remember` is stored exactly as you typed it.

What is stored, all locally under `~/.poppy/`:

- the extracted memories themselves, in `memories.db`, each tagged with
  the source app and session id;
- a capture journal (`capture_journal.jsonl`, owner-only mode 0600) recording
  types and counts for the session banner and `poppy doctor`, without memory
  text. Rewriting the journal removes older previews. Forgetting a memory also
  attempts this cleanup after deletion; a journal error logs a warning and
  does not prevent the deletion;
- per-session progress state (`capture_state.json`). The journal and
  state files are per-device and are never synced anywhere, not even to
  Trags.

Every session start prints a one-line status banner (active with counts,
a loud INACTIVE when something is broken or a chat has nowhere it may go, or an
`autocapture` consent nudge), and `poppy doctor` reports the full capture state.
`POPPY_CONSOLIDATE=1/0` remains an explicit environment override in both
directions; setting it to `1` bypasses the consent check, but capture still needs
the app's own tool or a model you chose.

## Engines

Poppy uses one retrieval pipeline: `bloom` combines FTS5 keyword search and
bge-small embeddings with reciprocal rank fusion, then applies a cross-encoder
rerank. Models run locally through ONNX and download once on first use.

When ML dependencies or models are unavailable, Poppy automatically uses its
built-in keyword-only fallback (`seed`). Offline with no downloaded models,
Poppy saves memories and searches by keyword. Each call retries the full
pipeline, so it resumes without a restart once models are available. The daemon
then embeds memories saved without embeddings. After the download, full retrieval
works offline. Model loading stays lazy, so startup and storage-only commands
need no model cache or network. Hooks always use keyword-only search to avoid
loading models during latency-sensitive reads. Old `engine` settings are ignored;
there is no engine to choose.

The daemon automatically fills in missing or outdated embeddings in batches of
32 memories each minute, including enriched conversation text for keyword search.
It also repairs older conversation rows that were embedded from raw text. If
the daemon is not running, `poppy migrate-engine` provides the manual path;
`--all` forces a full rebuild. Memories remain searchable by keyword while they
wait, and `poppy doctor` reports missing or outdated embeddings.

## Commands

| Command | Flags | What it does |
|---|---|---|
| `poppy remember CONTENT` | `--type`, `--project`, `--ttl`, `--expires-at`, `--supersedes`, `--check-conflicts`, `--auto-supersede` | Store a memory; rejects empty or whitespace-only content. |
| `poppy recall QUERY` | `--project`, `--type`, `--since`, `--limit`, `--json`, `--include-expired` | Search memories, ranked by relevance to the query. |
| `poppy list` | `--project`, `--type`, `--since`, `--limit`, `--json`, `--include-expired` | List all memories, newest first. |
| `poppy edit MEMORY_ID` | `--content`, `--type`, `--project`, `--no-project`, `--ttl`, `--expires-at`, `--no-expiry` | Edit a memory in place. |
| `poppy forget MEMORY_ID` | `--yes` | Soft delete a memory by ID, restorable for 7 days. |
| `poppy restore MEMORY_ID` | | Restore a memory from Trash. Trash keeps a forgotten one for at least 7 days and a replaced one while its replacement exists; a memory whose own expiry has passed is not restored. |
| `poppy expire` | `--yes` | List memories whose TTL has passed; `--yes` purges them. |
| `poppy stats` | | Show memory stats. |
| `poppy engines` | | Show the retrieval pipeline, dependency status, and keyword-only fallback. |
| `poppy migrate-engine` | `--project`, `--memory-type`, `--since`, `--all`, `--dry-run` | Refresh embeddings and enriched keyword text manually. |
| `poppy config set KEY VALUE` | | Set a config value. |
| `poppy autocapture` | `status`, `on`, `off`, `--global`, `--project`, `--yes` | Show or change automatic capture at project or global scope. See [Zero-touch capture](#zero-touch-capture). |
| `poppy autocapture model` | `--url`, `--model`, `--key-stdin`, `--clear` | Choose the model that reads a chat when its app's own tool is missing or fails. See [Who reads your chats](#who-reads-your-chats). |
| `poppy consent` | `--enable`, `--disable`, `--status` | Legacy visible consent command; still works while callers migrate to `poppy autocapture`. |
| `poppy capture` | `--off`, `--on`, `--status`, `--project` | Deprecated hidden alias for the per-project controls; still works while callers migrate. |
| `poppy telemetry` | `status`, `on`, `off` | Show or change anonymous usage telemetry. See [Telemetry](#telemetry). |
| `poppy encrypt` | `status`, `enable`, `disable`, `repair` | Turn on encryption at rest for the local store. See [Encryption at rest](#encryption-at-rest-optional). |
| `poppy serve` | | Start the Poppy MCP server (stdio). |
| `poppy daemon` | `status`, `install`, `uninstall`, `start`, `stop`, `restart`, `run` | Manage the shared MCP daemon that `poppy setup <client> --daemon` connects clients to. See [MCP daemon](#mcp-daemon). |
| `poppy ui` | `--host`, `--port`, `--no-open`, `--allow-remote` | Browse and manage memories in a local web UI. `--allow-remote` permits a non-loopback `--host`; the UI has no login, so anyone who can reach the port can then list, read, edit, supersede, delete and restore every memory, including those in Trash. |
| `poppy setup claude-code` | `--hooks/--no-hooks`, `--claude-md/--no-claude-md`, `--yes`, `--daemon`, `--remove` | Install Poppy into Claude Code (MCP + hooks + CLAUDE.md primer), or remove setup's entries with `--remove`. Adds only the CLAUDE.md block, and only with an explicit `--claude-md`, when the [Claude Code plugin](#claude-code-plugin) is installed. |
| `poppy setup claude-desktop` | `--print-instructions`, `--print-import-prompt` | Register the Poppy MCP server in the Claude desktop app. |
| `poppy setup cursor` | `--hooks/--no-hooks`, `--daemon`, `--remove` | Install Poppy into Cursor (MCP + zero-touch capture hooks), or remove setup's entries with `--remove`. Honors `$CURSOR_HOME`. |
| `poppy setup vscode` | `--daemon` | Install Poppy into VS Code (MCP only). |
| `poppy setup windsurf` | | Install Poppy into Windsurf (MCP only). |
| `poppy setup codex` | `--hooks/--no-hooks`, `--daemon`, `--remove` | Install Poppy into Codex (MCP + cadence capture hooks + AGENTS.md primer), or remove setup's entries with `--remove`. Honors `$CODEX_HOME`. |
| `poppy setup gemini` | `--daemon` | Install Poppy into Gemini CLI (MCP only). |
| `poppy setup copilot-cli` | | Install Poppy into GitHub Copilot CLI (MCP via `$COPILOT_HOME/mcp-config.json` + `$COPILOT_HOME/copilot-instructions.md` primer; defaults to `~/.copilot`). |
| `poppy setup pi` | | Install Poppy into Pi (MCP via pi-mcp-adapter + AGENTS.md primer in `$PI_CODING_AGENT_DIR`; defaults to `~/.pi/agent`). |
| `poppy setup goose` | | Install Poppy into Goose (MCP extension + .goosehints primer). |
| `poppy setup hermes-agent` | `--project`, `--yes` | Install Poppy as a Hermes Agent memory provider plugin with SOUL.md guidance, and ask whether to save memories when a chat ends. |
| `poppy setup trags` | `--all`, `--leave-out NAME`, `--leave-out-no-project`, `--api-url` | Choose what to sync, connect this machine to Trags, and start the first sync. |
| `poppy sync choose` | `--all`, `--leave-out NAME`, `--leave-out-no-project` | Ask the setup question again, without connecting again. |
| `poppy sync projects` | | List projects, how many memories each has, and whether they sync. |
| `poppy sync leave-out` | `--project`, `--no-project`, `--remove-from-trags` | Keep a project on this machine only (the one you are in by default). |
| `poppy sync include` | `--project`, `--no-project` | Sync a left-out project again. |
| `poppy sync push` | `--dry-run` | Send local memories + tombstones to Trags. |
| `poppy sync pull` | `--dry-run` | Apply Trags rows newer than the last pull watermark. |
| `poppy sync run` | `--dry-run` | Pull then push, full bidirectional sync. |
| `poppy sync status` | | Show watermarks and last-sync time. |
| `poppy import claude-memories` | `--dry-run`, `--projects-dir` | Import auto-memory files from `~/.claude/projects/<slug>/memory/`. |
| `poppy import hermes-memories` | `--dry-run`, `--memories-dir` | Import paragraphs from `~/.hermes/memories/{MEMORY,USER}.md`. |
| `poppy hook ...` | | Claude Code, Cursor, and Codex hook entrypoints (`session-start`, `user-prompt-submit`, `pre-tool-use`, `post-compact`, `session-end`, `stop`, `replay-compact`, `replay-session-end`). Invoked by Poppy-installed hooks. |
| `poppy doctor` | | Verify the installation: engine, storage, MCP config, hooks, and the Claude Code plugin. |

MCP `remember` also rejects blank content. MCP `remember` and `edit` accept only
`fact`, `decision`, `preference`, `lesson`, `summary`, or `context` as
`memory_type`; invalid inputs return tool errors. Unknown memory types received
from Trags sync become `fact`. SessionStart renders each stored note on one line,
collapsing whitespace in its content and type.

Cursor hooks are installed globally at `~/.cursor/hooks.json` by
`poppy setup cursor`. Capture starts immediately once automatic capture is
enabled; Cursor has no hook trust step. Hook execution also depends on Cursor's
server-side `enable_execute_hook_exec` account flag. If hooks are installed but
capture stays silent, `poppy doctor` reports that flag as a possible cause.
Cursor resumes append to the same transcript and keep the same session id. A
pure Q&A resume that runs no tool can emit no hooks, including `sessionEnd`; a
future idle-session sweep will cover that accepted tail-loss edge case. Cursor
transcripts omit tool outputs, so automatic capture sees the user and assistant
text but cannot use command or tool results as evidence. In headless
`cursor-agent -p` runs, `beforeSubmitPrompt` never fires, so capture is
backstop-only: there is no every-third-prompt cadence or prompt-time behavior,
but `sessionEnd` still flushes the remaining transcript.

Codex capture has a one-time trust gate. After `poppy setup codex`, run Codex
interactively in the TUI once and approve the Poppy hooks. Headless `codex exec`
silently skips untrusted hooks. Hook trust is tied to the command hash, so editing
a hook command later requires approval again. Poppy never adds a trust-bypass
flag to Codex commands.

Run `poppy COMMAND --help` for full flag descriptions.

### MCP tools

The MCP server (`poppy serve`) exposes these tools:

| Tool | What it does |
|---|---|
| `remember` | Store a memory (optional `memory_type`, `project`, `related_to`, `ttl`/`expires_at`, `supersedes`, `check_conflicts`, `auto_supersede`). |
| `recall` | Search memories by natural-language query, with optional `project`, `memory_type`, `since`, `limit` (default 10), and `all_projects`. Returns full content. |
| `recall_index` | First pass of a two-stage recall: returns only IDs and snippets for a query (`limit` default 20), with optional `project`, `memory_type`, and `all_projects`. |
| `recall_full` | Second pass: fetch full content for a batch of IDs from `recall_index`. Batch the IDs in one call. |
| `forget` | Delete a memory by ID, or hide one that a newer memory replaces (optional `replaced_by`). |
| `edit` | Change a memory in place by ID, keeping its ID, creation time, and source. Pass only the fields to change. |
| `context` | Return the most recent memories for a project (`limit` default 20), for priming a session, with optional `project` and `all_projects`. |
| `consolidate` | Store a session summary plus a list of facts at the end of a session. |

`recall`, `recall_index`, and `context` stay in the project of the folder
`poppy serve` was started in, plus memories saved without a project. To look
elsewhere, name a `project` or set `all_projects`. They cover every project when
the folder is unknown or belongs to no project. That includes clients set up with
`--daemon` that connect to the daemon directly. `poppy recall` in a terminal
always searches every project, unless you pass `--project`.

`remember`, `forget`, and `edit` are explicit writes by the agent, so they are
not gated by the automatic-capture consent described under
[Zero-touch capture](#zero-touch-capture).

### MCP daemon

By default each client starts its own `poppy serve` process over stdio.
`poppy setup <client> --daemon` instead points the client at one shared HTTP
server at `http://127.0.0.1:7679/mcp`, so every client talks to the same
process and the same loaded engine.
Setup installs and starts the daemon first, then writes its URL and a bearer
token into the client config. A plain stdio `poppy serve` also forwards to the
daemon when one is running or installed; pass `--no-daemon` to keep it in
process.

| Subcommand | What it does |
|---|---|
| `poppy daemon status` | Show whether the service is installed, whether the daemon holds its lock, whether it answers over HTTP, and its version. |
| `poppy daemon install` | Install and load a per-user service: a launchd agent on macOS, a systemd user unit on Linux. Other platforms are not supported. |
| `poppy daemon uninstall` | Unload and remove that service. |
| `poppy daemon start` | Start the daemon through the installed service, or as a detached background process when no service is installed. |
| `poppy daemon stop` | Stop the daemon, through the service when one is installed. On Linux, the next client that starts `poppy serve` starts the service again; use `uninstall` to keep it off. |
| `poppy daemon restart` | Stop a running daemon, then start it again. Run it after upgrading Poppy so clients reach the new version. |
| `poppy daemon run` | Run the daemon in the foreground. This is what the service runs. |

The daemon keeps its files in `~/.poppy`: `daemon.token` holds the bearer
token and is readable only by you, and `daemon.lock` holds the PID of the
daemon that last held the lock. On macOS, and when no service is installed,
output goes to `~/.poppy/logs/daemon.log`. On Linux, the service logs to the
journal: run `journalctl --user -u poppy-daemon.service`. If
`poppy daemon start` reports the daemon did not become reachable, check the
log.

The installed service saves `POPPY_DAEMON_PORT` and `POPPY_DIR` overrides set
when you run `poppy daemon install`. Reinstall and restart the service to change them.

## Storage

Client setup saves an explicit `POPPY_DIR` override in MCP registrations and
prefixes installed hook commands with a shell-quoted `POPPY_DIR` assignment on
macOS and Linux so clients launched outside your shell use the same store. Run
setup again to change or remove that saved override.

Memories live at `~/.poppy/memories.db` (set `POPPY_DIR` to override). The
schema is a single SQLite file with FTS5 plus an embeddings table; back it
up the same way you'd back up any SQLite DB.

Set `POPPY_MODEL_IDLE_S` to change the 600-second model idle-unload timeout; zero or an invalid value disables unloading.

### Environment variables

| Variable | Effect |
|---|---|
| `POPPY_DIR` | Store directory (default `~/.poppy`). |
| `POPPY_DAEMON_PORT` | Port for the [MCP daemon](#mcp-daemon) (default `7679`). |
| `POPPY_SERVE_NO_DAEMON` | Set to `1` to make stdio `poppy serve` run in process instead of forwarding to the daemon, like `--no-daemon`. |
| `POPPY_FASTEMBED_CACHE` | Directory for downloaded embedding and reranker model files. Defaults to `$XDG_CACHE_HOME/fastembed`, or `~/.cache/fastembed`. |
| `POPPY_AUTOSYNC_DISABLE` | Set to `1` to turn off the automatic background sync with Trags after writes and at session start. |
| `POPPY_AUTOSYNC_DEBOUNCE` | Seconds to wait before an automatic sync so a burst of writes becomes one (default `1.0`). |
| `POPPY_CONSOLIDATE` | `1` or `0` forces automatic capture on or off. `1` replaces consent but does not choose a receiver; see [Zero-touch capture](#zero-touch-capture). |
| `POPPY_CONSOLIDATE_MODEL`, `POPPY_CONSOLIDATE_BASE_URL`, `POPPY_CONSOLIDATE_API_KEY` | Name, address, and key of the model you chose. They override what `poppy autocapture model` saved. Model and address are both required, and so is a key unless the server is on this machine; see [Who reads your chats](#who-reads-your-chats). |
| `POPPY_CONSOLIDATE_MAX_ITEMS` | Most memories one capture may extract (default `5`). |
| `POPPY_CLAUDE_DESKTOP_CONFIG` | Path to `claude_desktop_config.json` for `poppy setup claude-desktop`, instead of the platform default. |
| `POPPY_VSCODE_MCP_CONFIG` | Path to the VS Code MCP config file for `poppy setup vscode`, instead of the user-profile default. |
| `POPPY_GOOSE_CONFIG_DIR` | Goose config directory for `poppy setup goose`, instead of the `GOOSE_PATH_ROOT`, `XDG_CONFIG_HOME`, or platform default. |

`POPPY_MODEL_IDLE_S`, `POPPY_DB_KEY`, `POPPY_TRAGS_API_KEY`, `POPPY_MCP_SOURCE`,
`POPPY_TELEMETRY_OFF`, and `POPPY_UPDATE_CHECK_OFF` are described in their own
sections.

## Encryption at rest (optional)

By default the local store is a plaintext SQLite file, protected only by file
permissions (`~/.poppy` is `0700`). You can encrypt it at rest with a key held
in your operating system's keychain:

```bash
# pipx installs poppy in its own virtualenv, so inject the extra dependency there:
pipx inject poppy-memory sqlcipher3
# (plain pip installs instead: pip install 'poppy-memory[encryption]')
poppy encrypt enable                      # migrates the existing store in place
poppy encrypt status                      # show state
poppy encrypt disable                     # decrypt back to plaintext
poppy encrypt repair                      # reconcile an inconsistent state, if ever needed
```

`enable` generates a random 256-bit key, stores it in the OS keychain (macOS
Keychain, Linux Secret Service, or Windows Credential Locker), and rewrites the
store as a [SQLCipher](https://www.zetetic.net/sqlcipher/) database. Every page
is encrypted, including the FTS5 search index and the embedding vectors, and the
`-wal` sidecar's frame contents are encrypted too (the `-shm` sidecar is a
plaintext wal-index that holds no database content). Search and recall keep
working locally with no change to the CLI, MCP server, or web UI. Existing
plaintext stores are migrated the first time you run `enable`; new writes go
straight to the encrypted store. Stop `poppy serve`, `poppy ui`, and any capture
or sync workers before migrating; `enable`/`disable` refuse if they detect a
live writer rather than risk losing a write.

What this protects against: theft of the disk or of an unencrypted backup, and
casual inspection of the store file. What it does not do: this is local
encryption at rest, not zero-knowledge or end-to-end encryption. The key lives
in your keychain, so anything running as your user account that can read the
keychain can decrypt the store. Sync to Trags is unaffected and is a separate
concern (memories synced to Trags are covered by that service's own encryption).

If the keychain entry is lost, the store cannot be recovered, so keep a backup
strategy that accounts for the key. On a headless host with no keychain, set the
`POPPY_DB_KEY` environment variable to a 64-hex-character key instead; note that
a key in an environment variable is weaker than one in the keychain, because it
is visible to anything that can read the process environment.

## Sync to Trags (optional)

If you want your memories searchable across machines and inside the Trags
web app, run `poppy setup trags` to onboard. Sync is opt-in and additive;
your local store remains the source of truth.

Setup first shows your projects and asks what to sync. Press Enter for
everything, or type the numbers of the projects to leave out. New projects sync
too, unless you leave them out. Nothing is uploaded before you answer, also when
you set the key by hand or through `POPPY_TRAGS_API_KEY`; in that case, answer
with `poppy sync choose`. Without a terminal, pass `--all` or `--leave-out NAME`.
If this machine already synced before the question existed, everything keeps
syncing.

Then `poppy setup trags` opens a browser page and shows a one-time code, including
how long it is valid. If it expires while you are in a terminal, Poppy offers a
fresh code, for up to three codes in total. In a non-interactive session, run
`poppy setup trags` again for a fresh code.

To change your mind later, run `poppy sync leave-out` or `poppy sync include` in
the project, and `poppy sync projects` to see the list. For a left-out project:

- New memories and edits stay on this machine, and changes on Trags don't come in.
- Poppy offers to remove what this machine already synced from Trags
  (`--remove-from-trags` without a terminal). This machine keeps its copies. Your
  other synced machines lose theirs, which stay in Trash for 7 days, and Trags
  wipes the text after 7 days. If you say no, it stays on Trags.
- Forgetting a memory that Trags already has still deletes it there. Poppy sends
  only its id, without the text.
- Each machine has its own list. Another machine that still syncs the project
  keeps sending its own memories to Trags, so leave it out there too.
- Including it again sends and fetches everything that was missed, and puts back
  what you removed from Trags. What was forgotten on Trags or another machine in
  the meantime moves to Trash here.

Poppy 0.4.1 and older don't know this list. If you go back to one of them, it
forgets the list and uploads every project.

Once your Trags key is set up, by default each local change (a new memory, an
edit, a forget, a restore) starts a background sync: Poppy pulls changes from
Trags, then pushes yours. Opening a session in Claude Code, Cursor or Codex does
the same, so a memory saved on another device can be found soon after the session
starts. The session doesn't wait for it, so that memory may be missing from the
list shown at the very start. Sessions opened within 30 seconds of each other share
one sync. `poppy config set auto-sync off` turns both off. `poppy sync run` does the same by hand. A push sends
the memories that changed since the last push, and an upload that fails is
tried again on the next push. Trags accepts 120 changes a minute, so a large
first sync pauses and continues by itself. When two devices edit the same memory, the newer
edit wins.

To stop syncing, run `poppy config set auto-sync off`, or
`poppy config set trags-api-key ""` to disconnect this machine. Both wait for a
background sync that is already running, which stops after the request it is in the
middle of. After that, nothing more is sent in the background. A key in
`POPPY_TRAGS_API_KEY` still counts, so unset that too, or turn `auto-sync` off. What
was not sent yet stays here and goes up if you connect again. A `poppy sync` command
still running in another terminal stops the same way when you remove the key, but
nothing waits for it. What is already on Trags stays there.

Forgetting is different: it wins over an edit, even a newer one. If you forget a
memory on one device and edit it on another, it stays forgotten until someone
restores it. An edit that never reached Trags is not thrown away: the edited
memory goes to that device's Trash, where you can restore it for 7 days. This
needs an up-to-date Poppy on every device. An older one can still drop its own
forget when another device edited the memory in the meantime.

On a converged store, `poppy sync run` and `poppy sync pull` may still report
`pull: 1 live` on every run. The pull watermark is inclusive, so when the newest
row on the server is a live memory, the pull serves it again. A push that sends
0 live and 0 tombstones shows that this machine has nothing left to upload. It
still counts the memories it skipped, and it does not prove the server agrees:
a deletion the server refused is not sent again.

Forgetting a memory (not replacing it, see above) is a soft delete: Trash keeps the record for at least
7 days and `poppy restore` brings it back, unless the memory's own expiry has
passed. When sync is configured, an expired deletion stays in Trash until the
current sync server has confirmed the deletion, so it can remain there past 7
days, until a sync succeeds. Two kinds of expired deletion leave Trash without
that confirmation: one the current server refused for good, and, when a sync
cleans up Trash, one for a memory the current server is not known to hold.
Poppy then keeps a small record, without the memory's content, so a pull does
not bring the memory back. A deletion goes to Trags only when
Trags is known to hold that memory, because this machine uploaded it or a pull
saw it there, so a memory that never left your machine does not reach the
server just because you deleted it. Outside left-out projects, a deletion carries the whole memory, which
lets another device restore it from its own Trash.

Trags wipes the text of a forgotten memory 7 days after the forget reaches it,
and keeps only the record of the deletion. After that, only a device that still
holds the text can restore the memory, and Trash does not list a memory whose
text is gone.

Three limits apply:

- If an upload reaches Trags but the reply is lost, Poppy does not count that
  memory as on Trags until a later push or pull confirms it. A deletion before
  then stays local and the copy on Trags remains. Pulls only fetch rows changed
  since the previous pull, so a later pull may not catch it.
- A deletion sends this machine's copy of the memory, including edits that
  were never pushed. In a left-out project it sends only the id.
- If sync was already set up when you upgraded to the release that added this
  check, every memory that existed then counts as already on Trags, and
  deleting one sends it even if it never got there. The full guarantee covers
  memories created after the upgrade, and stores that had no Trags remote at
  upgrade time.

After pairing, the Trags API key normally lives in your operating system's
keychain, and `config.json` holds no key. On macOS that is the login keychain,
under the service `poppy-memory`, with an account name that starts with
`trags-api-key:`. Check that it is there without printing the key:

```bash
security find-generic-password -s poppy-memory    # shows attributes only
```

The key goes into the keychain only when Poppy can write it and read it back
in the same process; otherwise it stays in plaintext in `config.json` (which
stays `0600`), and setup tells you which one happened. Keys are resolved in
this order: the `POPPY_TRAGS_API_KEY` environment variable, then a plaintext
key in `config.json`, then the OS keychain. An existing plaintext key is moved
into the keychain automatically and scrubbed from the file the first time a
Poppy process can write it and read it back from the keychain.

On macOS, the daemon that `poppy daemon install` sets up is a LaunchAgent in
`~/Library/LaunchAgents` that runs in your login session. It reads the key
from the keychain, also after you log out and back in, so do not set
`POPPY_TRAGS_API_KEY` for it. Processes started outside a login session, such
as cron jobs, SSH sessions, and editor background jobs, can often write the
login keychain but not read it. Set `POPPY_TRAGS_API_KEY` for those; captures
they make are still pushed by the next sync a login-session process triggers,
such as the daemon. This is local secret hygiene, not zero-knowledge: anything
running as your user that can read the keychain can read the key.

## Browse memories

```bash
poppy ui    # opens a local web UI at http://127.0.0.1:7800
```

## Telemetry

Telemetry is off until you turn it on. The first time you run Poppy in a
terminal it asks once whether to send anonymous usage events; the default is
no, so pressing Enter declines. Until you answer yes, Poppy sends nothing.

Saying yes sends a small number of events to PostHog (EU region) so we can see
which features get used. The distinct ID is a random UUID generated on your
machine then and stored in `~/.poppy/analytics.json`; it is not derived from
hardware, accounts, or anything identifying. Decline and no ID is generated at
all.

This is the complete list of events and the properties they carry. Every event
Poppy can emit is in this table; there are no others.

| Event | When | Properties |
|---|---|---|
| `cli_install` | once, before the first event from a machine | `version` (Poppy version), `python_version`, `platform` (`darwin`, `linux`, `win32`) |
| `memory_write` | each memory stored by `poppy remember` or the MCP `remember` and `consolidate` tools; automatic capture, imports, and memories edited or superseded in `poppy ui` do not send it | `memory_type` (`fact`, `decision`, `preference`, `lesson`, `summary`, `context`), `has_project` (true/false, never the project name), `source` (`manual` for `poppy remember`, `agent` for an MCP client that does not name itself, a known client such as `claude-code` or `cursor`, or `other` for any client Poppy does not know; the connecting client's own name is slugified before comparison, so `Claude Memory` becomes `claude-memory`; `ui`, `claude-memory` and `hermes-memory` appear only when the MCP server's `--source` setting or the connecting client's own name is one of them; a `--source` or `POPPY_MCP_SOURCE` value is only trimmed and lowercased, so `Claude Memory` there becomes `claude memory` and is reported as `other`; `POPPY_MCP_SOURCE` sets the same value as `--source`, and both apply only when the MCP server runs in process, so a `poppy serve` that forwards to the daemon ignores them) |
| `recall_call` | `poppy recall` | `query_length` (character count, never the query text), `result_count`, `engine` (engine name) |
| `agent_setup` | every `poppy setup <client>` | `agent` (client name, for example `claude-code`), and `via` (`plugin`) when the Claude Code plugin was already installed |
| `setup_completed` | once per machine, on the first `poppy setup <client>` | `agent` (client name), and `via` (`plugin`) when the Claude Code plugin was already installed |
| `consent_granted` | once per machine, when you turn automatic capture on | `via` (`consent_cmd`, `setup_yes`, or `setup_prompt`) |
| `daily_use` | at most once per UTC day for each combination of properties: when a memory is saved, and when Poppy gives memories back | `action` (`saved` or `returned`), `how` (`asked` for a Poppy command or MCP tool, `automatic` for automatic capture and for memories a hook matched to a prompt or a file, or `session_start` for the recent memories shown when a session opens) |
| `consent_pending_shown` | once per machine, when the consent nudge is first shown | `channel` (`session_start` or `setup`) |
| `first_autocapture_stored` | once per machine, the first time automatic capture stores a memory | `trigger` (`mid_session`, `post_compact`, or `session_end`) |
| `closed_loop` | once per machine, the first time a memory captured in an earlier session is recalled back into a session | `channel` (`session_start`, `recall_prompt`, or `recall_file`), `injected_count`, `loop_count` (counts only) |

`setup_completed`, `consent_granted`, `consent_pending_shown`,
`first_autocapture_stored` and `closed_loop` are one-time funnel milestones:
each fires at most once per machine, ever, and then never again. `cli_install`
also fires once. `daily_use` fires at most five times a day. The rest fire every
time.

Never sent: memory content, recall query text, project names, file paths,
session ids, config values, API keys, or anything else you type into Poppy.
Properties are counts, lengths, version strings, and fixed enum values only.
If you onboard to Trags with `poppy setup trags`, the random device UUID is
shared with the Trags server so it can link this machine's telemetry to your
account.

The question is asked on stderr, and only when someone can actually answer
it: stdin, stdout and stderr all have to be a terminal, and Poppy must see no
sign of a coding agent or a CI runner driving that terminal. Hooks, the MCP
server (`poppy serve`), daemon commands, detached workers, `--json` output,
`--help` and any piped or redirected run are never interrupted by it, and
nothing is sent from any of them while the question is unanswered.

So if you only ever run Poppy through a coding agent, you never see the
question: the agent's terminal counts as a program, not a person. Telemetry
then stays off, and `poppy telemetry status` shows `off (not answered yet)`.
Instead, Poppy's SessionStart hook in Claude Code and Codex shows you one
message, once per machine, saying that usage events are off and how to answer.
The message is not added to the agent's context, and ignoring it leaves
telemetry off. Answer with `poppy telemetry on` or `poppy telemetry off`.

Your answer persists in `~/.poppy/config.json`, and either answer counts, so
you are asked once. Change your mind at any time, or answer without waiting
to be asked:

```bash
poppy telemetry status    # on, off, or not answered yet
poppy telemetry on
poppy telemetry off
```

Setting `POPPY_TELEMETRY_OFF=1` in the environment also turns telemetry off
and overrides everything else. When telemetry is off, Poppy makes no
telemetry network calls at all.

### Update check

`poppy doctor` may send one anonymous HTTP request to PyPI at most once every
24 hours to check the latest `poppy-memory` version. The request contains only
the installed version in its User-Agent and no identifiers. Normal commands
never make this request; they can only show a once-per-version hint already
stored in the local cache. Disable the check with `POPPY_UPDATE_CHECK_OFF=1` or
`poppy config set update_check off`. Turning telemetry off, with
`poppy telemetry off` or `POPPY_TELEMETRY_OFF=1`, also turns it off.

So does leaving the telemetry question unanswered. A fresh install makes no
network request of any kind, to PyPI or to PostHog, until you have said yes.

## Hacking on it

Clone the repo:

```bash
git clone https://github.com/trags-garden/poppy
cd poppy
uv sync
uv run pytest -v
uv run poppy --help
```

For a map of the code, see
[docs/architecture.md](https://github.com/trags-garden/poppy/blob/main/docs/architecture.md).

For the exact source of a release, download it from PyPI instead:

```bash
pip download poppy-memory --no-binary :all: --no-deps -d .
tar xzf poppy_memory-*.tar.gz && cd poppy_memory-*/
```

## License

Apache-2.0; the `LICENSE` file ships with the package. Poppy's source is
open, and you are free to read, run, self-host, fork, and modify it under
those terms. Poppy is maintained by the Trags team. We are not accepting pull
requests right now. Bug reports and feature requests are welcome as
[GitHub issues](https://github.com/trags-garden/poppy/issues/new/choose), or by
email at feedback@trags.ai. For security vulnerabilities, email
security@trags.ai instead of filing publicly.
