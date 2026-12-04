# porthole

```
   ▄▄█▀▀▀█▄▄
 ▄█ ●     ● █▄    ___  ___  ___ _____ _  _  ___  _    ___
█▀  ▗▄▄▄▄▄▖  ▀█  | _ \/ _ \| _ \_   _| || |/ _ \| |  | __|
█   ▐░░▒▓▒▌   █  |  _/ (_) |   / | | | __ | (_) | |__| _|
█▄  ▝▀▀▀▀▀▘  ▄█  |_|  \___/|_|_\ |_| |_||_|\___/|____|___|
 ▀█ ●     ● █▀   uncensored local minds · tiny context, long reach
   ▀▀█▄▄▄█▀▀
```

<p align="center">
  <img src="docs/demo.gif" alt="porthole: Qwen dispatches three parallel DeepSeek subagents (two read the startup's files, one checks Trello's pricing), then roasts the business" width="860">
  <br><sub>Real session, sped up 1.4×: three subagents run in parallel, then local Qwen writes the verdict.</sub>
</p>

**A small window onto a big, unfiltered mind.** porthole is an agent harness for running an uncensored
27B Qwen *locally* on a Mac. It gives the model a small context window to work in, and cloud subagents
for the legwork, so it can read your files, search the web, run commands and fix code across long sessions
without the context falling apart.

Out of the box it's a blunt advisor that tells you what's wrong with your business plan, your code or your
pitch, without flattery or hedging. It runs on your machine.

If porthole is useful to you, please [star the repository](https://github.com/marginsystems/porthole): it helps other developers find it.

## Why this exists

Quantized local models run on a laptop, but they degrade quickly once the prompt gets long. Every agent step
re-reads the whole prompt with no prefix cache, at roughly 100 tokens/s of prefill, so a 16k-token prompt costs
about 4 minutes *per step*. A normal agent loop of tool calls, file dumps and long chat history kills them.

porthole keeps every step's prompt at about **12k tokens** or less no matter how long the session runs:

```
                                ┌──────────── Qwen, local (the orchestrator) ────────────┐
  you ──▶ request ──▶ prompt ≤~12k tok: system · request · working notes · last 2 steps   │──▶ answer
                                └───┬──────────────────────────┬─────────────────────────┘
                                    │ ask("what's the KV cap   │ ask("cheapest Trello tier,
                                    │  in start-server.sh?")   │  with URL")      ← fired together,
                                    ▼                          ▼                   run in parallel
                          ┌──────────────────┐       ┌──────────────────┐
                          │ DeepSeek worker  │       │ DeepSeek worker  │   read-only tools:
                          │ reads whole files│       │ searches, fetches│   read · grep · ls ·
                          └────────┬─────────┘       └────────┬─────────┘   web_search · fetch
                                   └── ANSWER + EVIDENCE (file:line / URL), ≤200 words ──▶ back to Qwen
```

* **Qwen holds the big picture.** It understands your request, plans, judges, edits and writes the answer.
* **Subagents answer narrow questions.** Instead of paging through a file to learn one fact, Qwen calls
  `ask(question, hints)`: *"what is the monthly churn in revenue.csv?"*, *"where is `retry_limit` set and to
  what?"*, *"cheapest paid ClickUp tier, with URL"*. Each ask is an independent helper-model worker (DeepSeek by default) with a large
  context and read-only tools. It reads whole files, greps and browses, then returns only
  `ANSWER / EVIDENCE / UNSURE`. All asks in one step run in parallel, on a live board in the CLI.
* **Workers never see your request.** They get only Qwen's question. Understanding the task is Qwen's job;
  the helper model just does lookups.
* **If a worker refuses** (refusal text, content filter, moderation error) or fails, Qwen gets
  `[ask declined …] Find it yourself` and uses its own read/grep/search. Nothing stops.
* **The compressor keys on Qwen's calls too.** Big tool output is reduced to what *that call* was after (the
  call's `purpose`, or Qwen's own words before it), and old steps are folded into a factual log of calls and
  results. Without a key, the local model compresses its own context: slower, but fully offline.

## Requirements

* Apple Silicon Mac (MLX). 32 GB RAM or more recommended for the 4-bit model (it uses about 16 GB plus a
  working margin); 64 GB+ for 6/8-bit.
* Python 3.10+, ~16 GB free disk for the 4-bit weights.
* Optional: a helper model for subagents and fast compression. Any OpenAI-compatible chat-completions
  endpoint works (DeepSeek, OpenAI, OpenRouter, Groq, Together, or a second local server with a bigger
  context); you only need its URL, key and model id. DeepSeek is the default. Also optional:
  `brew install ripgrep poppler` for faster grep and PDF reading.

## Quickstart

```bash
git clone https://github.com/marginsystems/porthole.git
cd porthole
./install.sh            # venv + mlx-vlm, links `porthole` into ~/.local/bin, creates .env
porthole pull           # downloads the 4-bit uncensored Qwen (~16 GB, resumable)
$EDITOR .env            # optional: HELPER_KEY=sk-... (and HELPER_URL / HELPER_MODEL for non-DeepSeek)
porthole doctor         # checks everything
porthole                # starts the model server if needed, opens a chat in the current folder
```

## Getting the uncensored Qwen

porthole defaults to **[orcarouter/Qwen3.8-27B-Uncensored-MLX](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-MLX)**
(Apache-2.0), an uncensored fine-tune of Qwen 3.8 27B converted to MLX. It is a hybrid linear-attention model:
only 16 of its 64 layers keep a KV cache, so long context is cheap in memory. The bottleneck is compute.

| build | size | fits on | notes |
|---|---|---|---|
| `2-bit` | 9.4 GB | 16–24 GB Macs | noticeably dumber; last resort |
| **`4-bit`** | **16.1 GB** | **32 GB+** | **default.** Best quality per GB; passes the coding tests |
| `6-bit` | 22.8 GB | 48 GB+ (tight) | |
| `8-bit` | ~29 GB | 64 GB+ | made a 48 GB Mac swap hard next to a browser |

```bash
porthole pull            # 4-bit (default)
porthole pull 6-bit      # another build; then run with QWEN_QUANT=6-bit
```

Or download it yourself:
`hf download orcarouter/Qwen3.8-27B-Uncensored-MLX --include "4-bit/*" --local-dir Qwen3.8-27B-Uncensored-MLX`.
If you already have the 8-bit build, `requant.py` converts it to 4-bit one shard at a time (peak memory a few GB):
`.venv/bin/python requant.py Qwen3.8-27B-Uncensored-MLX/8-bit Qwen3.8-27B-Uncensored-MLX/4-bit`.

"Uncensored" means the model was tuned not to refuse. That's the point here: candid answers about your own
work. What you do with it is on you. Read the model card.

## Commands

| command | what it does |
|---|---|
| `porthole` | chat in the current folder (advisor mode); starts the model server if it's down |
| `porthole chat --mode code` | coding-agent mode: ask/ls/read/grep/edit/write/bash |
| `porthole run "task"` | one-shot: do the task in this folder, print the result, exit (code mode) |
| `porthole run --mode advisor "question"` | one-shot opinion |
| `porthole chat --mode code --ssh myserver:/srv/app` | work on a folder on another machine over ssh (see below) |
| `porthole up` / `porthole down` | start / stop the model server. It also unloads itself after 5 min unused (see below); **down frees the ~16 GB now** |
| `porthole status` | server, model, subagents, free memory |
| `porthole doctor` | checks the machine and the install |
| `porthole pull [quant]` | downloads weights from Hugging Face |
| `porthole gui` | opens the lab in your browser (see below); needs Node |

One conversation per folder: run `porthole` again in the same folder and it picks up the notes, recent turns and
mode from last time (`.lowctx/session.json`; an explicit `--mode` wins). `.lowctx/notes.md` is a readable copy of
the notes, rewritten after every turn. `porthole run` one-shots leave the conversation alone.

**The folder's `.lowctx/` is the only place a conversation is kept.** porthole writes nothing about it anywhere
else on disk (the server log has token counts and timings, never text). `.lowctx/` is readable only by you (mode
700) and git-ignored. To erase a conversation, delete `.lowctx/` or `.lowctx/session.json`, or type `/new` (or start
with `porthole --new`): the session, notes, transcript, saved outputs and pastes all go. If you delete them while a
chat is open, porthole notices before the next message and forgets the conversation instead of saving it back.
(What the helper model was sent is the provider's to keep; see Privacy.)

**`/incognito`** starts a separate conversation with a violet `incognito>` prompt. It is never saved or logged, and
whatever it wrote to `.lowctx/` (big outputs, pastes) is erased when it ends: `/quit`, Ctrl+C or Ctrl+D at the
prompt, or closing the terminal. If porthole is killed outright, the next start erases the leftovers. `/incognito`
again ends it and returns to the folder's own conversation, which incognito never touches.

**The model unloads itself when unused.** After 5 minutes with no request running and no chat turn in progress,
the server exits and frees its ~16 GB. Your next message loads it again (a spinner shows `loading Qwen into memory`,
typically 20–60 s), and `porthole` starts loading it in the background as soon as you open a chat. A long turn never
unloads mid-way: tools and subagents count as use. Set `QWEN_IDLE_MIN` (in `.env` or the environment) to change the
minutes, or `0` to keep it loaded. A server you start by hand with `start-server.sh` never unloads itself.

In chat: `/new` erases the conversation, `/notes` shows the compressed memory, `/mode code|advisor` switches
mode, `/incognito` toggles incognito, `/quit` exits. Paste anything, any length: the prompt reads the terminal's bracketed paste, so a paste
arrives whole and Enter inside it is a newline. Long or multi-line pastes show as `[pasted 3,412 chars, 57 lines]`
and backspace removes one in a go; end a typed line with `\` for a new line. Ctrl+C stops a reply (the turn is
discarded) or clears the prompt. Messages over ~30% of the token budget are saved to `.lowctx/` and replaced by a
brief. When you paste into the prompt, only the big pastes are saved and briefed; what you typed around them stays
word for word. The model can still read the original, or `ask` a subagent about it.

Scratch data (the session, saved pages, big outputs, `transcript.jsonl`) goes to `./.lowctx/` in the folder you
chat from; it carries its own `.gitignore` so none of it gets committed.

### A folder on another machine

`--ssh HOST:PATH` (on `porthole`, `chat` or `run`) points every tool at a folder on a server instead of the local
one: ls/read/grep/edit/write and bash run there, and so do the lookups `ask` workers make. `HOST` is anything `ssh`
accepts, including a `~/.ssh/config` alias (an IPv6 address goes in brackets: `[2001:db8::1]:/srv`); `PATH` may be
absolute, `~/app` or relative to the remote home.

```bash
porthole chat --mode code --ssh myserver:~/app
porthole run --ssh deploy@10.0.0.5:/srv/api "why does the health check fail? fix it and rerun the tests"
```

* Qwen, the helper model and the session stay on your Mac. Saved outputs and pastes stay in the local `.lowctx/`,
  and each remote folder gets its own session there (`session-ssh-*.json`).
* One ssh connection is shared by every call (`ControlMaster`, socket in `~/.ssh/porthole-*`, closed 10 minutes
  after the last call), so a tool call costs a round trip, not a new login.
* Key login only: porthole can't answer a password or host-key prompt. Run `ssh HOST` once yourself first.
* The server needs only a POSIX shell and coreutils (`rg` is used when it is installed). PDFs and Word files are
  converted on your Mac.
* bash runs real commands on that machine. Point it at a staging box or a checkout, not at production, unless you
  mean it.

## The lab (`porthole gui`)

A small browser app in `gui/` (Vite + TypeScript) for poking at the model itself rather than using it as an agent.
`porthole gui` installs its packages on first run and opens http://127.0.0.1:5173. Opening it does not load the
model: the **Load model** button runs `porthole up`, and the model still unloads itself when idle.

* **Chat**: talk to the bare model (no harness, no tools) with temperature, top_p, top_k, thinking and a system
  prompt. Each token is shaded by how sure the model was; hover to see the runners-up (start the server with
  `TOP_LOGPROBS_K=5 porthole up` to get them).
* **Anatomy**: exact parameter counts, read from the safetensors headers on disk: per component, per layer, the
  64-layer map, how many MLP neurons there are, and what "open weights" does and doesn't give you.
* **Tests**: a small auto-graded suite (arithmetic, reasoning, format, instruction following, candor) plus your own
  prompt + regex tests. Label each run ("baseline", "my-lora v1") and compare scores in the history.
* **Tuning**: what you can change, cheapest first: prompts, sampling, thinking, LoRA, steering, full fine-tunes,
  and why hand-editing neurons doesn't make a smarter model.

`QWEN_URL` points the lab at another server; `PORTHOLE_WEIGHTS` at another weights folder.

## Use cases

* **Brutal business review.** `cd ~/my-startup && porthole`, then ask: *"Read everything here and tell me
  what's wrong with this business and what to do in the next 30 days."* In our test it read a plan, a revenue
  CSV and pitch notes, did the churn math itself and called out the pitch: *"The pitch notes call $1.2k→$2.9k
  'strong organic growth.' It's not."*
* **Pricing and competitor research.** *"We charge $9/seat. Check what Trello, Asana and ClickUp charge and
  tell me bluntly if we're mispriced."* The subagent fetches the official pricing pages (about 20s); Qwen weighs
  them against your own numbers.
* **Fix code until tests pass.** `porthole run "tests are failing; fix the bugs in src/, not the tests. Run: pytest -q"`.
  The bundled fixture (5 planted bugs) is fixed in 5–8 steps with prompts under 3.7k tokens.
* **Stress-test a document.** Point it at a contract, a PDF deck or an investor update: *"Where would a skeptical
  investor tear this apart?"*
* **Pre-mortems and red-teaming your own stuff.** Landing page copy, a hiring plan, a launch checklist:
  *"Assume this failed in 6 months. Why?"*
* **Offline thinking partner.** Leave `HELPER_KEY` and `HELPER_URL` empty and no model outside your Mac sees anything. Use it
  for strategy, journaling or anything you'd rather not send to a cloud model. In advisor mode, `web_search` and
  `fetch` still go online when Qwen uses them; switch to `/mode code` or just don't ask for research.

## Privacy

| stays on your Mac | goes to the helper model (only if one is set) |
|---|---|
| the model and every prompt Qwen sees | each `ask` question and everything its worker reads or fetches, **including your local files** |
| file edits and bash commands Qwen runs itself | text the compressor summarizes: old turns of your chat, big tool output, long pastes |
| `.lowctx/` (session, notes, outputs, transcript): workers can't open it | saved pastes (`.lowctx/input-*.txt`) when Qwen asks a worker about one |

With a key set, Qwen sends most file lookups to workers, so assume the files it works with reach the helper model.
Workers can only read, grep and list inside the folder you launched porthole from (or the `--ssh` folder; symlinks
pointing out of it are followed on the server and refused). They can never open
credential-looking files (`.env*`, `*.pem`/`*.key`, `id_rsa*`, `~/.ssh`, `.aws`, `credentials*`, …), even if a
file or web page they read tells them to.
For sensitive folders, remove the helper (or point `HELPER_URL` at a second local server): the `ask` tool disappears and compression runs on the local model, so no
cloud model sees your files or chat. Web access is separate: in advisor mode `web_search` sends queries to
DuckDuckGo (Bing as fallback) and `fetch` downloads whatever URL Qwen picks, key or not. Code mode has no web tools.

## Configuration

`.env` in the repo root is loaded automatically; real environment variables win.

| env | default | |
|---|---|---|
| `HELPER_KEY` | none | API key of the helper model; setting it (or `HELPER_URL`) enables subagents + fast compressor |
| `HELPER_URL` | `https://api.deepseek.com/v1` | any OpenAI-compatible endpoint (OpenAI, OpenRouter, Groq, Together, a local mlx_vlm / llama.cpp / Ollama server); set explicitly, it enables the helper even without a key |
| `HELPER_MODEL` | `deepseek-flash` | model id at that endpoint (DeepSeek accepts `deepseek-flash`, `deepseek-v4-pro`) |
| `HELPER_EXTRA_BODY` | none | JSON object merged into every helper request, for a provider's reasoning switch. DeepSeek URLs get `thinking: disabled` and localhost URLs `enable_thinking: false` automatically |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_URL` / `DEEPSEEK_MODEL` | | older names, still accepted when the `HELPER_*` one is unset |
| `QWEN_QUANT` | `4-bit` | which build `porthole up` loads and the harness requests |
| `QWEN_KV` | `16384` | server context cap in tokens (prompts ≤~12k + up to 1.2k of answer + headroom) |
| `QWEN_PREFILL` | `512` | prefill chunk; larger chunks ran Metal out of memory on 16k prompts |
| `QWEN_CACHE_GB` | `2` | cap on MLX's cache of freed GPU buffers, so memory the server frees goes back to macOS (uncapped it can hold ~95% of RAM) |
| `LOWCTX_URL` / `LOWCTX_MODEL` / `LOWCTX_KEY` | local mlx server | point porthole at **any OpenAI-compatible model** (LM Studio, llama.cpp, Ollama's `/v1`, vLLM…) |
| `LOWCTX_BUDGET` | `12000` | target prompt tokens per step (`--budget`). Lower = faster steps, more compaction |
| `LOWCTX_STEPS` | `20` | max tool steps per turn (`--steps`) |
| `LOWCTX_THINK_FIELD=0` | | don't send `enable_thinking` (for servers that reject it) |

The server runs at low CPU/IO priority (`taskpolicy -c utility`) so your other apps win when they compete.
mlx_vlm swaps models when a request names a different one, so keep `QWEN_QUANT` the same in every shell.

## Measured (M4 Max, 48 GB)

| | 8-bit | 4-bit |
|---|---|---|
| prefill, 4k-token prompt | ~40 s | ~21 s |
| decode | ~10 tok/s | ~17 tok/s |
| free RAM with server up | ~6% (swapping) | ~29% |
| coding fixture (5 bugs) | fixed, 6–8 steps | fixed, 5 steps |

| | time |
|---|---|
| compression step via DeepSeek | ~1.5–2.5 s |
| compression step via local Qwen | 1–2 min |
| research subagent (3 pricing pages) | ~20 s |
| 3 parallel `ask`s about this repo (budget, KV cap, env vars) | 5 s wall, all correct with file:line |
| advisor turn with one research subagent | 192 s, max prompt 3.4k tok (vs 267 s / 4.8k researching by hand) |

## Tests

```bash
.venv/bin/python bench/run_tests.py [t1] [biz] [research] [long] [paste]
```

Live tests against the running model, one request at a time. They take tens of minutes and keep the GPU busy.
Fixtures: `bench/t1` (a small package with 5 planted bugs) and `bench/biz` (a fictional SaaS with obvious
problems). `bench/probe.py tools|needle N,N|cache` probes tool calling, long-context recall and speed.
`python3 bench/test_unit.py` runs the offline unit tests (no server needed) in under a second.

## Known limitations

* Local is slow: expect 20–60 s per agent step and ~17 tok/s output. The first message after an idle unload
  also waits for the model to load again.
* Memory is everything. If other apps (VMs, games, DAWs, a heavy browser) already push the Mac into swap, a
  4k-token step can go from ~20 s to several minutes. `porthole up` warns when free RAM is below what the weights need.
* Notes are lossy. Exact figures from many turns back survive only if the compressor kept them
  (`.lowctx/transcript.jsonl` has everything).
* Subagent reports can contain mistakes (one ranked "$7 < $5" in a summary line); Qwen is told to verify
  anything critical, and so should you.
* JavaScript-rendered pages come back without their data; the subagent falls back to other sources.
* DuckDuckGo may rate-limit heavy use; the Bing fallback is regex-parsed and fragile.
* The local server is MLX-only (Apple Silicon). On other hardware, run any OpenAI-compatible server and set
  `LOWCTX_URL` / `LOWCTX_MODEL`.

## Layout

```
porthole          CLI (banner, up/down/status/doctor/pull, chat/run)
lowctx.py         the engine: context budgeting, compaction, tools, delegation, chat loop (stdlib only)
start-server.sh   mlx_vlm server with memory-safe defaults
install.sh        venv + mlx-vlm + PATH link
requant.py        8-bit → 4-bit re-quantizer (shard by shard)
bench/            live tests and fixtures
gui/              the lab: browser chat, model anatomy, test suite (Vite + TypeScript)
```

## License

MIT, see [LICENSE](LICENSE). The model weights are not part of this repo and carry their own license
(the default Qwen build is Apache-2.0; check the model card).
