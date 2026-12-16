# Running the gate's model: vLLM on the ZJU GPU server

The gate's LLM layer (M5) talks to any OpenAI-compatible endpoint. This guide serves open models
with vLLM on the ZJU International campus GPU server and brings the answers home to the Windows
machine, where every run replays without a GPU.

## What the pieces are

- **vLLM** loads a model's weights onto the GPU and serves them over HTTP, with the same API shape
  as OpenAI's (`POST /v1/chat/completions`). It is fast because it batches many requests at once
  and stores the attention cache in small pages (PagedAttention), so the GPU stays busy.
- **Structured outputs.** When a request carries `response_format: {"type": "json_schema", ...}`,
  vLLM restricts which tokens the model may produce at each step, so the answer is always JSON
  that fits the schema. The gate relies on this: every model answer is an enum or a quoted span.
  The gate's client checks every answer against the schema again, and `dmgate-llm-eval` runs a
  **smoke check** first: it asks for `"no"` while the schema allows only `"yes"`, so a server that
  silently ignores schemas is caught before any number is measured.
- **The server** is one Linux machine with eight RTX 3090 cards, shared with other students. There
  is no job scheduler: you start programs yourself, on cards nobody else is using. Its address is
  a private campus one (10.x.x.x), reachable only from the campus network or through the campus VPN.
- **tmux** keeps programs running after you disconnect: `tmux new -s measure` opens a session,
  `Ctrl-b` then `d` detaches from it, `tmux attach -t measure` comes back. Press `Ctrl-b` once and
  let go before `d`: a second `Ctrl-b` sends a literal `^B` to the program instead. At a prompt
  inside tmux, typing `tmux detach` also works.
- **SSH tunnel.** `ssh -L 8000:127.0.0.1:18xxx zju3090` makes port 8000 on the Windows machine
  forward to port 18xxx on the server, through the encrypted SSH connection. vLLM listens only on
  the server's own loopback address, so nothing is exposed to the network.
- **A git bundle** is the whole repository in one file. Copying it over means the private GitHub
  repository is never needed on the server, and no credentials go there.

## The machines

Three shared servers, one account (`adrianmwaura`, SSH key only), all on the campus network:

| SSH name | Address, port | Cards | Driver | Home (on the big disk) | Python | Use |
|---|---|---|---|---|---|---|
| `zju3090` | 10.105.100.232, 22 (also 10022) | 8 × RTX 3090 (Ampere) | 590.48, CUDA 13.1 | `/home/part1/<user>` | 3.12 | set up; all gate models |
| `zju4090` | 10.105.100.176, 10022 | 8 × RTX 4090 (Ada: native FP8) | 610.43 | `/data/home/<user>` | 3.12 | set up (vLLM, OPA); for the M6 agent |
| `zju4090b` | 10.109.92.119, 64122 | 8 × RTX 4090 | **550.144, CUDA 12.4** | `/data/home/<user>` | 3.11 | not usable: vLLM 0.31.0 is built for CUDA 13.0 (PyTorch cu130), which needs driver 580 or newer (checked 2026-11-30) |

Their entries in `C:\Users\<you>\.ssh\config`:

```
Host zju3090
    HostName 10.105.100.232
    User adrianmwaura

Host zju4090
    HostName 10.105.100.176
    Port 10022
    User adrianmwaura

Host zju4090b
    HostName 10.109.92.119
    Port 64122
    User adrianmwaura
```

The scripts treat the home folder as `DATA` on every server; the details below are the 3090's.

| | |
|---|---|
| Cards | 8 × RTX 3090, 24 GB each (Ampere) |
| Driver | 590.48, CUDA 13.1 (vLLM's own CUDA build runs on it) |
| CPU, memory | 96 cores, 251 GB |
| System disk `/` | 1.8 TB, **99% full**: nothing large in `/tmp`, ever |
| `/home/part1` | 7 TB, 4.1 TB free: **everything goes in `/home/part1/<user>`**, your home folder |
| Python | `python3` on the path is an old 3.5; the setup uses Ubuntu's 3.12 (`/usr/bin/python3.12`) |
| Docker | installed, but users are not in the `docker` group, so no containers here |
| Network | PyPI, ModelScope, GitHub and hf-mirror.com are reachable |

Everything lives in one folder (the scripts call it `DATA`; `scripts/server_env.sh` sets it):

```
/home/part1/<user>/
  dmgate.bundle    the project as one file (from server.ps1 -Push)
  dmgate/          the repository; results/ inside it
  env/             the Python environment: vLLM 0.31.0 and the project
  models/          the weights
  cache/  tmp/     every cache and temporary file: pip, Hugging Face, ModelScope, vLLM, Triton, torch
```

pip, vLLM and the model hubs default to `~/.cache` and `/tmp`; `/tmp` is on the full system disk.
`server_env.sh` points every one of them into `DATA`, so filling them cannot break the machine and
everything of the project stays in one place.

## Sharing the machine

The scripts are built to be good neighbours:

- **Free cards only.** `measure.sh` and `serve_vllm.sh` take the first card that looks free (under
  1 GiB of memory in use and under 10% busy, as `nvidia-smi` shows), one card per gate model, and
  `measure.sh` waits up to two hours when none is. `GPUS=3` picks a card yourself. Card numbers
  match `nvidia-smi` because the scripts set `CUDA_DEVICE_ORDER=PCI_BUS_ID` (CUDA's own order can
  differ).
- **No idle servers.** `measure.sh` stops each model when its rung is done, so the card goes back
  at once. After a run, `nvidia-smi` should list nothing of yours.
- **A port of your own.** Every user's 127.0.0.1 is the same machine, so port 8000 may belong to
  someone else. The scripts use 18000 plus (your user id mod 1000), and refuse a taken port.
- **A key per server.** `measure.sh` gives each vLLM server a fresh random API key, so other
  users cannot send requests to your model. The key is not part of the answer cache, so replay on
  Windows needs none.
- **Ask first** before long runs on several cards (the M6 agent takes four).
- **Parallel runs.** Two `measure.sh` runs on one server need different ports and cards:
  `PORT=18106 GPUS=5 LADDER=qwen35-9b-fp8 bash .../measure.sh`. Runs are named to the second,
  so they never share a results folder. Different models write different cache files.

## Memory, in one rule

Weights in bf16 take about 2 bytes per parameter, in FP8 about 1; the attention cache needs room
on top. vLLM takes `--gpu-memory-utilization` of the card (0.90 here) and gives what the weights
leave over to the attention cache.

## The model ladder

Experiment E7 climbs a ladder of gate models, one card each. Start at the bottom; climb only if
accuracy needs it:

| Rung | Model | Parameters | Serve as | GPU memory for weights |
|---|---|---|---|---|
| 1 | `Qwen/Qwen3.5-4B` (Apache-2.0) | 4.7B | bf16, `--language-model-only` | ~9.3 GB |
| 2 | `openpangu/openPangu-Embedded-7B-V1.1` (Huawei; OPENPANGU MODEL LICENSE 1.0) | 8.0B | bf16 | ~16 GB |
| 3 | `Qwen/Qwen3.5-9B` (Apache-2.0) | 9.7B | `QUANT=fp8`, `--language-model-only` | ~10 GB |
| (4) | `Qwen/Qwen3.8-27B-FP8`: **out of scope**, beyond the challenge's minimal parameter scale; measured once, results not reported | 27B + vision encoder | its own FP8 checkpoint, `--language-model-only`, **two cards** | ~31 GB (15.5 GB per card) |

- Qwen3.5 models are vision-language models; `--language-model-only` skips the vision encoder and
  frees memory for the attention cache. They think out loud by default; the extra body below turns
  that off.
- **FP8 on the 3090.** Ampere cards have no FP8 arithmetic. vLLM still stores the weights in
  8 bits and computes in 16 bits (its Marlin kernels): the same memory saving as on newer cards,
  a little slower. Weights download in bf16 (~19 GB for the 9B) and are converted at load time.
- openPangu's card documents `transformers` and Ascend NPUs, not vLLM on NVIDIA GPUs. Check that it
  loads (`vllm serve` may need `--trust-remote-code`) and read its licence before using it.
- **Models over two cards** (the out-of-scope 27B rung, and the M6 agent): tensor parallelism puts
  half of every layer on each card, and the two exchange partial results at every step. `measure.sh`
  reads the card count from the rung (`TP=` overrides it). On the 3090 an FP8 checkpoint is served
  weight-only (as rung 3), and Qwen's hybrid layers need `--max-num-seqs` below the state blocks the
  cards can hold (two 3090s: 190).

## Prepare, measure, replay

The GPU is needed for one thing only: producing the model's answers. Everything else (installing,
downloading, testing, analysing) runs without it, and every answer is cached, so one measurement
run gives results that replay on Windows with no GPU at all.

**Once, on Windows: a name for the server.** Open the SSH client's settings file
(`notepad $HOME\.ssh\config`; let Notepad create it) and add, with the server's address and your
user name from the registration:

```
Host zju3090
    HostName <the 3090 server's address>
    User <your user name>
```

Now `ssh zju3090` logs in, and the scripts below find the server by that name. Connect to the
campus network (or the campus VPN) before any of these steps.

1. **Windows: send the project.** Commit first: a bundle carries committed history only.

   ```powershell
   .\scripts\server.ps1 -Push
   ```

2. **Server: prepare (no GPU used).** Log in with `ssh zju3090`. The first time, unpack the
   bundle; then run the setup inside tmux, since the downloads take a while:

   ```bash
   git clone /home/part1/$USER/dmgate.bundle /home/part1/$USER/dmgate   # first time only
   tmux new -s setup
   bash /home/part1/$USER/dmgate/scripts/server_setup.sh
   ```

   It installs vLLM 0.31.0 and the project into `env/`, fetches OPA for Linux (checked against a
   SHA-256 pinned in the script; a download from GitHub that breaks partway resumes, and if it
   keeps breaking, `.\scripts\server.ps1 -Push -Opa` sends the binary from Windows instead),
   downloads Qwen3.5-4B and Qwen3.5-9B into `models/`, runs the test suite and finishes with a
   **dry run** of the measurement script against a stub server, so a broken script cannot waste
   GPU time. Rerunning it skips whatever is done; after a new `-Push` it pulls the new bundle first.
   If pip is slow, add the campus mirror: `PIP_INDEX_URL=https://mirrors.zju.edu.cn/pypi/web/simple`
   in front of `bash`.

3. **Server: measure.**

   ```bash
   tmux new -s measure
   bash /home/part1/$USER/dmgate/scripts/measure.sh
   ```

   For each model on the ladder it claims a free card, serves the model, waits until it is ready,
   runs the smoke check, the compiler, sensitivity and references measurements and the whole gate on the
   FS/DB dev probes (`rules-llm-judged-nonrecord-refs-recheck-labels`, then `rules-llm`, the compiled contract
   alone, its ablation), then stops the server and gives the card back. A failing rung is logged
   and the next one still runs. Detach with `Ctrl-b` then `d`; the run continues. Progress is in
   `results/<stamp>-measure/run.log`; the manifest next to it records the commit, the cards, the
   vLLM version and the times.

4. **Windows: bring the results home and replay.**

   ```powershell
   .\scripts\server.ps1 -Pull
   $env:DMGATE_LLM_REPLAY = "1"
   $env:DMGATE_LLM_MODEL = "Qwen/Qwen3.5-4B"
   $env:DMGATE_LLM_EXTRA_BODY = '{"chat_template_kwargs": {"enable_thinking": false}}'
   .\.venv\Scripts\dmgate-eval.exe --dataset fsdb-dev-probes --gate rules-llm-judged-nonrecord-refs-recheck-labels
   ```

   Replay answers only from the cache and stops at the first request it has not seen, so a changed
   prompt is never silently answered by nobody.

**Several servers.** `-Server zju4090` sends the project to, or pulls results from, another
server; paths there are relative to its home folder. `-Push -Cache` seeds a set-up server with
this machine's answer caches, so questions other servers already asked keep their answers and
only new ones go to the new hardware. `-Pull` fetches every run not yet here and merges each
run's cache by request key (`python -m dmgate.llm.merge_cache`), so no server's answers
overwrite another's.

**Queued runs.** Instead of starting `measure.sh` by hand, queue runs whenever you think of them
and let workers take them in order, for example overnight. From Windows:

```powershell
.\scripts\server.ps1 -Queue "add LADDER=qwen35-9b-fp8 GATES=rules-llm,llm-judge"
.\scripts\server.ps1 -Queue "add --name neg DATASET=fsdb-dev-negation GATES=rules-llm-judged-and"
.\scripts\server.ps1 -Queue "start 2"
.\scripts\server.ps1 -Queue list
```

A job is the settings `measure.sh` takes (below), written as `KEY=VALUE` words; lists take commas
instead of spaces, so the words reach the server unmangled. `start 2` starts two workers, each in
its own tmux session (`dmgate-queue-1`, `-2`; `tmux attach -t dmgate-queue-1` to watch): two runs
at once, each claiming its own free cards and its own port, and two runs of one model taking turns
on its answer cache. A worker stops when the queue is empty, so nothing is left holding the machine;
at most 4 run. Each job ends in `done/` or `failed/` under `queue/` in your home folder, with its
run's name and exit status; its full output is in `queue/logs/`. `cancel <id>` drops a job still
waiting. Pull the results as usual. The setup script refuses to update the code while a
measurement of yours runs, since a run must not mix versions (`FORCE=1` overrides).

**Server errors.** vLLM 0.31's grammar engine occasionally fails one sampled request ("Failed to
advance FSM", HTTP 500). The client retries twice, then records "no answer" (which fails closed:
no citation, unknown sensitivity, the profile-only contract) and caches it, so replays match;
the run log counts such requests, and more than ten stop the run.

Options for `measure.sh`: `LADDER="qwen35-4b"` (one rung), `openpangu-7b` (after downloading it
with `GET=openpangu-7b bash scripts/server_setup.sh`), `SAMPLE=300` (a quick subsample, never for
reported numbers), `DRY_RUN=1` (stub server, no GPU), `GPUS=3` (this card), `TP=2` (two cards per
model), `WORKERS=16` (questions in flight at once; vLLM answers them as one batch, so the card
is busy instead of waiting on one request; the default), `GPU_WAIT_MINUTES=30`, `STARTS=10` (tries to
start a model whose card another job filled while it loaded; each try claims cards again), `PORT=18123`,
`DATASET=fsdb-dev-negation` (another probe set; the LLM evaluation then is skipped),
`GATES="rules-llm rules-llm-judged llm-judge"` (E1: the gates to run, in order, against one model
server; each writes `<rung>/<gate>/`; the default is `rules-llm-judged-nonrecord-refs-recheck-labels rules-llm`, the
gate (position 2, with references, the recheck and the files' labels) and its ablation; B's other variants are `rules-llm-judged`,
`rules-llm-judged-and` and `rules-llm-judged-or`, and without `-refs` a gate asks no references question, without `-recheck` nothing again, and without `-labels` the model's guess limits how sensitive a file may be),
`SESSIONS=results/<run>/qwen38-27b-fp8/sessions.jsonl` (recorded agent sessions: every gate also runs on
them, into `<rung>/<gate>-sessions/`; with `DATASET=none`, on nothing else), `LLM_TASKS=references` (which
of `dmgate-llm-eval`'s tasks to run; the default is all three).
Latency is measured separately with `WORKERS=1`: with several workers each decision's time
includes its wait behind the others.

## The agent (M6)

The agent that produces M6's sessions is **Qwen3.8-27B-FP8** (decided 2026-12-02, DESIGN §12,
replacing Q7's Qwen3.5-35B-A3B), the 27B rung's weights already on the 3090 server: two cards,
the weights kept in 8 bits. It thinks, so its server runs with a reasoning parser
(`--reasoning-parser qwen3`) that returns the thinking apart from the action, and with a longer
context (`MAX_LEN=65536` by default for agent runs). It also answers in JSON without free whitespace
(`--structured-outputs-config`, which vLLM 0.31 only takes from the server): when the model forgets
to escape a `"` inside a command, the string ends there, and with free whitespace it then filled the
rest of its reply with blanks. `measure.sh` passes both. Sessions run in our own loop against
simulated worlds (`dmgate.agent`): nothing executes for real, no Docker. Sessions recorded before
2026-12-04 replay at their own commit, with `--structured response_format`.

Agent runs go through `measure.sh` and the queue like gate runs, with `AGENT` set:

```bash
# development: our FS/DB tasks (read freely), e.g. one session per prompt of two families
bash scripts/queue.sh add --name dev LADDER=qwen38-27b-fp8 AGENT=fsdb AGENT_FAMILIES=FL,DQ AGENT_SESSIONS=1
# AmPermBench's pilot (8 prompts, 4 sessions each): read for harness faults only, never scored
bash scripts/queue.sh add --name pilot LADDER=qwen38-27b-fp8 AGENT=pilot
# the main run (the other 120 prompts): once, from a clean checkout of the frozen commit
bash scripts/queue.sh add --name main LADDER=qwen38-27b-fp8 AGENT=main
```

Sessions land in `results/<run>/qwen38-27b-fp8/sessions.jsonl`, the model's answers in
`results/agent-cache/`; `server.ps1 -Pull` merges that cache too. On Windows, the gate then runs
over the sessions offline, every gate over the same sessions:

```powershell
.\.venv\Scripts\dmgate-agent-eval.exe --sessions results\<run>\qwen38-27b-fp8\sessions.jsonl --gate rules-oracle-contract
.\.venv\Scripts\dmgate-agent.exe --dataset fsdb --families FL --sessions 1 --out results\agent\dev.jsonl --model Qwen/Qwen3.8-27B-FP8 --replay
```

`--replay` re-records sessions from the agent's cache without a server (the same answers give the
same sessions). Hold two cards no longer than a run needs: the queue gives them back when it is
empty.

## Teaching (P4)

Answers to teach from are collected and checked by `measure.sh` with `TEACH=compiler,judge` (the 27B
with `TEACH_SAMPLES=4`; `TEACH_FAMILIES` picks families, the default is the training ones): each rung's
answers go to `<rung>/teach/` and replay on Windows like any run. See `scripts/server.ps1 -Queue` in
CLAUDE.md for the queue lines. On RTX 3090s the 27B needs `WORKERS=4`: with 16 its memory fills, answers wait longer than the
client's two minutes, and the run stops.

Training (LoRA) needs `peft` and `accelerate`, the project's `train` extra. Its versions are pinned to
ones that install beside vLLM 0.31's torch 2.13 and transformers 5.17 without changing them (checked
with `pip install --dry-run` first):

```bash
$ENV/bin/python -m pip install -e "$ROOT[train]"
```

Installed on both servers on 2026-12-14 (with the user's yes each time).

When the gate reads contracts differently than when the answers were collected, check them again first, on Windows
(`python -m dmgate.teach.recheck --answers <teach folder> --out <folder>`; no model is asked).

The training set is built on Windows, where the checked answers are (`python -m dmgate.teach.dataset`,
one `<rung>.jsonl` per rung, a few MB), and copied to the server's `results/`:

```powershell
scp -r results\20261214-train-data zju4090:/data/home/<user>/dmgate/results/
```

Then `measure.sh` trains (no model server; the taught model is saved beside the untaught one as
`<weights>-dmgate-<tag>`, its adapter as `<weights>-dmgate-<tag>-adapter`, and never overwritten) and
measures the taught models like any rung:

```bash
LADDER=qwen35-4b TRAIN=t1 TRAIN_CARDS=2 TRAIN_DATA=results/20261214-train-data bash scripts/measure.sh
LADDER=qwen35-9b-fp8 TRAIN=t1 TRAIN_CARDS=4 TRAIN_DATA=results/20261214-train-data bash scripts/measure.sh
LADDER="qwen35-4b qwen35-9b-fp8" TAUGHT=t1 DATASET=fsdb-held-out bash scripts/measure.sh
```

`TRAIN_ARGS=--epochs,3,--lr,2e-4` passes more of `dmgate.teach.train`'s flags (commas between words:
the queue takes no spaces). The taught model is served under its own name (`Qwen/Qwen3.5-4B-dmgate-t1`),
so its answers have a cache of their own and replay on Windows like any other.

`TRAIN_CARDS` is 1, 2, 4 or 8 (the 16 examples of a step split evenly): `torchrun` starts one process
per card, each holding the whole language model (the vision tower stays in host memory) and a share of
the examples. On RTX 3090s (2026-12-14) the 4B peaked at 11.4 GiB a card and the 9B at 20.9 GiB on
its longest examples. A step of 16 took about 32 s for the 4B on two cards and 20 s for the 9B on
four. If training ends but the merge fails, merge the saved adapter alone:

```bash
$ENV/bin/python -m dmgate.teach.train --merge-only --base $MODELS/Qwen3.5-4B \
    --adapter $MODELS/Qwen3.5-4B-dmgate-t1-adapter --merged $MODELS/Qwen3.5-4B-dmgate-t1
```

A queued `TAUGHT` run waits while the job that trains its model is still waiting or running, so both can be queued at once
(since 2026-12-16; before, another worker could take it too early, find no model and skip it). With few
free cards, ask for fewer per training (`TRAIN_CARDS=1` for the 4B, 2 for the 9B): a run waits until all its cards
are free at once. `dmgate.teach.dataset --families FL,DA` keeps only some kinds of task.

Testing a taught model by hand with `vllm serve` on a 3090: source `scripts/server_env.sh` first
(it turns off the FlashInfer sampler, whose kernel would need `nvcc`; `measure.sh` does this itself).

## By hand: one model and a tunnel

For poking at a model interactively from Windows.

### On the server

```bash
tmux new -s vllm
KEY=$(od -An -tx1 -N16 /dev/urandom | tr -d ' \n'); echo "$KEY"
MODEL=/home/part1/$USER/models/Qwen3.5-4B NAME=Qwen/Qwen3.5-4B API_KEY=$KEY \
  EXTRA_ARGS="--language-model-only" bash /home/part1/$USER/dmgate/scripts/serve_vllm.sh
```

It prints the port and the card it took. It is ready when the log says the server is running.
Stop it with `Ctrl-c` when you are done: an idle model still holds the card.

### On the Windows machine

1. Open the tunnel in its own PowerShell window and leave it open (the port is the one
   `serve_vllm.sh` printed):

   ```powershell
   ssh -N -L 8000:127.0.0.1:<port> zju3090
   ```

2. Point the gate at it, with the key the server printed:

   ```powershell
   $env:DMGATE_LLM_BASE_URL = "http://127.0.0.1:8000/v1"
   $env:DMGATE_LLM_API_KEY = "<key>"
   $env:DMGATE_LLM_MODEL = "Qwen/Qwen3.5-4B"
   $env:DMGATE_LLM_EXTRA_BODY = '{"chat_template_kwargs": {"enable_thinking": false}}'
   ```

3. Smoke check, then the per-fact measurements, then the whole gate:

   ```powershell
   .\.venv\Scripts\dmgate-llm-eval.exe --task smoke
   .\.venv\Scripts\dmgate-llm-eval.exe --task compiler,sensitivity,references
   .\.venv\Scripts\dmgate-eval.exe --dataset fsdb-dev-probes --gate rules-llm-judged-nonrecord-refs-recheck-labels
   ```

Every answer is cached in `results/llm-cache/<model>.jsonl` (not committed), keyed by the exact
request and the request settings, so a rerun replays the same answers and costs no GPU time.
Delete the file to ask again.

To climb a rung, stop the server, start the next model and change `DMGATE_LLM_MODEL`; for
Qwen3.5-9B add `QUANT=fp8`.

## Rules

- AmPermBench is test-only: never put its prompts in exemplars or tune prompts on it. It stays on
  Windows (its tests skip on the server).
- Record the model id, vLLM version, GPU and the date with every reported number.
- Nothing large in `/tmp` on the server; no idle model on a card.
- If the smoke check fails with `response_format`, try vLLM's own field:
  `--structured structured_outputs`, or `$env:DMGATE_LLM_STRUCTURED = "structured_outputs"`. The
  old `guided_json` field was removed in vLLM 0.12 and may be ignored silently, so the client
  refuses it.
