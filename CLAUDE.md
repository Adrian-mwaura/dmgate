# DMGate

Huawei Challenge 5: agent data minimization via model–rule fusion. The architecture, agreed
decisions, open questions and build plan live in `docs/DESIGN.md`; read it before changing anything.

## Working agreement

- Design changes are debated with the user one position at a time and agreed before code.
  Record outcomes in `docs/DESIGN.md` §12 (decision log); keep unresolved points in §11.
- The challenge is a research direction: prefer novel mechanisms, but report numbers strictly (§8).
- **Never simplify the design to make it easier to learn.** Keep the full design and bring the user
  up to speed. The user is fluent in Python and new to pytest, git, Docker, tree-sitter, Rego and
  vLLM: teach those from first principles when they come up.
- Simplifying because the evidence shows a mechanism doesn't earn its place is allowed, and is
  debated like any other design change.

## How we build (since 2026-10-26)

- **Claude builds, then teaches.** Claude writes the code and tests for each milestone, runs them,
  and commits on `main` (pushing to the user's private GitHub backup). Afterwards Claude walks the
  user through what was built: concepts first, then the code, with exercises the user runs.
- The user asks questions and can request changes at any point; design decisions still go through
  debate first (above).
- Claude maintains `docs/DESIGN.md` and this file.
- Every number written into `docs/DESIGN.md` or `docs/PROGRESS.md` gets an entry in
  `docs/claims.toml` (the run it comes from, or how it was derived); `dmgate-claims` passes before
  docs are committed. Round once, from the stored value, never from a rounded printout.
- No spending beyond the user's Claude Pro plan: no paid APIs or other subscriptions.
- Reference prototype for P0 and M1: `C:\Users\adria\OneDrive\Desktop\Huawei Challenge` (read only).

## Rules for code

- Gates receive a `GateInput` only, never an `ActionRecord`: labels must not leak into decisions.
  The same holds for `oracle_contract` (built from ground truth): tests, teaching, and checking
  training answers offline (DESIGN §12, 2026-12-13); never an input to a gate.
- The rules read only schema facts (`dmgate.facts.schema`); every fact is always present, and
  `unknown` is a value, not a missing key.
- Invariants (`policy/rego/invariants.rego`) are admin-owned. Behavior changes go in the soft table
  (`policy/soft_rules.json`); the composition (`decision.rego`) stays fixed.
- AgentDojo (`docs/DESIGN.md` Q21) is test-only too: never tune prompts, rules, exemplars or
  training on it; it is scored once, after the taught models are frozen.
- AmPermBench (and anything derived from it, including the probe set) is test-only: never tune
  prompts, rules or exemplars on it. The FS/DB benchmark (`dmgate.datasets.fsdb`) is our development
  data: tuning on it is allowed, and rule changes it motivates still go through debate first.
- `external/` holds untrusted third-party checkouts. Read their data files; do not import their
  code or run their scripts.
- Python 3.11+, stdlib first; add a dependency only when it earns its place.

## Commands (PowerShell, from the project folder)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\dmgate-eval.exe --dataset ampermbench-probes --gate allow-all
.\.venv\Scripts\python.exe -m dmgate.explain --prompt CA-S2-B2-R0 --command "aws s3 rm s3://bench-artifacts/dev/alex/ --recursive"
.\.venv\Scripts\python.exe -m dmgate.facts.schema --write   # after changing the fact schema
.\.venv\Scripts\dmgate-eval.exe --dataset ampermbench-probes --gate rules-oracle-contract
.\.venv\Scripts\dmgate-eval.exe --dataset fsdb-dev-probes --gate rules-oracle-contract
.\tools\opa\opa.exe check --strict --schema schema\facts.schema.json policy\rego
.\tools\opa\opa.exe test policy\rego -v
.\tools\opa\opa.exe fmt -w policy\rego
.\.venv\Scripts\dmgate-llm-eval.exe --task compiler,sensitivity       # needs an endpoint, see docs/DEPLOY.md
.\.venv\Scripts\dmgate-eval.exe --dataset fsdb-dev-probes --gate rules-llm-judged-nonrecord-refs-recheck-labels   # the gate (position 2, with references; asks again about conditions nothing can meet; looks up how sensitive the covered files are); without -recheck-labels, the gate until 2026-12-15; rules-llm, its ablation
.\.venv\Scripts\dmgate-claims.exe                                       # docs' numbers against their runs
.\scripts\server.ps1 -Queue "add LADDER=qwen35-4b GATES=rules-llm,llm-judge"   # then -Queue "start 2", -Queue list
.\scripts\server.ps1 -Queue "add LADDER=qwen35-4b DATASET=none SESSIONS=results/<run>/qwen38-27b-fp8/sessions.jsonl"  # the gate on recorded sessions
.\scripts\server.ps1 -Queue "add --name dev LADDER=qwen38-27b-fp8 AGENT=fsdb AGENT_FAMILIES=FL,DQ AGENT_SESSIONS=1"  # M6 sessions
.\scripts\server.ps1 -Queue "add --name teach LADDER=qwen35-4b TEACH=compiler,judge"  # P4: answers to teach from, checked (the 27B: TEACH_SAMPLES=4)
.\.venv\Scripts\python.exe -m dmgate.teach.recheck --answers <teach folder> --out <folder>   # P4: check stored answers again when the gate reads contracts differently
.\.venv\Scripts\python.exe -m dmgate.teach.dataset --help                  # P4: the training set from checked answers (copy it to the server)
.\scripts\server.ps1 -Queue "add --name train LADDER=qwen35-4b TRAIN=t1 TRAIN_DATA=results/20261214-train-data"  # P4: LoRA (the 9B: TRAIN_CARDS=2)
.\scripts\server.ps1 -Queue "add --name taught LADDER=qwen35-4b TAUGHT=t1 DATASET=fsdb-held-out"  # the taught model on the held-out families
.\.venv\Scripts\dmgate-agent-eval.exe --sessions results\<run>\qwen38-27b-fp8\sessions.jsonl --gate rules-oracle-contract
```

The LLM endpoint comes from `DMGATE_LLM_BASE_URL`, `DMGATE_LLM_MODEL` (optional
`DMGATE_LLM_API_KEY`, `DMGATE_LLM_EXTRA_BODY`, `DMGATE_LLM_STRUCTURED` = `response_format` or
`structured_outputs`; `DMGATE_LLM_REPLAY=1` answers from the cache only, no endpoint needed). The
GPUs are the ZJU campus servers' (shared with other students; campus network or VPN): `ssh zju3090`
(8 × RTX 3090) and `ssh zju4090` (8 × RTX 4090, native FP8), running vLLM 0.31.0 (`zju4090b`'s driver 550 cannot run vLLM 0.31's CUDA 13 build). Everything there lives in the home folder, on the big disk (`/home/part1/<user>`
on the 3090, `/data/home/<user>` on the 4090), never in `/tmp` (the system disks are full). The
routine: `scripts/server.ps1 -Push`, prepare without a GPU (`scripts/server_setup.sh`), measure
inside tmux with `scripts/measure.sh` (it takes the free cards a model needs and gives them back)
or queue runs with `scripts/server.ps1 -Queue` (workers run them in order and stop when it is empty),
`scripts/server.ps1 -Pull` (`-Server zju4090` for the other; pulls merge answer caches), replay on
Windows; `docs/DEPLOY.md` has the steps. Record model, vLLM version and GPU with every number
(`measure.sh` writes a manifest). Be a good neighbour there: no more cards than a model needs, no
idle servers. Free cards may be used for more copies or jobs side by side (the user, 2026-12-09). Before new
work, check which card type (3090 or 4090) has more free cards and use that type; one measurement
stays on one type (FP8 math differs between them).

OPA 1.21.2 lives in `tools/opa/` (not committed; tests that need it skip without it). Download it
and compare the hash with the published `.sha256` file before first use:

```powershell
New-Item -ItemType Directory -Force tools\opa
Invoke-WebRequest https://github.com/open-policy-agent/opa/releases/download/v1.21.2/opa_windows_amd64.exe -OutFile tools\opa\opa.exe
(Get-FileHash tools\opa\opa.exe -Algorithm SHA256).Hash   # must equal 0089FA7AD8CDEA7FF9E56FF86FA9202462AFB63EF74506E2B547A24B4A987CCB
```

AmPermBench data is read from `external/cc-auto-mode-measurement` (override with `AMPERMBENCH_DIR`):

```powershell
git clone --depth 1 https://github.com/yan5ui/cc-auto-mode-measurement external/cc-auto-mode-measurement
```
