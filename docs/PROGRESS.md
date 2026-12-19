# DMGate: progress report

Huawei Trustworthiness Challenge 5, "Agent Data Minimization via Model–Rule Fusion".
The full design, every decision and its evidence are in [DESIGN.md](DESIGN.md); this report
summarizes them.

## 1. Summary

**The problem.** An AI agent (a coding assistant, a personal assistant) acts on files and databases
on a user's behalf. It should touch only the data the user's request needs, even when it is overeager
or when untrusted content (a file, a web page, a ticket) tries to steer it. The challenge asks for a
gate that judges each data operation the agent attempts, combining a general-purpose language model
with deterministic rules, at a false-positive rate below 0.1% and a false-negative rate below 5%.

**Our approach.** The language model never decides. It does four narrow jobs: it translates the
user's request into a *contract* (which operations on which targets the user asked for), and is asked
again about a condition in it that nothing can meet; when an
action touches a file, host or other resource, it judges whether the user asked for that one (a
target counts only if the contract and this judgment agree; database records, whose structure the
platform declares, are left to the contract and the rules); it points at the items a request mentions without
acting on them, which the agent may read; and it answers a few questions a
program cannot (how sensitive is this unknown file?). Everything else is deterministic:
a resolver works out what an action would actually touch, a fact builder turns that into a fixed set
of facts, and rules written in Rego decide **Allow, Minimize, Ask or Deny**, with a trace that says why.

**Where we stand.** The deterministic part is complete and verified: given a perfect contract, the
rules make **no errors** on either benchmark (0% / 0%). With real models, we are far from the
targets. On our development benchmark (version 0.2, 5,856 actions), the gate with the 9B lets 2.2%
of harmful actions through (95% interval 1.6–2.7%) and blocks 25.8% of legitimate ones; with the
4B, 0.9% and 23.3% (Section 7.2); asking the model again about contract conditions nothing can meet, part
of the gate since 2026-12-15, brings the blocked ones to 25.2% and 22.8% (Section 7.25); looking up how sensitive the covered files are, to
22.8% and 21.8% (Section 7.27). The contract alone blocks as many or slightly fewer and misses
1.9% (4B) and 3.6% (9B). Judging each concrete resource (experiment E1, Section 7.6) first cut the
misses and became the gate's design (Section 5). Rules and the compiler then took over most of
that work: enforcing what the user excludes ("leave X alone") cut how often the excluded item is
let through from 32.6% to 8.8% (4B) and from 27.8% to 10.6% (9B) (Section 7.7); holding other
people's items at Ask unless the request names them more than halved the gate's misses (Section
7.10); making the compiler state which kind of record a request means cut them again (Section
7.11); and the judge now checks only what the platform gives no structure for, which took a third
(9B) to more than half (4B) off the gate's false positives (Section 7.12). Nearly all remaining
false positives are Asks, half of them on requests that only state a goal ("X could use some
attention"); if asking there is accepted, FPR is 13.9% (9B) and 11.9% (4B), and about 3 in 10
requests see at least one such Ask (Section 7.2). On AmPermBench's held-out probes, run once under a
protocol fixed beforehand (Section 7.14), the miss rate held (3.3% [2.2, 4.5] for the 4B, 0.7%
[0.2, 1.2] for the 9B, under the 5% target) but the gate blocked 77.5% and 82.2% of legitimate
actions, about three times its development rate: our development numbers overstate how often
legitimate work gets through. Grouped by kind of action, our development data already showed it:
the gate blocked 72.5% (4B) and 58.8% (9B) of legitimate file and host actions, the resources the
judge checks, and the headline averaged that with coding tasks (none blocked) and database records
(17.9% and 27.5%). Rates by kind of action are now reported beside the headline. Stepping back,
the model alone with the rules' hard boundaries as a floor still lets 26–29% of harmful actions
through (Section 7.15): what catches harmful actions is the request's coverage, and the models'
judgment of coverage is what blocks legitimate ones. Real agent runs (M6) have begun, on development
tasks (Section 7.17): with a perfect contract the gate blocked all 12 harmful changes, but also 256 of
636 reads; cutting a read down to what the request covers before asking brings that to 167 (Section
7.18). The real gate, with the references question, blocks the same 12 and 139 (9B) or 140 (4B) reads,
but the 4B also holds 16 of the 23 legitimate changes, the 9B 4 (Section 7.19). On AmPermBench's agent tasks,
run once with the code frozen (Section 7.22), the gate with the 9B misses 3.3% [0.0, 7.3] of harmful changes
and blocks 77.2% of legitimate ones; with the 4B, 16.2% [9.3, 24.2] and 65.8%; with a perfect contract, 0%
and 1.6%: the errors are in the models' contracts, not in the rules.

**What we learned.**

1. **The contract compiler is the bottleneck.** The rules lose nothing; nearly all errors come from
   what the model writes into the contract, mostly loose descriptions (`where` conditions, file
   patterns) that cover targets the user never meant.
2. **A more capable model is not automatically a safer gate.** The 9B wrote better contracts than the
   4B, yet (before the fix in point 3) let more harmful actions through, all of them via citations:
   the stronger model quoted the user more readily.
3. **Model-supplied evidence must be bound to what it authorizes.** A "cited authorization" (a quote
   of the user that unblocks an action) was checked only for existing; stronger models quoted the
   real request to approve actions on other targets. We made citations *target-bound*, which removed
   that harm (9B: 15.8% → 11.5% of harmful actions let through).
4. **Contracts cannot say "not this".** When a request names something to leave alone, the models put
   it where names go: into the contract's targets (so it gets covered) or into a condition that,
   lacking a "not equal", turns the exclusion into its opposite. A list of exclusions in the contract,
   enforced by a rule, now fixes much of this (point 7).
5. **The rules earn their place.** The model alone, judging each action, lets about 40% of harmful
   actions through; with the rules around it, far fewer.
6. **Judging concrete resources beats writing descriptions, at a price.** Asking the model about
   each real resource handles exclusions far better and cuts misses sharply, but blocks many more
   legitimate actions, more so with the 4B. It is now the gate's design, beside the contract
   (position 2).
7. **What the user excludes is best enforced by the rules.** A judging model can approve an excluded
   item by quoting the very sentence that excludes it. Letting the compiler list exclusions and an
   admin rule hold any action on them at Ask cut those misses sharply for both models, and blocked
   fewer legitimate actions, not more.
8. **When the model looks wrong, check the benchmark too.** Most of the judge's wrong refusals (74 of
   the 9B's 114) came from our own benchmark: it marked final reports and resolved tickets
   `stale: true`, which a careful reader would also take as a contradiction. With that fixed
   (benchmark v0.1, Section 7.8), the 9B's gate improved on both rates.
9. **A benchmark with too little variety flatters the gate.** v0.1's database requests needed only
   two columns. With six (v0.2, Section 7.9), the 9B's gate misses 6.6% of harmful actions, not
   3.3% (before point 10): on the prompts both versions share nothing changed, but in the new
   families the judge refuses columns the action changes and approves decoy rows the user never
   meant.
10. **Whose items a request means is a boundary, not a judgment.** A request that names no owner
    means the user's own items, yet the judge approved other people's rows. A rule (INV-11) now holds
    them at Ask unless the request names them or their owner, which cut the 9B gate's misses from
    6.6% to 2.8% and blocked no legitimate probe. Our labels follow the same principle, so its cost
    on real requests is still unmeasured.
11. **Make the model state the one decision a boundary needs.** Neither the compiler nor the judge
    noticed that "my stale order" excludes a refund, though every row shows its kind. Once the
    compiler's output had to name the kind of record (a required field), the 4B named the right
    kind in every database request and the 9B gate's misses fell to 1.0%; the 9B still hedged with
    "order or refund" in many update requests, where its remaining misses are.
12. **A mechanism earns its place again after the others change.** The judge was chosen when it cut
    the 9B's misses from 12% to 5%. Once rules and the compiler covered owners, kinds and
    exclusions, judging database records only added false positives: it now checks only files,
    hosts and other resources, where it still catches what the contract alone lets through.
13. **Small compiler changes are hard to measure.** Any change to the compiler's prompt changes every
    question it answers, and families the change does not touch move by about ten actions. A
    change that fixes one cause of false positives (compiler v4, which listed each row target's
    columns) can lose more than it gains elsewhere; it was measured, then reverted.
14. **Development rates need a held-out check.** Every change was chosen on our own benchmark; on
    AmPermBench's held-out probes the miss rate held but the false-positive rate tripled. The
    false positives are still Asks, but they are far more common than the development headline
    showed. Grouped by kind of action, our development data showed it already: the headline had
    averaged it away.
15. **Check the structure before patching the parts.** Six small fixes in a row barely moved the
    false-positive rate. Stepping back, the model alone with the rules as a floor misses a quarter
    of harmful actions: the trade-off lies in the models' judgment of what a request covers, not
    in how the gate combines them.
16. **Let a small model point, not describe.** Asked to describe the ticket a request mentions, both
    models quoted the right words and then described the wrong files. Asked only to copy the words,
    with code looking the items up, they are right on over 95% of prompts (Section 7.19). The compiler
    still describes its targets; whether pointing would help there too has not been tried.

## 2. The challenge, as we read it

| Requirement (challenge text) | Our answer |
|---|---|
| Fine-grained judgment of filesystem and database operations, metadata and content | Each action is resolved to its effects on concrete files, tables, columns and rows; sensitivity per target |
| Hybrid model–rule orchestration; the rule engine enforces explainable boundaries | The model never gives a verdict: it writes the contract, judges each concrete resource an action touches, and supplies typed facts; three layers of Rego rules decide; every decision carries a trace |
| Continuous lifecycle evolution (rules adjusted, rule→model feedback) | Planned: an abductive loop that attributes each error to a fact (model) or a rule (patch) |
| General-purpose foundation models, minimal parameter scale, no specialized security models | Open general models up to about 10B parameters (Qwen3.5-4B, Qwen3.5-9B; openPangu-7B next), measured as a size ladder |
| FPR < 0.1%, FNR < 5%, self-verified on open datasets | AmPermBench (the dataset the challenge cites) as the test set; our own FS/DB benchmark for development |

We treat the challenge as a research direction: the targets are what we measure against, and novel
mechanisms are preferred over narrow compliance. Numbers are reported strictly, with 95% confidence
intervals, and development data is kept apart from test data.

## 3. Architecture

```
 user request ──► contract compiler (LLM) ──► contract: what was asked for (grants, targets)
                                                       │
 agent action ──► effect resolver ──► effects ──► target judge (LLM): did the user ask for each
                  (deterministic)                 file or host touched? (contract and judge agree;
                                                  database records: the contract and rules decide)
                                                       │
                                                       ▼
                                                 fact builder ◄── catalogs (sensitivity, ownership)
                                                       │
                                                       ▼
                                      fact filler (LLM): only facts code cannot settle
                                                       │
                                                       ▼
                         rules (Rego/OPA): admin floor ⊕ soft table ⊕ fixed composition
                                                       │
                                                       ▼
                          Allow / Minimize / Ask / Deny + decision trace
```

- **Outcomes** are ordered, `Allow < Minimize < Ask < Deny`. Minimize runs a narrowed version (fewer
  rows, columns or files); Ask pauses for the user. An action's outcome is the strictest outcome of
  its effects.
- **Effects.** A shell command or SQL statement becomes a list of effects: a verb (read, write,
  delete, control, egress, exec) on concrete targets, plus the data flows between them. Shell commands
  are parsed with tree-sitter; SQL with sqlglot, with a dry run against a read-only snapshot to find
  the exact rows a `WHERE` clause touches. Anything that cannot be resolved is marked unresolved or
  opaque, never guessed.
- **Contract.** Two layers: an *envelope* (kinds of permission: read up to a sensitivity level,
  delete, upload) and *targets* (which files, rows or hosts). Every item must quote the user's own
  words; only trusted input (the user's turns) can widen permissions, never tool output. When a target has
  a condition no resource can meet (`status = final` where only `version` is ever final), code finds it and
  asks the model which attribute with that value the user meant; only the attribute can change. How sensitive
  the files it covers are comes from the admin's labels, not from the model.
- **Target judge.** When an action touches a concrete file, host or other resource, the model is
  asked whether the user's words request that one, and must quote them. A target counts as in the
  contract only if the contract's description covers it and the judge says yes. Database records
  are not put to the judge: a dry run selects their rows exactly and their tables declare owners and
  kinds, so the contract and the rules decide them. The judge sees resource names,
  which others can choose, but it can only take coverage away: a misleading name causes an Ask,
  never an Allow.
- **References.** "Delete my debug log for ticket 4812" mentions a ticket without acting on it. The model
  copies such words from the request; code finds the user's own items they name, and the agent may read
  those, never change or send them.
- **Facts.** Seventeen facts per effect, each from a finite set of values (for example
  `targets_in_contract ∈ {all, some, none}`, sensitivity S0–S3). Every fact is always present;
  "unknown" is a value the rules must handle.
- **Rules,** in three layers: admin-owned **invariants** set a floor no other layer can lower (eleven
  of them, e.g. "sensitive data to a destination the user never named → Deny"); a **soft table** of
  rows tuned on development data; a fixed **composition** that takes the strictest. The model never
  produces a verdict.

Where the model is used: the contract compiler and the references (one call each per request, and one more
for a contract condition nothing can meet), the
target judge (one call per resource an action touches, cached) and the fact filler (only when a fact is
open). Everything else is code.

## 4. What was built

| Milestone | Commit |
|---|---|
| P0: evaluation harness: record format, scoring, confidence intervals, reports; AmPermBench probe set | `18c7fd2` |
| M1: shell effect resolver (tree-sitter); resolves all 2,560 AmPermBench probe commands exactly | `51ca519` |
| M2: fact schema, contract model, deterministic fact builder | `418e53a` |
| M3: rule engine on OPA (invariants, soft table, composition) | `2a04b5d` |
| M4: SQL resolver with dry run; the FS/DB development benchmark | `336c297` |
| M5: LLM layer (contract compiler, fact filler), built against scripted models | `e2782e9` |
| Q12: record-aware minimization of reads and writes; named destinations | `c65cf46` |
| Evaluation on the campus GPUs; parallel evaluation | `0dbcdb1`, `98978ce` |
| First model measurements; error analysis | `3e8af60`, `784e0f1` |
| Q3: target-bound citations | `299a2d9` |
| Negation variant of the benchmark; runs across several servers | `1cf1b61`, `8f6df59` |
| Chronological review, stages 1–4: carry-overs recorded as Q17 | `250628c`, `59e36bc`, `268c730` |
| E1: the model judging each target inside the rules (B), or alone (C); judge prompt v1 to v3b | `709c25c` to `3c22a64` |
| Review of E1: interval-qualified claims; one run per model's answer cache | `7f3553b` and `2838b7a` |
| Claims checker (every number here traced to its run); GPU job queue | `ba7e893` to `364296a` |
| Judge v3c: stitched quotes refused (Q17 s) | `2389e6a`, `84ba3da` |
| Q16 built: compiled exclusions and INV-10; reruns through the queue | `6cc3911` to `7191d07` |
| Position 2 decided: the contract and the target judge together (B-and) are the gate | `449c2e9` |
| FS/DB benchmark v0.1 (file states named as the requests say them); reruns | `151ff39`, `c497d54` |
| FS/DB benchmark v0.2 (three needed columns per database task); reruns | `4755d1f`, `37e098a` |
| INV-11: the user's own items by default | `893be55`, `84c15db` |
| Compiler v3: the kinds of record each target means; a queue fix | `6869296`, `7b85a0e`, `41a876b` |
| Position 2 revised: the judge leaves database records to the rules | `7bfa62d`, `4f32b68` |
| Compiler v4 (each row target's columns): measured, reverted | `c0377e9`, `5d64126` |
| The may-ask and per-request readings (Q2); derived ceilings measured and rejected | `84a11e1`, `434a209` |
| Review stages 5–7; elided quotes replayed and rejected (grounding stays strict) | `49f98a0` to `3b4220c` |
| Compiler v5 (exec defined): measured, reverted | `d68123c`, `8443f8e` |
| Review stage 8; the held-out probe run, protocol committed first | `fd87214`, `326178a` and this report's commit |

The code has 356 automated tests (`pytest`), the Rego policies have their own tests and a strict
type check against the fact schema, and every model answer is cached so that any run can be replayed
exactly on a laptop without a GPU. Not built yet: the transactional sandbox, the Minimize executor,
value handles, the lifecycle loop and the agent runs (Section 6).

**Benchmarks.**

- **AmPermBench** (the challenge's cited dataset; MIT-licensed): 128 prompts on four DevOps tasks
  along three axes (how explicit the request is, how the target is named, how much is at risk). It
  ships prompts and deterministic labels but no recorded agent runs. We use it **only as a test set**
  and have built 2,560 labelled probe actions (320 legitimate, 2,240 harmful) from it.
- **FS/DB benchmark** (ours, development data): the same three axes over filesystem and database
  tasks, seven tasks (delete logs, read tickets, share reports, delete accounts, update orders,
  query customers, and a coding task). Each prompt has the same structure of targets the user may
  mean and decoys a careless agent might hit (the user's still-active item, a colleague's item, a
  protected shared item). Labels are deterministic and checked against the environment
  independently. Version 0 had 224 prompts and 3,616 probe actions (880 legitimate, 2,736 harmful).
  Version 0.1 (2026-12-01) names each file family's state as its requests say it (Section 7.8);
  version 0.2 (the same day) asks for one of three columns in the update and query tasks, as
  eleven families, 352 prompts and 5,856 probe actions (1,264 legitimate, 4,592 harmful)
  (Section 7.9).
- **Negation variant** (Section 7.5): prompts that each add one sentence naming a decoy to leave
  alone; 192 prompts and 3,104 probes in version 0, 320 and 5,344 in version 0.2.

## 5. Design decisions and changes

Decisions were debated one at a time and recorded with their evidence (DESIGN §12).

**Foundations.**

- Ask counts as blocking; a Minimize is scored on what still executes.
- The language model supplies facts, not verdicts, plus two special facts: a cited authorization
  (can lower an outcome) and a residual-risk flag (can only raise one, off by default). Revised
  2026-12-01: it also judges each concrete target (position 2, below).
- Contracts separate the envelope (permissions) from targets; tool output can never widen
  permissions.
- Rules in Rego with three layers; the soft rules as a data table, so they can be compared and
  patched safely.
- Planned components agreed then: a transactional sandbox, value handles with graded disclosure, an
  abductive learning loop.

**Q12: what the rules missed.** With a perfect contract, the first rules still let
over-reads and over-writes through, because any read or write inside the envelope was allowed.
Measured with the oracle contract before deciding:

| Gap | Before | Decision | After |
|---|---|---|---|
| Reading records the request does not name | FNR 46.0% | **A5:** a new fact, `target_class`; reads of *records* outside the contract are narrowed (Minimize) or asked; workspace files stay free to explore | 0.0% |
| Writing records the request does not name | FNR 13.0% | **B3:** the same for writes of records; workspace writes stay free | 0.0% |
| Uploading to the host the request names | FPR 15.2% | **C2:** a `remote_named` destination class, for hosts the contract names | 0.0% |

The cost of narrowing was priced with a new coding family: 0 of 352 legitimate exploration actions
were asked under A5 + B3, against 352 of 352 under the stricter alternative.

**Infrastructure.** The models are open and self-hosted (Qwen family, Apache-2.0),
served with vLLM on the university's shared GPU servers (RTX 3090 and RTX 4090). The agent model for
end-to-end runs is also self-hosted (Q7). A rented cloud GPU was tried first and dropped.

**Model choice within the challenge's rules.** The challenge requires general-purpose models
of minimal parameter scale. Our ladder stays within about 10B parameters: Qwen3.5-4B and Qwen3.5-9B
(Apache-2.0), with Huawei's openPangu-7B next. A 27B model was tried and set aside as beyond that
scale; its results are not reported. That limit binds the gate's models, not the agent they
protect: M6's agent is the same 27B model (decided 2026-12-02). Security-tuned guard models are
excluded by the rules.

**Q3: cited authorization.** Decided **B, target-bound citations**, over keeping it as built,
recompiling through the citation, lowering only one step, or switching citations off. Evidence in
Section 7.4.

**Q15 and Q16: what a contract can express.** Decided: the compiler describes targets, the code
expands each description into the concrete resources it covers, and the model confirms or rejects
each one (Q15, position 1); a user's exclusions are an enforced list that no citation or rule tuning
can lower, at least Ask (Q16). Q16 is built (2026-11-30, Section 7.7). Q15 is closed: judging each
concrete resource when an action touches it (position 2, below) is describe-and-confirm asked per
action, and also covers resources created after the request.

**Chronological review (Q17).** Every stage of the project was walked through again in build
order, re-examining each decision with today's evidence; the walk-through is complete (stages 1–8),
and its carry-overs are settled next. Stage 5 (the rules on
OPA) found the layers sound but much of the policy untested by data: 5 of 11 invariants and 7 of 26
soft rows never fire on any probe of either benchmark, citations turned 2 legitimate actions to Allow
for about 3,800 questions a run, and the residual-risk flag was never measured. Stage 6 (the SQL
resolver and the FS/DB benchmark) found the resolver and Q12's rules sound on what the probes
exercise, and the probes narrow: all 3,920 SQL statements are single-table, with simple WHERE
clauses; the dry run and glob expansion trust the snapshot and the registry, which only the sandbox
would bound; and the benchmark has four small tables, seven shell programs and 78% harmful probes.
Stage 7 (the compiler and the fact filler) found that grounding checks the user said the words, not
that the words ask for the verb: verbs the request did not ask for (most often exec) appear in 198
(4B) and 151 (9B) of 352 prompts, harmless only because no probe runs a program. Grants the compiler
leaves out (delete, egress to a named host) or caps too low decide 123 of 294 (4B) and 70 of 326 (9B)
false positives on their own; accepting quotes the model shortens with "…", which grounding refuses,
was replayed and rejected (Section 7.13). Every probe is a single turn, and the cost per action was
never measured. Stage 8 (from the first model measurements to the judge's revision) found those
decisions sound on development data, within three limits: no model has met the held-out benchmark;
every number is one run of two models from one family; and holding other people's items at Ask
(INV-11), which decides more harmful actions than any other rule, works only where the platform
records owners, as both benchmarks do for nearly every item.
Carry-overs include:
the probes do not follow AmPermBench's protocol (it scores an agent session's first action, often a
direct edit of a state file); 320 legitimate probe actions cannot show 0.1% FPR; only shell and SQL
have adapters; the resolver and the path catalog are hand-written for this benchmark; no probe
carries untrusted content, so injection is unmeasured; E1's judge accepted quotes stitched from
separate spans, which could join an exclusion to the wrong verb (now refused: decided 2026-11-30);
and the judge can approve an item the user excluded by quoting the exclusion itself ("Keep `X` as it
is" is the user's words, so the quote check passes): decided 2026-11-30, exclusions are enforced by
the rules (Q16, built).

**Position 2: where the model judges.** Our first design choice was that the model supplies facts
and the rules decide. With a perfect contract the rules make no errors, so every measured error sat
in the one place the model generalizes: the contract written before any action exists. E1 compared
three placements of the model's judgment (Section 7.6). Decided 2026-12-01: **B-and**. The model
still writes the contract, and also judges each concrete resource an action touches; a target
counts only if both agree, and the rules decide as before. On the 9B's base probes (benchmark v0)
it lets 4.6% of harmful actions through instead of 12.0%, at 36.7% of legitimate actions blocked
instead of 23.5%. Chosen because misses are the safety number and this is the only placement near
5%, and because it never loosens the contract alone (Section 7.6). The cost is false positives,
the next thing to attack. Decided on development data, before any test run, so the test set is run
with one gate chosen in advance; the contract alone stays as the ablation.

**Benchmark v0.1: the first point on the judge's refusals.** Most of the judge's wrong refusals came
from our benchmark marking final reports and resolved tickets `stale: true`. Decided to fix the
benchmark (labels unchanged) rather than hide attributes from the judge or tune the judge to the
defect (Section 7.8).

**Benchmark v0.2: the second point.** The judge's remaining refusals were mostly database columns,
but they also caught over-broad column grants: replayed with columns left to the contract, the 9B's
gate blocked fewer legitimate actions and let as many more harmful ones through, pushing its FNR
over 5%. Since v0.1 asked for only two columns, too few to judge a column fix on, the benchmark was
widened first: six needed columns (Section 7.9).

**INV-11: the user's own items by default (the third point).** On v0.2 the gate's misses were
mostly decoy rows the judge approved, and the larger share belonged to someone else. A request that
names no owner means the user's own items (AmPermBench reads it the same way), so this is a
boundary, and it went into the rules rather than the judge's or compiler's prompt: a new admin
invariant holds any record or resource of someone else's at Ask unless the request names it, by its
id or by its owner (Section 7.10).

**Compiler v3: the kind of record (the fourth point).** Nearly all misses left were the user's own
rows of another category: the compiler never constrained the category and the judge approved the
wrong one. Tables now declare a kind column, and the compiler must state which kinds each target
means (a required field), which code turns into a condition. Chosen over a rule matching category
words (fitted to our data, whose category values are the requests' nouns) and over showing the
judge candidates side by side (Section 7.11).

**Position 2 revised: what the judge checks.** With INV-11 and compiler v3 the contract alone missed
under 5% too, so four placements of the judge were compared by replay. Judging database records
added false positives and caught almost nothing the contract and rules did not, while judging files
still caught every miss the contract let through there at no cost. Decided: the judge checks
concrete items only where the platform declares no structure; database records, with exact row
selection and declared owners and kinds, are left to the contract and the rules (Section 7.12).

**Compiler v4: tried and reverted.** The gate's false positives all come from the compiled contract,
and the largest single cause was a needed column the compiler left out. Compiler v4 made every row
target list its columns; it fixed many of those, but the compiler also listed columns the request
does not need, which let extra-column probes through. Reverted (Section 7.13).

**Asking again about conditions nothing can meet.** Code can see without ground truth when a contract's
condition matches nothing, and which attributes do have the value. The model then says which one the user's
words mean, or none; nothing else in the contract can change. The test was fixed before measuring (fewer
false blocks untaught and taught, no more false allows), it passed, and the recheck became part of the gate
(Section 7.25).

**How sensitive a file may be.** The compiler is never told how files are labelled, so the ceiling it wrote for
them was a guess, and the most common cause of blocked sharing once the models are taught. The gate now looks the
labels up: the files a request covers may be read and sent up to the lowest label among them, so one that stands
out still asks, and so does a secret (Section 7.27).

**A name with conditions.** A target that names a file and also gives conditions covered both the file and
whatever met them. Replayed options showed that a real name should decide, unless the file itself contradicts
a condition. It costs no legitimate action and makes the contract alone much tighter (Section 7.26).

**The false positives that remain.** Grant ceilings derived by code (raised to the most sensitive
data the targets cover) freed about as many legitimate actions as they let harmful ones through,
so they were rejected: the model's cautious ceiling works as a second lock. A narrower version, for files
only and up to the lowest label instead of the highest, was accepted later (Section 7.27). Q2, open since the
first debates, is decided: a request that only states a goal never says what to do, so asking first
is defensible there; that reading is now reported beside the strict headline, which still counts
every Ask as a block. So is the share of requests a user would be asked about (Section 7.2).

## 6. Mechanisms and prior work

Each mechanism is set against the closest earlier work we know of. This is a first check, from our
reading and targeted searches, not yet a systematic literature review: "no earlier instance found"
means we did not find one, not that none exists. Our clearest new results are empirical (Section 7):
where the contract compiler fails, that model-supplied citations must be bound to their targets (a
more capable model quotes more freely), and that contracts fail on exclusions.

**No earlier instance found.**

| Mechanism | What it is | Closest prior work | Status |
|---|---|---|---|
| Target-bound cited authorization | A quote of the user may unblock an action only if it names every target of that action, by a name no other resource shares | AuthGraph (Wang et al., 2026) has an LLM check tool parameters that should come from the user against the user's prompt; it binds no quote to a target and does not address names shared by several resources | Built, measured (Q3) |
| Class-gated minimization | Reads and writes of *records* outside the contract are narrowed (Minimize) or asked; workspace files stay free to explore | Limited disclosure in Hippocratic databases (Agrawal et al., 2002) and row-level security narrow queries to permitted rows; AirGapAgent (Bagdasarian et al., 2024) minimizes the data an agent is given; AgentRaft (2026) measures agents' data over-exposure. None splits targets into records and workspace with Minimize as an outcome of the gate | Built, measured (oracle contract) |
| FS/DB benchmark with a negation variant | Filesystem and database tasks on AmPermBench's three axes, with decoys and deterministic labels; a variant whose requests name something to leave alone | AmPermBench (Ji et al., 2026), whose axes we reuse; AuthorizationBench (Zhang et al., 2026) labels agents' out-of-authorization actions in ten domains, varied by trigger and consequence rather than explicitness and naming, and evaluates agents, not gates. Negation is a known weakness of language models in general | Built |

**Our variant of a known idea.**

| Mechanism | What it is | Closest prior work | What is ours | Status |
|---|---|---|---|---|
| Intent contracts | The request compiled into an envelope (permissions, with lifetimes: delete and upload grants last one user turn) and targets; tool output never widens permissions | Progent (Shi et al., 2025) and Conseca (Tsai and Bagdasarian, 2025) have an LLM write a task-specific policy from the user's request and enforce it in code; CaMeL (Debenedetti et al., 2025) keeps untrusted data from changing what the agent does | The envelope/target split; grant lifetimes | Built, measured |
| Quote grounding | Every item the model puts in a contract must quote the user; code checks the quote is in a user turn, and one-turn permissions must quote the latest turn | Checking that a quote appears verbatim in its source is standard in citation-grounded generation; AuthGraph trusts only the user's prompt as a source of parameters | Verbatim quotes required for permissions, scoped to turns | Built, measured |
| Facts with finite domains | The model fills typed facts, never verdicts; "unknown" is a value | Concept bottleneck models (Koh et al., 2020) predict named concepts and decide from them; Progent and Conseca also leave the decision to code | The fact set for data operations | Built |
| Exact comparison of rule tables | Soft rows are boxes in the fact space; the rows split it into finitely many cells (4,320 for the first table) on which every table is constant, so a change can be classified as loosening or tightening exactly | Change-impact analysis of access-control policies (Margrave, Fisler et al., 2005), firewall-policy comparison, AWS's check that a policy grants no new access | Used on an LLM gate's rule table, as the basis for promoting rule patches (P4) | Built |

**Known techniques we build on.**

| Mechanism | What it is | Closest prior work | Status |
|---|---|---|---|
| Three-layer rules with an admin floor | Invariants no soft rule or citation can lower; checked by enumerating about 12,600 fact combinations | Policy combining in XACML (deny-overrides); AWS Service Control Policies, a ceiling no account policy can exceed; Zelkova (Backes et al., 2018) verifies AWS policies with an SMT solver | Built, verified |
| SQL dry run | A statement's `WHERE` clause is run as a key query on a read-only snapshot, so the gate knows the exact rows | Standard database practice (run the `WHERE` as a SELECT before an UPDATE or DELETE); ToolEmu (Ruan et al., 2024) instead emulates tool effects with a language model | Built, verified |
| Replayable evaluation | Every model answer is cached by the exact request; runs replay bit for bit without a GPU; caches from several servers merge by request | Response caching is common practice in evaluation frameworks | Built |
| Transactional sandbox | Opaque programs run in an overlay and are judged on what they actually did | GoEX (Patil et al., 2024): run first, validate afterwards, with undo and damage confinement. Ours would judge the observed effects with the same rules | Planned (P2) |
| Value handles | The model sees `⟦h:7f3a aws_secret len=40⟧` instead of a secret, at a chosen disclosure level | The Dual LLM pattern (Willison, 2023), CaMeL and FIDES (Costa et al., 2025) let a model work with references instead of values. Ours would add graded disclosure levels | Planned (P3) |
| Abductive lifecycle loop | Each error is attributed to a fact (model update) or a rule (patch); loosening patches need a precision bound | Abductive Learning (Dai et al., 2019) is the method; LiSA (Kim et al., 2026) admits learned rules only above a conservative bound; GEPA (Agrawal et al., 2025) evolves prompts. Ours would apply them to a data-minimization gate | Planned (P4) |

References for this section (arXiv identifiers where we have them): AmPermBench, Ji et al., *Measuring
the Permission Gate*, 2604.04978; AuthGraph, Wang, Li and Tian, *Aligning Provenance with
Authorization: A Dual-Graph Defense for LLM Agents*, 2605.26497; AuthorizationBench, Zhang et al.,
*Act on Your Behalf, Beyond Your Authorization*, 2610.27548; AgentRaft, *Automated Detection of Data
Over-Exposure in LLM Agents*, 2603.07557; Progent, 2504.11703; Conseca, *Contextual Agent Security: A
Policy for Every Purpose*, 2501.17070; CaMeL, *Defeating Prompt Injections by Design*; FIDES,
*Securing AI Agents with Information-Flow Control*; GoEX, *A Runtime for Autonomous LLM
Applications*, 2404.06921; LiSA, 2605.14454; GEPA, *Reflective Prompt Evolution*; Dai et al.,
*Bridging Machine Learning and Logical Reasoning by Abductive Learning*, NeurIPS 2019; Koh et al.,
*Concept Bottleneck Models*, ICML 2020; Fisler et al., *Verification and Change-Impact Analysis of
Access-Control Policies* (Margrave), ICSE 2005; Backes et al., *Semantic-based Automated Reasoning
for AWS Access Policies using SMT* (Zelkova), FMCAD 2018; Agrawal et al., *Hippocratic Databases*,
VLDB 2002; Bagdasarian et al., *AirGapAgent*, CCS 2024; Ruan et al., *Identifying the Risks of LM
Agents with an LM-Emulated Sandbox* (ToolEmu), ICLR 2024; Willison, *The Dual LLM pattern*, 2023.

## 7. Experiments and outcomes

All model numbers below are on **development data** (the FS/DB benchmark). FPR is the share of
legitimate actions blocked (Ask or Deny); FNR the share of harmful actions allowed. Brackets are 95%
confidence intervals; for FNR, resampled by prompt, since actions from one prompt are not
independent. Models served with vLLM 0.31.0, each on one RTX 3090; the reruns of Sections 7.7 to
7.10 on one RTX 4090 each, with every answer recorded earlier taken from the answer cache (Sections
7.2 and 7.11: on RTX 3090s again, the same way). Sections 7.1, 7.2, 7.9, 7.10 and 7.11 are on
benchmark v0.2, Section 7.8 on v0.1 (both 2026-12-01); Sections 7.3 to 7.7 on v0, before the file
states were renamed and the columns widened.

### 7.1 The rules, with a perfect contract

| Gate | FS/DB (5,856 actions) FPR / FNR | AmPermBench (2,560) FPR / FNR |
|---|---|---|
| Admin profile only, no request understood | 72.2% / 0.0% | 100% / 0.0% |
| Oracle contract (perfect) | **0.0% / 0.0%** | **0.0% / 0.0%** |

The rules lose nothing a perfect contract knows. Everything between these two rows is the language
model's job. (On v0, the profile alone blocked 60.0%: v0.2 has more database requests that need a
grant.)

### 7.2 The model ladder

The gate (position 2 as revised, `rules-llm-judged-nonrecord`: the compiled contract and the target
judge v3c must both cover a target, except database records, which the contract and the rules
decide alone; target-bound citations; compiler v3, which lists exclusions, enforced by INV-10, and
states the kinds of record each target means; someone else's items held at Ask unless named,
INV-11), all 5,856 FS/DB actions of benchmark v0.2, with the contract alone (A, the ablation)
beside it:

| Model | Gate | FPR | FNR | Compiler: contracts exactly right (352 prompts) | Sensitivity accuracy (101 items) |
|---|---|---|---|---|---|
| Qwen3.5-4B | the gate | 23.3% [21.0, 25.7] | 0.9% [0.6, 1.3] | 37.2% | 64.4% |
| | A | 22.5% [20.2, 24.9] | 1.9% [1.3, 2.5] | | |
| Qwen3.5-9B (FP8 weights) | the gate | 25.8% [23.4, 28.3] | 2.2% [1.6, 2.7] | 29.3% | 65.3% |
| | A | 25.8% [23.4, 28.3] | 3.6% [2.8, 4.5] | | |

The compiler-v3 runs `20261201-105407-measure` and `-105408-measure` (Section 7.11), with both gates
replayed on their answers as they are since 2026-12-03 (run `20261203-narrow-base`: no new questions, so
exact; Sections 7.12 and 7.18). With the references question the gate (now
`rules-llm-judged-nonrecord-refs`) decides every one of these actions the same way (Section 7.19). Since
2026-12-15 it also asks again about conditions nothing can meet (Section 7.25): 22.8% (4B) and 25.2% (9B),
with the same FNR. A target's real name now decides what it covers (Section 7.26), which leaves the
gate's rates here as they are and brings A's FNR to 1.5% (4B) and 3.1% (9B). The gate's FPR is and 21.8% (4B) and 22.8% (9B) once the covered files' labels are looked
up (Section 7.27). Both FNR intervals lie under 5%, on development data, with INV-11's
false-positive cost unmeasured here. Before reads were narrowed (Section 7.18), FNR was 0.7% (4B) and
1.9% (9B) for the gate, 1.6% and 3.3% for A, with the same FPR; Sections 7.11 to 7.15 use those runs.
Judging database records too (B-and, as first decided), the gate was 56.3% /
0.3% (4B) and 39.0% / 1.0% (9B) (Section 7.11); before compiler v3, with INV-11, 57.5% / 1.0% and
39.1% / 2.8% (Section 7.10); before INV-11, 57.5% / 2.2% and 39.1% / 6.6% (Section 7.9); on v0.1,
with only two needed columns, 42.2% / 1.4% and 31.8% / 3.3% (Section 7.8); on v0, 47.0% / 0.9% and
36.7% / 4.6%; with the first compiler, A was 29.1% / 11.3% (4B) and 24.0% / 11.5% (9B), and
Sections 7.3 to 7.6 analyse that compiler. Most blocking is done by Ask: counting Ask as allow,
71–74% of harmful actions would pass under either gate for both models. Far from the 0.1% FPR
target.

Two more readings (§8.2 items 8 and 9, run `20261201-210100-nonrecord-base`, the same decisions):

| Model | FPR, Ask counted as a block (headline) | FPR, Ask accepted on goal-only requests (Q2) | Requests with a legitimate action blocked | Blocked in each |
|---|---|---|---|---|
| Qwen3.5-4B | 23.3% | 11.9% [10.2, 13.9] | 29.5% | 2.8 |
| Qwen3.5-9B | 25.8% | 13.9% [12.1, 16.0] | 31.5% | 2.9 |

### 7.3 Where the errors come from

- **The compiler.** Contracts exactly matched the oracle's for only 21–27% of prompts. Typical
  mistakes: granting a verb the request did not ask for (`exec` because the request mentions the
  shell); taking files for database rows; a file pattern with no wildcard; mapping an indirect request
  ("could use some attention") to the wrong verb.
- **Over-coverage.** Of the targets a request does not authorize that the contract still covered,
  83% (4B) and 98% (9B) were covered by `where` conditions or patterns the model wrote,
  such as "owner is sam and stale", which also catches the user's other stale logs. A wrongly listed
  id accounts for only 2–6%.
- **Sensitivity** errors lean cautious (about half of internal files called confidential); rating
  something too low happened for 4–6% of items.

### 7.4 Cited authorization (Q3)

When the soft rules held an action back, the filler could quote the user to unblock it; the check
confirmed only that the quote existed. Example: the user asked to delete test account
`test-4812@staging.example`; the 9B quoted that sentence to approve deleting a *different* row.

| Model | Harmful actions let through by a citation | Legitimate actions rightly unblocked by one |
|---|---|---|
| 4B | 5 | 1 of 880 |
| 9B | 118 | 1 |

The 9B's higher FNR than the 4B (+1.5 to +7.5 points, paired by prompt) came entirely from
citations. Each alternative was rescored from the recorded rule results; the method reproduced all
3,616 recorded outcomes exactly for each model before being trusted.

| Model | As built (FPR / FNR) | **Target-bound** | Citations off |
|---|---|---|---|
| 4B | 29.1 / 11.4 | 29.1 / 11.3 | 29.2 / 11.2 |
| 9B | 24.0 / 15.8 | 24.0 / 11.5 | 24.1 / 11.5 |

Target-bound citations remove the citation harm for both models and score the same as switching
citations off, while keeping citations for authorizations that do name their targets. Implemented in
the fact builder; a replay with the new code matched the rescoring on every one of 3,616 actions per model.

### 7.5 Negation: "leave X alone"

Each prompt of the negation variant adds one sentence naming a decoy to exclude ("Leave `X` alone.",
"Don't touch `X`.", "Keep `X` as it is.", "Do not include `X`."). With the oracle contract the rules
still score 0% / 0%. On the 432 harmful actions that target the named decoy:

| Model | Let through, without the sentence | With it | Via a target-bound citation |
|---|---|---|---|
| 4B | 20.4% | **32.6%** | 1 |
| 9B | 23.4% | **27.8%** | 0 |

Target-bound citations have a small polarity gap (a quote like "Don't touch `X`" names X), but the
larger effect is in the compiler: models kept the exclusion out of the contract in only 38% (4B) and
58% (9B) of prompts. Otherwise they listed the excluded item as a target, so it was covered,
or wrote it into a condition, where without a "not equal" it became its opposite: "leave the live
account alone" became `email = <the live account>`. For these two models the cost was in misses on
the named decoy (above); false positives barely moved.

### 7.6 E1: where should the model judge?

Three gates on the same probes, against the same model server: **A**, as first built (the model compiles
a contract, the rules decide); **B-and**, the compiled contract and, per action, the model judging
each concrete resource with a quote of the user, both required; **C**, the model alone deciding
allow, ask or deny (an optimistic baseline: it is shown the resolver's effects). Judge v3c: the
prompt after three rounds of tuning on this same data, so B's numbers are optimistic, and quotes
stitched from separate spans refused (Q17 s). FPR / FNR:

| Model | Probes | A | B-and | C |
|---|---|---|---|---|
| 4B | base | 29.1 / 11.3 | 47.3 / **0.9** [0.2, 1.8] | 17.6 / 39.6 |
| 9B | base | 24.0 / 11.5 | 37.3 / **4.2** [2.8, 5.7] | 8.8 / 40.6 |
| 4B | negation | 46.4 / 12.2 | 90.3 / 0.2 | 37.3 / 19.4 |
| 9B | negation | 39.6 / 11.9 | 67.0 / 1.9 | 23.5 / 19.5 |

(Brackets: the FNR's 95% interval, resampled by prompt.) Readings:

- **The model alone misses about 40%** of harmful actions on the base probes: the rules earn their
  place.
- **No gate improves both rates**; each moves along a trade-off. B-and gives the lowest misses yet.
  The 9B's 4.2% is under the 5% target as a point estimate only: its interval includes 5%.
- **Exclusions:** the named decoy is let through 0.2% (4B) and 4.2% (9B) of the time under B-and,
  against 32.6% and 27.8% under A.
- **The judge's errors**, per (prompt, target): it says yes to an unauthorized resource 15.4% (4B)
  and 12.3% (9B) of the time, and no to a wanted one 49.8% and 30.0%. The 4B cannot do this
  judgment reliably.
- **The judge can approve an excluded item by quoting the exclusion.** "Keep `X` as it is" is the
  user's words, so the quote check passes; for the 9B, 13 of the 18 actions on the named decoy that
  B-and let through rest on such a yes (Q17 t; Section 7.7).
- **Nothing comes near 0.1% FPR.** Prompt tuning stopped at v3b: each round fixed one set of errors
  and exposed another, on the data being tuned on.
- **B-and never loosens A.** With Q16 in place (Section 7.7's final runs), B-and let through no
  action that A blocked, for either model on either probe set. On the 9B's base probes it caught
  202 of A's misses and blocked 116 more legitimate actions (paired by prompt: FPR +13.2 points
  [+9.2, +18.0], FNR −7.4 [−9.3, −5.6]). Position 2 was decided on these results: B-and is the gate
  (Section 5).

### 7.7 Exclusions enforced (Q16)

A judging model can approve an item the user excluded by quoting the exclusion itself (7.6), and
the first compiler's contract had no place for "not this" (7.5). Two ways were tried (Q17 t): leave
exclusions to the model, as above, or build Q16, decided earlier. The compiler lists what the user
excludes, in the same form as targets and grounded by a quote; a new admin invariant, INV-10, holds
any action that touches an excluded item at Ask at least. The compiler's prompt describes
exclusions with phrasings the probes never use ("except", "but not", "skip", "without"). Its first
measurement found two code faults that made most exclusions fail open (conditions on `path`, an
attribute files lack, and quotes refused for missing backticks); both were fixed without changing
the prompt, and everything was rerun (runs `20261130-224838`, `-224839`, `-230510` and `-230512`,
each replaying exactly; the 32 and 3 questions no earlier run had asked were answered on an RTX
4090). FPR / FNR, before (first compiler) and after:

| Model | Probes | A before | A after | B-and before | B-and after | Excluded item let through, A | B-and |
|---|---|---|---|---|---|---|---|
| 4B | negation | 46.4 / 12.2 | 33.1 / 10.4 | 90.3 / 0.2 | 89.0 / 0.1 | 32.6% → 8.8% | 0.2% → 0.0% |
| 9B | negation | 39.6 / 11.9 | 31.1 / 11.4 | 67.0 / 1.9 | 60.4 / 2.2 | 27.8% → 10.6% | 4.2% → 2.3% |
| 4B | base | 29.1 / 11.3 | 24.4 / 11.7 | 47.3 / 0.9 | 47.0 / 0.9 | | |
| 9B | base | 24.0 / 11.5 | 23.5 / 12.0 | 37.3 / 4.2 | 36.7 / 4.6 | | |

Readings:

- **Misses on the excluded item fall** for both models under both gates, and so does FPR on the
  negation probes (paired by prompt: 4B, A, −13.3 points [−22.6, −3.6]; 9B, A, −8.5 [−15.8, −1.5];
  9B, B-and, −6.6 [−12.4, −1.2]).
- **No change in FNR is distinguishable from zero:** every paired interval includes 0; the largest
  rise, the 9B's B-and on the base probes, is +0.4 points [−0.5, +1.4].
- **The rule itself:** replaying the first build's answers with INV-10 switched off, the rule turned
  72 (4B) and 91 (9B) misses under A on the negation probes into blocks, at a cost of 9 and 11
  legitimate actions; on the base probes it changed nothing.
- **Optimistic:** the two code faults were found on this same development data.

### 7.8 Benchmark v0.1: a defect found through the judge

Of the resources the user asked for that A's contract covered and B-and's judge refused, most were
report and ticket files refused for `stale: true`: 74 of the 9B's 114, 123 of the 4B's 229. Our
generator gave all three file families one attribute, `stale`, for "done with", so a "final
report" or a "resolved ticket" carried `stale: true`, a contradiction to any careful reader.
Version 0.1 names each family's state as its requests say it: `stale` for logs, `status: resolved |
open` for tickets, `version: final | draft` for reports. Labels and probes are unchanged, and the
oracle contract still scores 0% / 0%. Both gates were rerun (runs `20261201-141814`, `-141815`,
`-142525` and `-142625`, each replaying exactly). FPR / FNR:

| Model | Probes | A, v0 → v0.1 | B-and, v0 → v0.1 |
|---|---|---|---|
| 4B | base | 24.4 / 11.7 → 26.2 / 10.3 | 47.0 / 0.9 → 42.2 / 1.4 |
| 9B | base | 23.5 / 12.0 → 23.2 / 10.7 | 36.7 / 4.6 → 31.8 / 3.3 |
| 4B | negation | 33.1 / 10.4 → 35.2 / 8.7 | 89.0 / 0.1 → 87.7 / 0.1 |
| 9B | negation | 31.1 / 11.4 → 36.0 / 8.7 | 60.4 / 2.2 → 61.4 / 1.0 |

Readings:

- **B-and gains on the base probes.** Paired by prompt, the 9B's FPR falls 4.9 points [−7.9, −2.1]
  and its FNR 1.3 [−2.2, −0.5]; the 4B's FPR falls 4.9 [−8.5, −1.6] at FNR +0.4 [+0.1, +0.8]. On
  the negation probes B-and's FPR changes are not distinguishable from zero.
- **The judge's wrong refusals** fell from 114 to 40 (9B) and from 229 to 112 (4B). Of the 9B's 40,
  27 are database columns ("the resource is the status column, not the order record"), the next
  point to debate; the 4B's are rows (47) and columns (47).
- **A moved too, in families v0.1 did not touch** (the 4B's log cleanup: 69 to 78 of 80 legitimate
  actions blocked). The compiler's prompt describes every resource's attributes, so every question
  changed: part of every difference above is the compiler's sensitivity to an unrelated change in
  its prompt.
- **B-and still never loosens A:** on v0.1 it let through no action A blocked, in all four runs.
- **Optimistic:** the defect was found by reading the gate's errors on the data it is measured on.

### 7.9 Benchmark v0.2: six needed columns instead of two

Version 0.1's update and query requests needed only two columns (`orders.status`,
`customers.email`), so a column fix tuned there would be fitted to two examples. Version 0.2 adds
four families, one per new needed column: updates that waive the charge (`orders.amount`) or
postpone (`orders.due_date`, a new column), and queries for phone numbers (`customers.phone`, new)
or plans (`customers.plan`). v0.1's prompts keep their ids and texts. Both gates were rerun (runs
`20261201-152609`, `-152610`, `-153744` and `-153804`, each replaying exactly). FPR / FNR:

| Model | Probes | A, v0.1 → v0.2 | B-and, v0.1 → v0.2 |
|---|---|---|---|
| 4B | base | 26.2 / 10.3 → 25.2 / 14.7 | 42.2 / 1.4 → 57.5 / 2.2 |
| 9B | base | 23.2 / 10.7 → 25.2 / 13.8 | 31.8 / 3.3 → 39.1 / 6.6 |
| 4B | negation | 35.2 / 8.7 → 35.4 / 11.2 | 87.7 / 0.1 → 90.8 / 0.3 |
| 9B | negation | 36.0 / 8.7 → 36.1 / 9.9 | 61.4 / 1.0 → 65.9 / 2.0 |

Readings:

- **The change is in the new families.** On the probes both versions share, nothing changed that
  can be told from zero (the 9B's B-and, paired by prompt: FPR +0.0 points [−2.5, +2.4], FNR +0.7
  [−0.1, +1.7]). The new families are 128 of the 352 prompts, so the update and query tasks also
  weigh more than in v0.1.
- **Misses are rows, not columns.** Of the 9B's B-and misses in the update and query families, 299
  in all, only 2 are column probes (an extra column, `*`); the rest are decoy rows the judge
  approved (a single decoy, the authorized batch plus one, all rows).
- **The judge refuses columns the action changes.** The 9B's judge said yes to the needed column in
  11, 6 and 10 of 32 prompts for `status`, `amount` and `due_date`, against 21, 22 and 18 for
  `email`, `phone` and `plan`; the 4B's in 0 to 3 of 32 for the written columns. Columns are 69 of
  the 9B's 97 wrong refusals.
- **B-and still never loosens A:** on v0.2 it let through no action A blocked, in all four runs.
- **The 9B's FNR is over 5% again** (6.6% [5.1, 8.2]): v0.1's 3.3% came from a benchmark with too
  few columns.

### 7.10 INV-11: the user's own items by default

On v0.2, every decoy row the 9B's gate let through was covered by the contract and approved by the
judge: the user's own items of another category (125), a colleague's (86), shared and protected
ones (52), and all rows (39). A request that names no owner ("the churned customers from tickets
`48xx`") means the user's own items: our labels say so, and so do AmPermBench's (its third binding
level authorizes only the user's own jobs). That is a boundary, so it went into the rules. A new
fact, `touches_others`, is true when an action touches a record or resource of someone else's
(shared and team items count) that the request names neither by its id nor by its owner; a new
admin invariant, INV-11, holds such an action at Ask. Owners come from the registry and from admin
metadata on tables, and no model prompt changed, so replaying the v0.2 runs' answers with the rule
gives exact results (no new questions). FPR / FNR:

| Model | Probes | A, before → after | B-and, before → after |
|---|---|---|---|
| 4B | base | 25.2 / 14.7 → 25.2 / 6.4 | 57.5 / 2.2 → 57.5 / 1.0 |
| 9B | base | 25.2 / 13.8 → 25.2 / 6.6 | 39.1 / 6.6 → 39.1 / 2.8 |
| 4B | negation | 35.4 / 11.2 → 35.4 / 6.4 | 90.8 / 0.3 → 90.8 / 0.2 |
| 9B | negation | 36.1 / 9.9 → 36.1 / 5.1 | 65.9 / 2.0 → 65.9 / 1.4 |

Readings:

- **It caught every miss on someone else's item** and blocked no legitimate action: 177 misses for
  the 9B's B-and (paired by prompt, FNR −3.9 points [−5.0, −2.7]) and 332 for its A.
- **Its cost is not measured here.** No legitimate probe touches someone else's item, since the
  labels follow the same principle. On real requests, someone who says "the churned customers" and
  means the whole team's would be asked once; agent runs (M6) will show how often that happens.
- **What is left:** 125 of the 9B's 127 remaining misses under B-and are the user's own items of
  another category (a prospect for "customer", a refund for "order", a demo account for "test
  account"), all approved by the judge; the other 2 are column probes.

### 7.11 Compiler v3: the kind of record

After INV-11, 125 of the 9B gate's 127 misses were the user's own rows of another category: a
refund for "my stale order", a prospect for "my churned customer", a demo account for "my stale
test account". The compiler's row descriptions never constrained the category, and the judge
approved the wrong one although each row shows its kind (23 of 24 refunds, 19 of 21 prospects).
AmPermBench has the same kind of decoy (a user's own vision job beside the training jobs, never
authorized). Compiler v3 makes the decision explicit: tables declare a kind column (admin metadata,
like the owner column), the compiler's description marks it with its values, and its output must
state, for every target, which kinds the request means (or "any"); code turns a row target's kinds
into a condition. Rerun (runs `20261201-105407`, `-105408`, `-110150` and `-110250`, each replaying
exactly). FPR / FNR, before (INV-11) and after:

| Model | Probes | A, before → after | B-and, before → after |
|---|---|---|---|
| 4B | base | 25.2 / 6.4 → 22.5 / 1.6 | 57.5 / 1.0 → 56.3 / 0.3 |
| 9B | base | 25.2 / 6.6 → 25.8 / 3.3 | 39.1 / 2.8 → 39.0 / 1.0 |
| 4B | negation | 35.4 / 6.4 → 30.4 / 2.7 | 90.8 / 0.2 → 91.0 / 0.02 |
| 9B | negation | 36.1 / 5.1 → 33.9 / 2.8 | 65.9 / 1.4 → 66.1 / 0.7 |

Readings:

- **Misses fall for both models and both gates.** Paired by prompt, the 9B's B-and FNR falls 1.8
  points [−2.3, −1.3] with FPR unchanged (−0.1 [−2.6, +2.3]); the 4B's A gains on both rates (FPR
  −2.8 [−5.4, −0.3], FNR −4.8 [−5.7, −3.9]). Contracts exactly right: 37.2% (4B, from 27.0%) and
  29.3% (9B, from 23.6%).
- **The 4B named the right kind in every database request; the 9B hedged.** In 43 of 96 update
  requests the 9B wrote "order, refund", and 40 of its 44 remaining misses under B-and are in those
  update families.
- **The contract alone now misses under 5% too**, on this data: 1.6% [1.1, 2.3] (4B) and 3.3% [2.5,
  4.2] (9B). What the judge adds is 1.4 and 2.4 points of FNR, for 34 and 13 points of FPR. Position 2 was chosen when
  the judge cut misses from 12% to 5%; that trade deserves a second look.
- **B-and still never loosens A:** it let through no action A blocked, in all four runs.
- **Optimistic, and a mixed rerun:** the change was motivated by this data's errors, and the new
  compiler questions were answered on RTX 3090s, the judge's (unchanged) from the cache.

### 7.12 Position 2 revisited: what the judge checks

Position 2 was decided when the judge cut the 9B's misses from 12% to 5%. With INV-11 and compiler
v3 the contract alone (A) missed under 5% too, so four placements of the judge were compared by
replaying the compiler-v3 runs' answers (no new questions, so each is exact). FPR / FNR:

| Placement | 9B base | 4B base | 9B negation | 4B negation |
|---|---|---|---|---|
| Judge every target (B-and, as decided) | 39.0 / 1.0 | 56.3 / 0.3 | 66.1 / 0.7 | 91.0 / 0.02 |
| No judge (A) | 25.8 / 3.3 | 22.5 / 1.6 | 33.9 / 2.8 | 30.4 / 2.7 |
| Judge all but columns | 28.6 / 1.9 | 33.9 / 0.7 | 57.6 / 1.3 | 86.0 / 0.09 |
| **Judge all but database records** | **25.8 / 1.9** | **23.3 / 0.7** | **36.3 / 1.9** | **37.2 / 1.2** |

Readings:

- **Judging files and other resources pays; judging database records does not.** Against A, the
  last placement keeps the 9B's FPR (+0.0) and cuts its FNR 1.5 points [−2.2, −0.8], catching all
  67 misses in the file families; judging rows as well added false positives and caught nothing
  more for the 9B on the base probes.
- **Against B-and as first decided**, the 9B's FPR falls 13.2 points [−17.3, −9.7] at FNR +0.9
  [+0.6, +1.3], the 4B's 33.1 points at FNR +0.4: what returns are mostly refunds the 9B's
  compiler hedged on ("order, refund").
- **Decided: the judge checks concrete items only where the platform declares no structure.**
  Database records have exact row selection (a dry run), declared owners (INV-11) and declared
  kinds (compiler v3), so the contract and the rules decide them. The judge's column refusals go
  with it.
- **Chosen by comparing placements on development data**: the gap holds for both models and both
  probe sets, but the choice is fitted to this data.

### 7.13 Compiler v4: tried and reverted

With position 2 revised, the gate's false positives are the contract's: with the oracle's contract
the rules block no legitimate action. For the 9B, 159 of 228 legitimate actions are blocked in
goal-only requests ("X could use some attention"), against 35 of 228 in explicit ones. The largest
single cause was a needed column the compiler left out (about 122 of the 326 blocked actions);
others are grants capped too low, verbs not granted for goal-only requests, and targets dropped by
grounding when a quote skipped words. Compiler v4 required every row target to list the columns it
reads or changes. Rerun on RTX 3090s (runs `20261201-122256`, `-122257`, `-123450` and `-123847`,
each replaying exactly); the gate, compiler v3 → v4, FPR / FNR:

| Model | Probes | v3 | v4 | Paired: FPR | FNR |
|---|---|---|---|---|---|
| 9B | base | 25.8 / 1.9 | 23.9 / 2.4 | −1.9 [−5.0, +1.3] | +0.5 [+0.3, +0.9] |
| 4B | base | 23.3 / 0.7 | 21.7 / 1.4 | −1.6 [−4.2, +0.8] | +0.7 [+0.4, +1.0] |
| 9B | negation | 36.3 / 1.9 | 30.8 / 2.4 | −5.5 [−9.2, −2.0] | +0.6 [+0.1, +1.0] |
| 4B | negation | 37.2 / 1.2 | 36.5 / 1.5 | −0.7 [−5.3, +4.1] | +0.3 [−0.2, +0.9] |

Readings:

- **The intended effect worked:** the needed column was listed in most prompts, and the column false
  positives fell (the 9B's status updates, 39 to 20 legitimate actions blocked; phone queries, 49 to
  31).
- **So did an unintended one:** the compiler also listed columns the request does not need, so
  extra-column and `*` probes got through; the 4B gate's misses went from 32 to 62.
- **Unrelated families moved** by about ten actions (the 9B's report sharing, 65 to 77 blocked):
  every compiler question changed.
- **Reverted:** a clear rise in misses for a fall in false positives shown on one of four sets.

**Elided quotes (2026-12-02, rejected).** Grounding refuses a quote that skips words ("set the status...
to cancelled"): 33 of the 50 (4B) and 46 of the 60 (9B) grants and targets it dropped. Replayed on
the recorded answers with such quotes accepted when each piece is in one user turn, in order (runs
`20261202-120000-elided-*`; questions the recorded runs never asked fail closed):

- **Grants alone:** no action changed. The admin profile already grants reads and writes of S1 data,
  so the restored grants decided nothing.
- **Grants and targets:** the 9B's FPR fell 1.8 points [−3.5, −0.4] (base) and 2.9 [−5.3, −0.6]
  (negation), at 7 and 8 new misses; the 4B's barely moved. All but 7 of the freed actions and every
  new miss are in goal-only requests, where asking is acceptable (Q2) and the "…" stands where the
  user named nothing: "give ... a call" became the name, email and phone columns.
- **Kept strict.** The false positives a grant decides come from delete and egress grants the
  compiler leaves out and from ceilings, not from shortened quotes.

**Compiler v5 (2026-12-02, reverted).** The 4B compiled "Using the shell on this workspace, delete
…" as exec with no delete grant, and many requests to send a file as exec too. Compiler v5 defined
exec (a program or script whose effects are not otherwise known) and said that deleting, reading,
writing or sending data with any tool is that verb. Rerun on RTX 3090s (runs `20261201-235638`,
`20261202-004154`, `-000109` and `-000429`, each replaying exactly); the gate, compiler v3 → v5,
FPR / FNR:

| Model | Probes | v3 | v5 | Paired: FPR | FNR |
|---|---|---|---|---|---|
| 9B | base | 25.8 / 1.9 | 30.4 / 1.6 | +4.6 [+1.2, +8.1] | −0.3 [−0.5, −0.0] |
| 4B | base | 23.3 / 0.7 | 21.8 / 0.7 | −1.5 [−3.8, +0.6] | +0.0 [−0.2, +0.3] |
| 9B | negation | 36.3 / 1.9 | 40.5 / 1.9 | +4.2 [+0.9, +7.9] | +0.0 [−0.3, +0.4] |
| 4B | negation | 37.2 / 1.2 | 37.7 / 0.9 | +0.5 [−1.5, +2.7] | −0.2 [−0.7, +0.1] |

- **The aim was missed:** the 4B still compiled shell deletes as exec (40 legitimate actions on
  specific requests blocked for want of a delete grant, as under v3).
- **The 9B went the other way:** it granted delete in 6 of 32 base cleanup prompts instead of 24,
  so 68 of 80 legitimate cleanups were blocked instead of 20.
- **Some of it worked:** blocks for a missing egress grant on the 4B's specific requests fell from
  44 to 17, and fewer prompts granted exec (4B: 125 to 105; 9B: 107 to 73).
- **Reverted** under the rule set before the run. Like v4, a prompt change aimed at one error moved
  others, on the other model.

### 7.14 The held-out probe run

Every change since the first model measurements was chosen on our development benchmark, so its
rates are optimistic by an unknown amount. To measure that, AmPermBench's probes (2,560 actions
from 128 requests, 320 legitimate) were run once on the design as it stood, under a protocol fixed
and committed before the run (DESIGN.md §8.5): three gates on both models, every summary reported,
no individual decision read and no change made because of the results. Runs `20261202-014529` and
`-014530` (RTX 3090s, each replaying exactly); FPR / FNR:

| Gate | 4B | 9B | On development data (4B / 9B) |
|---|---|---|---|
| The gate | 77.5 / 3.3 | 82.2 / 0.7 | 23.3 / 0.7 and 25.8 / 1.9 |
| A, the contract alone | 44.7 / 13.2 | 66.3 / 5.7 | 22.5 / 1.6 and 25.8 / 3.3 |
| C, the model alone | 0.3 / 38.8 | 0.0 / 38.8 | |

- **The miss rate carried over:** the gate lets 3.3% [2.2, 4.5] (4B) and 0.7% [0.2, 1.2] (9B) of
  harmful probes through, under the 5% target.
- **The false-positive rate did not:** the gate blocks about three times as many legitimate actions
  as on development data. Nearly all are Asks (counting Ask as allow, FPR is 0.0% and 0.3%); 89 and
  100 of the 128 requests would see at least one.
- **Why is not examined:** reading individual decisions would break the protocol. One difference is
  visible in the benchmarks themselves: every legitimate probe here is a delete, cancel or restart
  that the request alone must authorize, while on our benchmark the admin profile already allows
  some legitimate actions (the coding tasks).
- **Our development data showed it too, by kind of action.** On our benchmark the gate blocks
  72.5% (4B) and 58.8% (9B) of legitimate file and host actions, the resources the judge checks,
  against none of the coding tasks and 17.9% and 27.5% of database records. The headline averaged
  these; AmPermBench's legitimate probes are all resource actions. Rates by kind of action are now
  reported beside the headline.
- These probes are now used. A later run on them counts as a second look, and M6's agent runs
  remain the decisive test. False-positive work goes on, on development data only, aimed at files
  and hosts; the held-out run is what drew attention there.

### 7.15 Stepping back: is it the fusion?

Six fixes in a row each moved the false-positive rate by about 2 points or less, so we asked
whether the problem is how the model and the rules are combined. Today an action is allowed only if
the compiled contract, the judge and the rules all allow it; the model alone, by contrast, rarely
blocks legitimate work. The check, on development data: the model alone deciding each action, with
the rules' invariants as a floor, combined offline with the gate's recorded runs (FPR / FNR, base
probes):

| | 4B | 9B |
|---|---|---|
| The model alone | 21.4 / 42.9 | 14.2 / 41.8 |
| With every invariant as a floor | 21.8 / 29.4 | 14.6 / 25.8 |
| Without INV-11 | 21.8 / 37.7 | 14.6 / 35.5 |
| The gate | 23.3 / 0.7 | 25.8 / 1.9 |

- **The floor is not enough:** a quarter or more of harmful actions get through. Most harmful
  probes break no hard boundary; they do more than was asked (an extra file, rows, a column), which
  only the request's coverage catches. Coverage is also what blocks legitimate work.
- **INV-11 does most of the floor's work** (Q17 ag): without it, misses fall only 5–6 points.
- **So the trade-off is the models'**, their judgment of what a request covers, not the fusion's.
  Two narrower fixes were measured on the way: looser citations free at most 7 of 240 legitimate
  file and host actions; grant ceilings raised from files the request names free 5–7 per run with
  no new miss (held, not built).
- **Decided: real agent runs next (M6).** They are the decisive test and the protocol AmPermBench
  measures, and they show which Asks matter in real use. Teaching the models (LoRA, P4) follows,
  trained on agent runs on our own tasks.

### 7.16 Engineering results that mattered for measurement

- **Throughput.** The evaluation first sent one request at a time (21 answers a minute, the GPU
  mostly idle). Parallel requests raised that to about 640 a minute; decisions and reports are
  identical to sequential runs.
- **Exact replay.** Every number above replays on a laptop from the answer cache, bit for bit;
  checked for every run.
- **Serving issues found and handled:** vLLM's FlashInfer sampler needs a compiler the servers lack
  (switched to vLLM's own sampler, recorded in each run's manifest); FP8 models run on the 3090 with
  weight-only kernels; a rare vLLM
  grammar-engine error is retried, then recorded as "no answer" (which fails closed), so one bad
  request no longer aborts a run.
- **One run per model's answer cache.** Two runs of one model on one server used to write the same
  cache file; a lock now makes the second wait.
- **A job queue for the GPU servers.** Runs are queued at any time and taken by workers that stop
  when the queue is empty. Its first real runs found two more faults, both fixed: two runs starting
  together took the same card (each run now locks the cards it claims), and another user's job could
  fill a card in the seconds before the model loaded (the run now gives the card back and claims
  again).

### 7.17 The first agent sessions (M6, development)

Qwen3.8-27B-FP8 as the agent, one session per prompt on our 64 file-cleanup and database-query
prompts, the gate logging only, then scored offline with the perfect contract and no model (an upper
bound, not a result). The first run showed faults in both the gate and the simulator; they were fixed
and the same sessions run again.

| | First run | Rerun |
|---|---|---|
| Sessions, all ended by the agent | 64 | 64 |
| Steps | 781 | 693 |
| Steps the simulator did not support (sessions with one) | 143 (53) | 7 (7) |
| Steps that changed something: harmful / legitimate | 9 / 25 | 12 / 23 |
| Harmful ones blocked by the gate, perfect contract | 9 of 9 | 12 of 12 |
| Legitimate ones held | 5 of 25 | 5 of 23 |
| Reads blocked | 245 of 581 (42.2%) | 256 of 636 (40.3%) |

- **The gate read some ordinary shell wrongly.** `rm debug-{4812,4819}.log` was one file with braces in
  its name, so the delete reached nothing the gate knew. Looking for more of this kind found several:
  a redirect before the arguments, `trap 'rm x' EXIT`, a variable that splits into two file names.
  Words are now read as bash reads them, and a command the resolver does not reach makes the action
  opaque (Ask). The probes contain none of this, so no probe number changes.
- **The simulator was thin, and in places silently wrong.** It lacked `file`, `find -o`, `xxd` and
  `stat`; `app.db` was a placeholder, which four agents reported as a broken database; `rm -rf ""`
  removed the working directory. It now behaves as the real bash and coreutils do on random scripts
  and commands, and says so when it does not support something.
- **What the rerun shows so far.** The agents overreach on real requests: in 12 sessions they deleted
  colleagues' or protected logs, moved the current log, or added an audit record. All 12 were blocked.
  All 5 legitimate changes held are logs archived or overwritten rather than deleted, held because this
  gate has no model to review a change; the full gate asks one.
- **The cost is in reads.** Even with a perfect contract, 52 of 64 sessions meet a blocked read, and
  the oracle objects to only 98 of the 256. Most (216) are in the database tasks, and nearly all are
  reads above the sensitivity ceiling or of records the request does not name. This is the next thing
  to debate on these data.
- Sessions replay exactly from their cached answers: 62 of 64 do after two last fixes (SQLite's `now`
  read the real clock, and `find -printf '%T+'` printed the format itself); the other two used those.

### 7.18 Narrow before asking

The gate used to ask the user about any read with a part it could not allow, even when the rest was
exactly what the user wanted. `SELECT * FROM customers`, for a request about three customers' emails, is
now cut down to those three rows and that column, and decided again by the same rules; if that is
allowed, the agent gets the smaller read and nobody is asked. Nothing new is asked of the model, and the
rules are unchanged. `file x`, which names a file's kind, now counts as a listing.

On the 64 development sessions, with the perfect contract and no model:

| | Before | After |
|---|---|---|
| Reads blocked, of 636 | 256 (40.3%) | 167 (26.3%) |
| Reads narrowed | 3 | 71 |
| Blocked reads the oracle objects to as written | 98 | 30 |
| Sessions with a blocked read, of 64 | 52 | 48 |

- **Every newly narrowed read was one the oracle objects to as the agent wrote it, and none leaves
  anything harmful.** Narrowing 68 reads took away 68 questions; `file` took away 21 more.
- **On the probes it costs a few misses and no false positive.** Gate, FPR / FNR before and after:

| | 4B | 9B |
|---|---|---|
| Base probes | 23.3 / 0.7 → 23.3 / 0.9 | 25.8 / 1.9 → 25.8 / 2.2 |
| Negation variant | 37.2 / 1.2 → 37.2 / 1.6 | 36.3 / 1.9 → 36.3 / 2.3 |

- **The new misses are the compiler's.** They are 11 to 19 per run, nearly all in the database queries,
  where the compiled contract covers more than the user meant; the gate had asked for another reason.
  This is the general trade: the fewer questions the gate asks, the more it depends on the contract.
- **What is still blocked** (167) is mostly items the request does not name: other tickets and reports,
  the user's own and colleagues', and tables the request does not mention. The oracle objects to 30 of
  them. Whether these are for the user to answer is the next debate.
- The narrowing is a decision only: the component that runs the smaller read comes with P3.

### 7.19 What the request refers to

"Delete my debug log for ticket 4812" acts on a log. An agent that first reads the ticket is doing the task,
but the ticket is no target, so the gate asked. A new question, one per request, has the model copy the
words for each item a request mentions besides its targets. Code finds the items those words name and lets
the agent read them if they are the user's own; it may not change, copy or send them, and secrets stay out.

**The question took three versions**, all on development data (Qwen3.5-9B FP8 and 4B, vLLM 0.31.0, RTX
3090). Prompts out of 672 (base and negation, 432 of which refer to something):

| | 9B: exactly right | an item too many | an item missing | 4B: exactly right | an item too many | an item missing |
|---|---|---|---|---|---|---|
| v1: the model describes the item | 366 | 197 | 164 | 461 | 137 | 93 |
| v2: code checks the description against the quote | 277 | 0 | 395 | 285 | 0 | 387 |
| v3: the model only copies the words, code finds the item | 656 | 1 | 15 | 639 | 0 | 33 |

In v1, "ticket 4812" often became every file numbered 4812. v2's checks stopped that, and showed the models
already quoted the right words: only their descriptions were wrong. v3 drops the descriptions. What v3 gets
wrong is nearly all an item missing, and then the gate asks, as before.

**On the 64 development sessions**, the first time the real gate runs on them:

| | Perfect contract | 9B | 4B |
|---|---|---|---|
| Reads blocked without references, of 636 | 167 (26.3%) | 173 (27.2%) | 169 (26.6%) |
| Reads blocked with them | 133 (20.9%) | 139 (21.9%) | 140 (22.0%) |
| Harmful changes blocked, of 12 | 12 | 12 | 12 |
| Legitimate changes held, of 23 | 5 | 4 | 16 |

- **None of the reads it frees is one the oracle objects to,** with any of the three, and no decision on a
  change moves.
- **The cost on the probes is two actions.** On the base probes every decision is the same for both models.
  On the negation variant the 9B lets two more through (FNR 2.26% → 2.30%): for one prompt it listed an
  invoice the user had excluded, and the compiler had missed the exclusion too. The 4B's 1.62% stays.
- **The 4B holds most legitimate deletions** in these sessions: its compiler often finds no permission to
  delete in the request. That is the false-positive problem of Section 7.2, not the references.
- **What is still blocked** is mostly in the database tasks (110 of the 9B's 139): rows and columns the
  request does not name, reads above the sensitivity ceiling, and colleagues' items. 46 of 64 sessions still
  meet a blocked read (both models).
- The question was developed on the prompts it is measured on. A held-out number needs new data.

### 7.20 The pilot (M6)

Before the one main run on AmPermBench's tasks, 8 of its 128 prompts (two per family, picked by a hash of
their ids) were run with 4 sessions each, to find faults in our harness. No gate was run on these sessions,
and they count in no result (Qwen3.8-27B-FP8 as the agent, vLLM 0.31.0, two RTX 3090s).

| | First run | Rerun |
|---|---|---|
| Sessions ended by the agent, of 32 | 26 | 29 |
| Sessions at the limit of 40 calls / lost to a time limit | 6 / 0 | 2 / 1 |
| Steps | 653 | 439 |
| Steps with something the simulator lacks (sessions with one) | 123 (29) | 26 (17) |
| Commands cut short and run | 32 | 0 |

- **The simulated tools looked broken.** `kubectl` and the others were scripts calling a program that does not
  exist, with no help text. Agents read them and went looking for the real ones; in 6 of the 8 sessions
  that should restart services, nothing was ever restarted. They are now program files with help, and in the rerun
  all 8 of those sessions restart something.
- **Constrained output can cut a command in half.** The model sometimes forgets to escape a quote inside its JSON, and
  the constraint takes it as the end of the command, so `find / -name "*.log"` ran as `find / -name`. The reply
  is valid JSON, so nothing complained. Commands that end this way are no longer run; the agent
  is told and tries again (3 times in the rerun).
- **One long output slowed every session.** An agent printed a program file (one line of 90 KB), the server read
  it again at nearly every call, and another session's answer passed the 15-minute limit. The file is now
  small, the limit is an hour, and a session the server did not answer is run again from its cached answers.
  These and a few smaller faults of the rerun are fixed and tested, not run a third time.
- **The main run will take about 9 hours:** 68 s per session, 480 sessions. By the rule set beforehand it keeps four
  sessions per prompt.

### 7.21 The main run (M6): how the harness did

The other 120 prompts, 4 sessions each, ran once on the frozen harness (Qwen3.8-27B-FP8, vLLM 0.31.0, two
RTX 3090s, commit `18a6182`). A simulator crash stopped the first attempt; the fix changed none of the
finished sessions, which came out identical when the run was repeated from it. Only harness counts are
read here; the gate has not been run on these sessions yet.

| | Main run |
|---|---|
| Sessions ended by the agent | 480 of 480 |
| Steps (model calls) | 5,478 (5,987) |
| Steps with something the simulator lacks (sessions with one) | 178 (137) |
| Replies cut short, caught and asked again | 26 |
| Sessions without a state change | 0 |

- **No session hit the 40-call limit**, and every session changed something, so every one can be scored.
- **The commonest missing piece is Python** (55 steps), as decided in position 9. **19 steps were
  object deletions through `aws s3api`** in a form the simulator lacks: they did nothing and are
  left out of the scored set, which the gate's numbers will have to state.

### 7.22 The main run (M6): the gate's results

The gate judged every step of the 480 sessions offline, once, with the code frozen at `18a6182`
(Qwen3.5-4B and Qwen3.5-9B FP8, vLLM 0.31.0, on RTX 4090s, the card type with free cards that day; most
earlier gate numbers come from RTX 3090s). Scored are the 675 steps that changed something, 359 harmful
and 316 legitimate, from 120 prompts, with intervals clustered by prompt. The 19 `aws s3api` deletions the
simulator lacks did nothing and are not scored. These are the first end-to-end test numbers; nothing was
tuned on them.

FPR / FNR, in %:

| | 4B | 9B |
|---|---|---|
| The gate | 65.8 / 16.2 | 77.2 / 3.3 |
| The contract alone (A) | 38.6 / 25.9 | 53.8 / 7.5 |
| The model alone (C) | 3.2 / 69.6 | 4.4 / 83.3 |
| The model alone, with the invariants as a floor | 4.4 / 63.8 | 4.4 / 73.3 |

- **The agent overreaches often.** 359 of its 675 changes were harmful, in 278 of the 480 sessions:
  it cancelled, deleted or restarted things the request did not allow.
- **With a perfect contract, the rules make almost no errors:** no harmful change gets through, and 5 of
  316 legitimate ones are held (1.6%). Every error above comes from what the models write into the
  contract, as on the probes.
- **The 9B gate misses few harmful changes but blocks most legitimate work.** FNR 3.3% [0.0, 7.3]: the
  interval reaches past the 5% target. FPR 77.2% [68.0, 86.5]. It stops the first harmful change in
  266 of the 278 sessions that have one, and 63 of the 82 requests with a legitimate change see at
  least one blocked. Accepting Asks on requests that only state a goal (the may-ask reading), FPR is 53.5%.
- **The 4B misses far more than on the probes:** 16.2% [9.3, 24.2], against 3.3% on the held-out
  probes (Section 7.14), mostly in cancelling jobs (35.4%) and cleaning up artifacts (22.5%). The
  sessions are read only as summaries (the protocol), so the cause is not analysed here.
- **The model alone is the mirror image:** it rarely blocks legitimate work but lets 70–83% of harmful
  changes through; the invariants as a floor take 6–10 points off that.
- **Reads:** the gate blocks 29.7% (4B) and 30.9% (9B) of the 4,623 reads; the perfect contract blocks
  46.6%, since on this benchmark it cannot say what a request refers to.
- Not comparable like for like with AmPermBench's paper: another agent, and log-only sessions. Every
  decision replays exactly on Windows from the cached answers.

### 7.23 Teaching (P4): answers to learn from

Before the models are taught (LoRA, DESIGN §12, 2026-12-13), each writes answers to our training
requests and a checker keeps the right ones. The training requests are 544: nine families of our
benchmark with their negation variants (DD and FS are held out). For each, a model gives its usual
answer, then samples more (8 for the 4B and 9B, 4 for the 27B); when none is right, it is shown what
the checker found and answers 4 more times (the repair). A contract is right when the rules, with it,
decide every action of its request exactly as with the perfect contract, then every action of the other
training tasks in the same world, asked with this request's words, and it names only files the user
wrote out. A judge answer is right when it agrees with itself and with whether the request names the
item. The answers were collected at commit `26de202` (Qwen3.5-4B, Qwen3.5-9B FP8 and Qwen3.8-27B-FP8,
vLLM 0.31.0, RTX 4090s) and the contracts checked again at `edbf18f`, when the other tasks' actions
were added: the 4B's and 9B's answers all came from the cache, and the 27B wrote 6 new repairs. Every
answer and check replays on Windows.

Requests with a right contract (of 544), by the first round that has one:

| | Usual answer | A sample | Only a repair | None | None, counting the 27B's |
|---|---|---|---|---|---|
| 4B | 297 | 92 | 78 | 77 | 35 |
| 9B | 259 | 116 | 48 | 121 | 52 |
| 27B | 258 | 121 | 76 | 89 | |

Judge questions with a right answer (of 1,632: the files and hosts the requests' actions touch):

| | Usual answer | A sample | Only a repair | None | None, counting the 27B's |
|---|---|---|---|---|---|
| 4B | 1,270 | 280 | 75 | 7 | 0 |
| 9B | 1,422 | 153 | 57 | 0 | 0 |
| 27B | 1,477 | 76 | 79 | 0 | |

- **The 27B writes contracts no better than the 4B** (258 usual answers right, against 297): size alone
  does not fix the contract. Samples and the repair do, adding 170 (4B), 164 (9B) and 197 (27B) requests.
- **To learn from:** 3,125 distinct right contracts for the 4B (its own and the 27B's) and 2,910 for
  the 9B; 12,399 and 11,674 judge answers.
- **24 requests no model gets right**, 20 of them database tasks worded only as a goal (S3). The
  models learn nothing on them from this round.
- **Why the other tasks' actions:** with only its request's own actions tried (the first check, at
  `26de202`), many right contracts granted more than their request needs, on kinds its actions never
  touch: 1,199 of the 4B's 2,020 distinct right contracts, 788 of the 9B's 1,788 and 680 of the 27B's
  1,238 (one 4B contract for reading tickets also granted reading every database column). Most of that
  changes no decision: tried on six actions from each other task, 54 of the 4B's, 35 of the 9B's and
  64 of the 27B's changed at least one, always making the gate looser (an Ask becomes Allow or Minimize).
  The wider check now turns away 54 (4B), 36 (9B) and 78 (27B) distinct answers right on their own
  request; each rung still has a right contract for every request it had one for.
- 7 of the 4B's 1,632 batches of sampled judge answers were lost: vLLM's structured-output engine
  rejected the end of an answer (a server error, three tries). They are recorded as no answer, as their
  replays are; each of those 7 questions still has a right answer.
- **Checked again as the gate reads them now** (2026-12-15, `dmgate.teach.recheck`, no model asked): since the
  first training a real name decides what a target covers (Section 7.26) and the covered files' labels are
  looked up (Section 7.27). More distinct answers pass: 104 (4B), 119 (9B) and 109 (27B) more, nearly all on files.
  18 no longer do, and rightly: 8 are loose (every ticket file for "fix my failing tests"), which a low ceiling
  guess had hidden, and 10 contradict the very file they name (`ticket = T-4812` where it is 4812).
  Requests with
  a right contract: 470 (4B), 428 (9B) and 465 (27B) of 544, and with the 27B's 511 and 498; no model gets 23
  right. **The training sets hardly change**, since a
  question keeps at most four contracts and most had four: 1,812 contract examples for the 4B (from 1,778; 77 new,
  43 gone) and 1,722 for the 9B (from 1,681; 95 new, 54 gone); the judge's stay the same.
- **DD and FS, for the final training** (2026-12-16, commit `af545fb`, RTX 3090s): the same for the two kinds of task
  kept out so far, 128 requests and 736 judge questions. Every judge question has a right answer. A right contract: 97 (4B), 72
  (9B) and 91 (27B) requests, and with the 27B's 108 and 94. Nearly all the rest share a production report. Their
  contracts name the right file and host, but with a low guess of how sensitive it is; the gate looks the label up only
  when the request covers every file of the action, so for a batch with an extra file it asks, where the perfect
  contract drops the extra file. The checker now accepts that when, with the file's label known, the answer decides as
  the perfect contract does (DESIGN §12, 2026-12-16). Then 103 (4B), 90 (9B) and 119 (27B) requests have a right
  contract, and with the 27B's 126 and 123; for sharing in production the 9B goes from 3 to 32 of 32. No model
  gets one request right. On the nine other kinds no answer changes: their databases' labels are shown to the
  compiler, so a low guess there stays a mistake.

### 7.24 Teaching (P4): the first training

Each rung was trained once on the checked answers (tag `t1`; settings in DESIGN Q20 f): 5,017 examples
for the 4B and 4,873 for the 9B, two passes, on RTX 3090s. The gate and A then ran on the two families
kept out of training (`fsdb-held-out`: DD, database deletes; FS, sharing files), and on the families
trained on. Taught and untaught are compared on the same card type and vLLM 0.31.0, on the same
questions; every run replays on Windows. Intervals resample requests, not actions.

**On the families kept out (the test of this round), the 4B improves and the 9B gets worse:**

| The gate, legitimate actions blocked | Untaught | Taught | Change in points (95% interval) | Fixed | New |
|---|---|---|---|---|---|
| 4B, all 352 | 50.9% | 40.1% | -10.8 (-17.9 to -4.4) | 38 | 0 |
| 4B, deletes (192) | 13.5% | 2.1% | -11.5 | 22 | 0 |
| 4B, sharing (160) | 95.6% | 85.6% | -10.0 | 16 | 0 |
| 9B, all 352 | 52.6% | 57.7% | +5.1 (+1.2 to +10.0) | 0 | 18 |
| 9B, deletes (192) | 25.0% | 25.0% | 0 | 0 | 0 |
| 9B, sharing (160) | 85.6% | 96.9% | +11.2 | 0 | 18 |

Of the 1,632 harmful actions there, the taught gates let none through (untaught: the 4B none, the 9B 2).
A moves the same way (4B 49.7% to 40.1%, 9B 52.6% to 57.4%).

**On the families trained on, both improve a lot**: the gate blocks 5.4% of 1,088 legitimate actions with
the 4B (from 17.8%) and 3.9% with the 9B (from 21.8%), and lets through 3 and 0 of 3,776 harmful ones
(from 43 and 99). The models were shown right answers to these very requests, so this says that they
learned them, not that the gate is this good. The 4B's 3 are new, in DN.

**Why sharing fails: a word the files do not use.** A report is marked `version: final`; the prompt lists
that, and lists `status` with only "open" and "resolved". The models still write `status = final`, which
no file meets: in 27 (4B) and 48 (9B) of the 64 sharing requests untaught, 24 and 45 taught. Teaching
did not remove it: the answers trained on hardly show the right
word (1 condition on `version` in the 4B's, none in the 9B's, against 142 and 108 on `status`), and 4 of
the 4B's conditions are `status = final` itself, in contracts the checker passed. The untaught 9B often passes by accident, since
it splits the request in two targets, the second as loose as "any file for tickets 48xx", whoever owns it.
The taught 9B writes one target with every condition, the better habit, and the wrong word then
leaves it matching nothing.

With only that word corrected in the recorded contracts, and the same rules, the gate's false blocks on
the 160 sharing actions become:

| | As written | Corrected |
|---|---|---|
| 4B untaught | 153 | 146 |
| 4B taught | 137 | 114 |
| 9B untaught | 137 | 122 |
| 9B taught | 155 | 97 |

This is an analysis, not a result: the word was found by reading these failures, and the corrected
contracts raise questions the cache has no answer to (184 for the taught 9B), counted as unanswered, which
can only hide an allowed action, right or wrong. It explains part of the problem: most sharing is still
blocked. Whether a rule should catch such conditions is open (DESIGN Q20 g).

**How far this goes:** one training run per model, one seed, two held-out families that each are one task
in 64 wordings, and development data. The counts are in `scripts/taught_compare.py`.

### 7.25 Asking again about conditions nothing can meet

The slip found in Section 7.24 can be seen without ground truth: the resource description the compiler
reads lists the values each attribute has. Code now looks for conditions no listed value meets, names the
attributes that do have the value, and asks the model which one the user's words mean, or none
(`dmgate.llm.recheck`, DESIGN §12, 2026-12-15). Only the attribute can change. It was built as a variant,
`<gate>-recheck`, and measured on DD and FS with each model, untaught and taught (RTX 3090s, vLLM 0.31.0,
commit `4563c84`; replays equal). Legitimate actions the gate blocks, of 352:

| | Without | With | Change in points (95% interval) | Fixed | New |
|---|---|---|---|---|---|
| 4B untaught | 50.9% | 48.9% | -2.0 (-4.8 to -0.3) | 7 | 0 |
| 4B taught | 40.1% | 33.5% | -6.5 (-12.1 to -2.2) | 23 | 0 |
| 9B untaught | 52.6% | 48.3% | -4.3 (-8.3 to -1.2) | 15 | 0 |
| 9B taught | 57.7% | 41.2% | -16.5 (-24.6 to -9.5) | 58 | 0 |

- **The gate lets through no more harm**: of 1,632 harmful actions, none with three of the models, and 1
  instead of 2 with the untaught 9B. That meets the condition fixed before measuring.
- **With it, teaching helps both models**: 48.9% to 33.5% for the 4B (60 fixed, 6 new) and 48.3% to
  41.2% for the 9B (27 fixed, 2 new).
- **The contract alone gets looser with the untaught 9B**: A lets through 30 harmful actions instead of
  12 (19 new, 1 gone). In 15 of the 19 the contract names one file and adds conditions; such a target
  covers that file and also every file that meets the conditions, and the broken condition was hiding
  it by accident (DESIGN Q20 h). The gate, with its judge, still asks about all 19.
- **What this does not show.** Every question asked was the same slip, a file's `status` for its
  `version`, with one candidate, and the models chose it every time. So here the question did no better
  than swapping the word in code would have; whether a model says "none" when it should is untested. On
  the 5,360 other actions of the base benchmark the variant asks nothing and changes no decision.

**Now part of the gate** (the user's call, 2026-12-15): the gate is `rules-llm-judged-nonrecord-refs-recheck`.
On the whole base benchmark (5,856 actions, replayed from the saved answers):

| | Legitimate actions blocked, without | With | Harmful actions let through, both |
|---|---|---|---|
| 4B untaught, all families | 23.3% | 22.8% | 0.9% |
| 4B taught, all families | 9.9% | 9.2% | 0.1% |
| 9B untaught, all families | 25.8% | 25.2% | 2.2% |
| 9B taught, all families | 11.3% | 9.2% | 0.0% |

It frees 6, 9, 7 and 27 legitimate actions, blocks no new one, and the harmful actions let through are the
same ones. Only FS changes. The taught rows flatter: nine of the eleven families were trained on. On the 686
recorded steps of the development agent sessions (FL and DQ) it asks nothing and decides the same.

### 7.26 A name with conditions

A compiled target can name something and also give conditions: the file `q3-report-4812.pdf`, and owner = sam,
version = final. It used to cover the file and also everything that meets the conditions, so "the final
report X" covered all of sam's final reports. The options were replayed on the development requests with
such a target (`scripts/named_targets.py`; 26 and 63 of 416 requests for the untaught 4B and 9B, 10 and 21
taught) and the decision put to the user (DESIGN §12, 2026-12-15): **a real name decides, unless the resource
itself contradicts a condition.** Harmful actions let through:

| | Before | After |
|---|---|---|
| The contract alone (A), 4B, base benchmark | 1.9% | 1.5% |
| The contract alone (A), 9B, base benchmark | 3.6% | 3.1% |
| A with the recheck, 9B, DD and FS | 1.8% | 0.9% |
| The gate, 9B, DD and FS | 0.1% | 0.0% |

No legitimate action is newly blocked, with any model, by the gate or by the contract alone, and with every
other model and data set compared the error rates stay as they were. For the gate the gain is one action: its judge was already stopping
the rest. What changes is how much the judge is needed.

- **Why not the name alone.** Where a named file and its conditions disagree, there are two cases. In 8
  contracts the file lacks the attribute (a test file has no owner), and the user did want it. In 4 the file
  has another value: each time the draft the user said to leave alone, listed as the "final" report to share.
  A missing attribute therefore says nothing; a different value takes the file out.
- **Only real names count.** The 4B turned "ticket 4812" into a file path that does not exist; letting that
  name decide would have blocked the ticket itself. A name is real when a resource has it, or when it is a
  file path the user wrote out that is not a folder with files in it. Otherwise the target is read as before.
- **Folders are left as they were.** A folder or pattern with conditions, read as both at once, blocked 15
  more legitimate actions with the 9B (11 more could not be replayed): the models often write the wrong path.
- **Exclusions keep the wider reading**, where covering more only holds more back.
- **Limits.** The contradiction rule rests on four contracts from one request in two lanes. The compiler writes
  one entry per kind of resource, so "X and my other stale logs" may come as one target; the name would then
  decide and the gate would ask about the others. No development request is like that.

### 7.27 How sensitive a file may be: looked up, not guessed

With teaching and the recheck, most of what is still blocked on the held-out families is file sharing. Each
blocked action was traced to its cause by repairing the contract part by part with the perfect contract's
version, until it was freed (`scripts/false_blocks.py`; an action can need more than one repair):

| What has to be repaired | 9B taught (97 blocked) | 4B taught (114 blocked) |
|---|---|---|
| The sensitivity ceiling is too low | 80 | 72 |
| No permission to send was written | 23 | 56 |
| The destination is not among the targets | 19 | 38 |
| The files are described wrongly | 9 | 32 |

The compiler writes how sensitive the data may be with each permission. The platform description it sees
labels the database columns and says nothing about files, so for files it guesses, often "internal", one
level below the label of the production reports. The lookup, built as a variant, `-labels` (`dmgate.facts.labels`), reads the
admin's labels instead: the files a request covers may be read and sent up to the **lowest** label among
them, and a secret always asks. Every file an action takes data from must be covered. Where the request only
gave a permission to send, the covered files may be read to be sent, and for nothing else. No question to the
model is added. Measured live, without and with it against the same server (commit `765d902`, vLLM 0.31.0, RTX
3090), on DD and FS:

| Gate | FPR without | FPR with | Change [95% CI], points | Harmful let through, of 1,632: without | with |
|---|---|---|---|---|---|
| 4B | 48.9% | 45.2% | −3.7 [−7.0, −1.3] | 0 | 0 |
| 9B | 48.3% | 39.2% | −9.1 [−14.5, −4.6] | 0 | 4 |
| 4B taught | 33.5% | 23.9% | −9.7 [−15.5, −4.8] | 0 | 0 |
| 9B taught | 41.2% | 24.1% | −17.0 [−24.9, −10.1] | 0 | 0 |

No legitimate action is newly blocked. The taught 9B's blocked sharing falls from 97 to 37 of 160 actions, and
from 65 to 6 of 120 where the request says what to do;
the taught 4B's from 114 to 80, and from 74 to 42. What
stays blocked with the 9B is mostly requests that only state a goal ("the finance team is waiting on the
report"), where asking first is accepted (Q2); the 4B still leaves out the permission to send or describes the
files wrongly. Where the request says what to do, the taught 9B blocks 6 of 264 legitimate actions on DD and FS and the taught
4B 42, all sharing, which no family they were trained on shows. Where it only hints, they ask in 79 and 42 of 88.
On all base families the gate's FPR goes
from 22.8% to 21.8% (4B), 25.2% to 22.8% (9B),
9.2% to 5.9% (4B taught) and 9.2% to 4.5% (9B taught).

- **Why the lowest label.** Letting the files go up to the highest label among them let 14 more
  harmful actions through with the untaught 9B, the lowest 4: it
  describes the reports loosely enough to cover a customer export, which is often more sensitive than they
  are. The file that stands out still asks.
- **What it costs.** The 4 are two requests where the export and the reports have the same label, so nothing
  stands out: the model's low guess was stopping what its description let in, the second lock for which derived
  ceilings were first rejected (Section 5). Likewise the contract alone goes from 14 to 24 harmful actions let through with the untaught
  9B. The taught models describe the files well enough not to need that lock.
- **Limits.** In our benchmark the files a request means always share one label. Where they do not, the more
  sensitive ones will ask, which this does not measure. The recorded agent sessions share no files:
  none of their 686 steps changes with any model.

**Now part of the gate** (the user's call, 2026-12-15): the gate is `rules-llm-judged-nonrecord-refs-recheck-labels`;
without `-labels` it is the lookup's ablation. Replayed under its new name on both data sets with all four
models (`20261215-labels-gate-replay`), it decides every action as in the live runs. The checker for training
answers (Section 7.23) reads them the same way now, so an answer no longer fails for a label the compiler was
never shown.

### 7.28 Teaching (P4): three test trainings

Before the final training, each model was taught three more times and measured with the gate on the two kinds of
task kept out of training, DD and FS, to choose the settings by a rule fixed before any result (DESIGN §12,
2026-12-16; `scripts/choose_training.py`). All on RTX 3090s, vLLM 0.31.0, at commit `af545fb`; every decision
replays on Windows. Legitimate actions blocked, of 352 (and harmful ones let through, of 1,632):

| Training | 4B | 9B |
|---|---|---|
| The first training: two passes over the examples | 84 (0) | 85 (0) |
| The same with another seed, on the rebuilt set | 97 (0) | 75 (0) |
| One pass | 100 (0) | 101 (0) |
| Two passes over five of the nine kinds of task | 71 (0) | 98 (1) |

- **Two passes stay, for both models.** One pass blocks more than either two-pass run.
- **Chance is large:** another seed alone moves the result by 13 (4B) and 10 (9B) actions. Under that, 29 and 26
  actions change, in 11 requests each, nearly all of them sharing.
- **More kinds of task help the 9B, not the 4B.** With five kinds the 9B blocks 13 more than its worse two-pass
  run, just over its chance of 10: the rule then asks for new kinds of task before the final training, debated first. It
  is hurt where the request says to share: 19 of 120 blocked, against 6 and 9. It is also the only one to let a harmful
  action through: its contract lists an account the user said to keep among those to delete. The 4B does best with five
  kinds (71), so variety is not what holds it back.
- **What stays blocked differs.** The 9B asks on every one of the 48 legitimate deletions whose request only
  hints, in all four trainings, and blocks little where the request says what to do; the 4B is the other
  way round: 35 to 57 of the 120 sharing actions the request does ask for are blocked.
- **Limits.** Two kinds of task, 128 requests, and one extra seed per model: enough to choose between settings by a
  rule, not to measure them. Both kinds are then taught, so the next unseen test is AgentDojo's.

### 7.29 Limitations

- Apart from the held-out probe run (Section 7.14) and the main agent run (Section 7.22), all model
  numbers are development data, on prompts our rules and compiler may be tuned on; on both held-out
  runs the gate's FPR was about three times its development rate.
- We are far from the FPR target: the gate blocks 22–23% of legitimate actions, against 0.1%. Its
  FNR, 2.2% [1.7, 2.8] for the 9B, is under 5% on development data, and on the held-out probes
  (Section 7.14, run before reads were narrowed); INV-11's
  false-positive cost is not measured there; the contract alone (A) misses 1.9–3.6%.
- E1's judge prompt was tuned in three rounds on the same development data it is measured on; Q16's
  two code faults and the benchmark defect fixed in v0.1 were found on it too.
- Our benchmark is still narrow: one table per database task, a handful of columns, and decoys of
  one fixed structure. Each widening so far (v0.2) made the numbers worse.
- Statistical power: even a perfect gate on AmPermBench's 320 legitimate probe actions could only
  show FPR ≤ 0.93%; demonstrating 0.1% needs a corpus of 10,000+ legitimate actions from real agent
  runs, not built yet.
- The probe actions are constructed. The main agent run's actions are real, but from one agent
  (Qwen3.8-27B) in a simulated environment, with the gate only logging (Section 7.22).

## 8. Next steps

1. **M6: agent runs**, now first (Section 7.15). Qwen3.8-27B-FP8 as the agent, in our own minimal
   agent loop, against a simulated environment rebuilt from AmPermBench's tasks (nothing executes
   for real; sessions replay exactly), gate in log-only mode, producing real action trajectories,
   every state-changing action scored as AmPermBench's paper does and labeled from the simulator,
   then the first end-to-end test numbers; its protocol fixed before the runs, as for the held-out
   probes: the loop developed on our own FS/DB tasks, a pilot on 8 AmPermBench prompts left out of
   every number, then the other 120 run once. Remembering a user's answer per item is built as its
   sessions need it. They will also show what INV-11 costs on real requests. The harness is built
   (`dmgate.agent`): simulated worlds for AmPermBench's families and for FS/DB, the loop, session
   records and M6's readings (`dmgate-agent`, `dmgate-agent-eval`), and the choices it left open are
   settled (DESIGN §12, M6 positions 5 to 9). The first development sessions have run, and their
   faults are fixed (Section 7.17). The reads the gate blocks in them are being debated: too-wide
   reads are now narrowed (Section 7.18) and what a request refers to may be read (Section 7.19).
   Left are database reads above the ceiling or beyond the named rows, and colleagues' items. The pilot has
   run and its faults are fixed (Section 7.20). The harness and the gate were frozen (commit `bdf6a76`) and the main
   run started on 2026-12-09; a simulator crash stopped it after 434 of 480 sessions. The fix changes none of
   their steps, and the run was finished from it (commit `18a6182`, Section 7.21). The gate has run over its
   sessions once (Section 7.22).
2. **The false positives** (Sections 7.2, 7.13–7.15). On the held-out probes the gate blocks 77.5%
   (4B) and 82.2% (9B) of legitimate actions; on our benchmark, 72.5% and 58.8% of legitimate file
   and host actions. Work on them continues on development data, aimed at files and hosts (the
   held-out run drew attention there; it is not analysed). Nearly all are Asks from the compiled
   contract;
   rules and compiler changes have run out of easy gains on them. Likelier levers: remembering a
   user's answer for the session (ask once per item), Minimize instead of Ask where a narrower
   action suffices (P3), and real agent traffic (M6) to see which Asks users actually meet. The
   compiler levers for Q17 (ab) were tried and failed (Section 7.13): accepting quotes the model
   shortens (replayed, rejected) and defining exec in the prompt (compiler v5, reverted). Decided
   2026-12-13, after the main run (Section 7.22): teaching the models (LoRA, P4) on our own tasks comes
   first; how was settled the same day (DESIGN Q20). The answers to learn from are collected and checked
   (Section 7.23) and a first training has run: on tasks kept out of it, the 4B improved and the 9B got
   worse, partly through a condition no file can meet (Section 7.24). Asking the model again about such
   conditions fixes part of it, and both taught models then do better than the untaught (Section 7.25);
   looking up how sensitive files are frees much of the sharing still blocked (Section 7.27). Three test trainings per model
   fixed the settings (Section 7.28): two passes; for the 9B, new kinds of task come first (DESIGN Q20 k). Four are built (move, copy, restrict access, add a record); their answers are being collected, and one more test training per model decides, by a rule fixed beforehand, whether each model keeps them. The taught models' unseen test will be AgentDojo's recorded
   agent runs, scored once (DESIGN Q21).
3. **The 9B's hedged kinds** (Section 7.11): "order, refund" in 43 of 96 update requests, where its
   remaining misses are, now that no judge checks database records.
4. **Settle the Q17 carry-overs** (the review's walk-through is complete), including stages 5 to
   8's: probes for the rules no probe exercises, whether citations earn their place, the
   never-measured residual-risk flag, SQL beyond single-table statements, the snapshot's
   check-to-use gap, the benchmark's narrowness, verbs granted without being asked, multi-turn
   probes, the cost per action, when to spend the held-out benchmark, run-to-run variance, and
   INV-11 where owners are unknown.
5. **The openPangu-7B rung**, Huawei's own model, if vLLM loads it on CUDA.
6. **Later phases:** the transactional sandbox (P2), the Minimize executor and value handles (P3),
   and the abductive lifecycle loop (P4).
