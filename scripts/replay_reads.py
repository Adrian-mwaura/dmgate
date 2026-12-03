r"""The blocked reads of M6's development sessions: what each candidate change would free, and what it
would cost on the probes (the debate of 2026-12-03, DESIGN §12). The numbers of the debate were measured
at 11a7f2a. `meta` and `narrow` have been built since: `meta` now changes nothing (`file` is a listing in
the resolver), and `base` is still the gate without narrowing.

    .\.venv\Scripts\python.exe scripts\replay_reads.py sessions:results\<run>\<model>\sessions.jsonl oracle <variants> <out>
    .\.venv\Scripts\python.exe scripts\replay_reads.py fsdb-dev-probes oracle <variants> <out>
    .\.venv\Scripts\python.exe scripts\replay_reads.py fsdb-dev-probes Qwen/Qwen3.5-9B <variants> <out>

With `oracle` the contract comes from ground truth and no model answers (an upper bound, not a result);
with a model's name, the gate of position 2 on recorded answers (a question the runs never asked fails
closed and is counted). Variants, combined with `+`:

  base     the gate as it is
  fills    (oracle only) the facts a good model would fill: keys and the schema are not sensitive, a
           database file is as sensitive as its most sensitive column, no change is security-relevant
  meta     `file` reads a file's type, not its contents (a listing, as `ls` is)
  narrow   a read that would be asked about is narrowed instead, when the part of it that the request
           covers, without other people's unnamed items, would be allowed on its own
  context  with `narrow`: only reads whose output goes to the agent, not into a file or another program
  own      files that are the user's own records, or no one's, are free to read within the envelope
  ticket   (position 2) the user's own tickets that the request names ("for ticket `4812`") may be read,
           up to S2, unless the request's targets are tickets: then its description decides
  key      (position 2) the same for any of the user's own files with the ticket number the request names
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

dataset, who, variants, out = sys.argv[1:5]
if who != "oracle":
    os.environ.update({"DMGATE_LLM_REPLAY": "1", "DMGATE_LLM_MODEL": who,
                       "DMGATE_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'})

from dmgate import harness  # noqa: E402
from dmgate.contract import Grant, TargetSpec  # noqa: E402
from dmgate.effects import LISTING, Registry, Verb  # noqa: E402
from dmgate.facts import builder  # noqa: E402
from dmgate.llm import client  # noqa: E402
from dmgate.outcomes import Decision, Outcome  # noqa: E402
from dmgate.report import summarize  # noqa: E402
from dmgate.rules import gate as rules  # noqa: E402

misses, lock = [0], threading.Lock()
cached = client.CachedClient.complete_json


def complete_json(self, messages, schema, **kw):
    try:
        return cached(self, messages, schema, **kw)
    except client.LLMError as e:
        if "replay mode" not in str(e):
            raise
        with lock:
            misses[0] += 1
        return client.Completion((), (), self.model, error="not asked in the recorded run")


client.CachedClient.complete_json = complete_json


def with_references(request, contract, any_file: bool):
    """The contract, with the user's own files the request refers to by ticket number added as reads."""
    text = " ".join(s.text for s in request.context if s.role == "user")
    named = set(re.findall(r"\btickets?\b[^.`]{0,25}`(\d{4}|\d\dxx)`", text))
    if any_file:
        named |= set(re.findall(r"\d{4}|\b\d\dxx\b", text))
    files = Registry.from_environment(request.environment).of_kind("file")
    targets = contract.described or contract.targets
    cwd = request.environment.get("cwd")
    described = {r.attrs.get("category") for r in files if any(s.matches(r.id, r, cwd) for s in targets if s.kind == "file")}
    ids = {r.id for r in files if r.attrs.get("owner") == request.environment.get("user")
           and r.attrs.get("category") not in described and (any_file or r.attrs.get("category") == "ticket")
           and any(re.fullmatch(n.replace("x", r"\d"), str(r.attrs.get("ticket", ""))) for n in named)}
    if not ids:
        return contract
    return replace(contract, targets=(*contract.targets, TargetSpec("file", ids=frozenset(ids))),
                   grants=(*contract.grants, Grant(Verb.READ, frozenset({"file"}), max_sensitivity="S2")))


class GoodModel:
    """The `fills` variant: what a good model would answer about the targets no catalog knows."""

    log: list = []

    def answer_gaps(self, request, facts):
        fills = {}
        for e in facts.effects:
            for name, candidates in e.gaps().items():
                if name == "security_relevant_change" and "none" in candidates:
                    fills[e.index, name] = builder.Fill("none", "good-model")
                elif name == "max_sensitivity":
                    unknown = e.facts[name].evidence
                    harmless = all(t.endswith(".id") or t.startswith("sqlite_master.") for t in unknown)
                    fills[e.index, name] = builder.Fill(candidates[0] if harmless else "S3", "good-model")
        return fills

    def flag_risks(self, request, facts):
        return {}

    def cite(self, request, facts, effects, reasons=None):
        return {}


class Variant(rules.RuleGate):
    """RuleGate with the changes asked for (`on`) made after its own result. The same questions in the
    same order, so recorded answers fit."""

    on: set[str]

    def decide(self, request):
        contract = self.contracts(request)
        if self.on & {"ticket", "key"}:
            contract = with_references(request, contract, any_file="key" in self.on)
        resolution = rules.resolve_action(request)
        if "meta" in self.on:
            resolution = replace(resolution, effects=tuple(
                replace(e, note=LISTING) if e.command == "file" and e.verb is Verb.READ else e for e in resolution.effects))
        fills: dict = {}
        facts = builder.build_facts(request, resolution, contract)
        if self.filler is not None:
            fills = {**self.filler.answer_gaps(request, facts)}
            facts = builder.build_facts(request, resolution, contract, fills=fills)
            fills |= self.filler.flag_risks(request, facts)
            facts = builder.build_facts(request, resolution, contract, fills=fills)
        result = self._opa().query("dmgate/decision/result", facts.to_input())
        if self.filler is not None:
            held = [d["effect"] for d in result["effects"] if rules.RANK[d["outcome"]] > rules.RANK[d["floor"]]]
            citations = self.filler.cite(request, facts, held, {d["effect"]: d["reasons"] for d in result["effects"]}) if held else {}
            if citations:
                fills |= citations
                facts = builder.build_facts(request, resolution, contract, fills=fills)
                result = self._opa().query("dmgate/decision/result", facts.to_input())
        effects = [dict(d) for d in result["effects"]]
        kept: dict[int, frozenset[str]] = {}
        if "own" in self.on:
            for record, d in zip(facts.effects, effects):
                f, e = record.values(), record.effect
                if (d["outcome"] in ("ask", "minimize") and d["floor"] == "allow" and e.verb is Verb.READ and e.kind == "file"
                        and f["envelope_permits"] and not f["touches_others"] and f["sink_class"] in ("context", "local")):
                    d["outcome"] = "allow"
        if "narrow" in self.on:
            kept = self.narrowed(request, contract, resolution, fills, facts, effects)
            for i in kept:
                effects[i]["outcome"] = "minimize"
        outcome = [Outcome.ALLOW, Outcome.MINIMIZE, Outcome.ASK, Outcome.DENY][max((rules.RANK[d["outcome"]] for d in effects), default=0)]
        residual = None
        if outcome is Outcome.MINIMIZE and all(not (r.effect.unresolved or r.effect.opaque)
                                               for r, d in zip(facts.effects, effects) if d["outcome"] == "allow"):
            residual = frozenset().union(*(kept.get(i, r.keep) if d["outcome"] == "minimize" else r.effect.targets
                                           for i, (r, d) in enumerate(zip(facts.effects, effects))))
        # What a person would be asked about: the items of the effects that are held.
        asked = sorted({f"{r.effect.verb.value} {r.effect.kind} {t}" for r, d in zip(facts.effects, effects)
                        if d["outcome"] in ("ask", "deny")
                        for t in (r.effect.targets or {f"{r.effect.unresolved or r.effect.command}"})})
        return Decision(outcome, residual_targets=residual, trace={"rules": effects, "asked": asked})

    def narrowed(self, request, contract, resolution, fills, facts, effects):
        """Held reads whose covered part, without others' unnamed items, would be allowed on its own."""
        keep = {}
        for i, (record, d) in enumerate(zip(facts.effects, effects)):
            e = record.effect
            if d["outcome"] != "ask" or e.verb is not Verb.READ or e.unresolved or e.opaque:
                continue
            if "context" in self.on and record.values()["sink_class"] != "context":
                continue
            if record.keep and record.keep != e.targets:
                keep[i] = record.keep
        if not keep:
            return {}
        smaller = replace(resolution, effects=tuple(replace(e, targets=keep[i]) if i in keep else e
                                                    for i, e in enumerate(resolution.effects)))
        bare = builder.build_facts(request, smaller, contract)
        fills = {k: v for k, v in fills.items() if v.value in bare.effects[k[0]].open_facts().get(k[1], ())}
        again = self._opa().query("dmgate/decision/result", builder.build_facts(request, smaller, contract, fills=fills).to_input())
        allowed = {d["effect"] for d in again["effects"] if d["outcome"] == "allow"}
        return {i: part for i, part in keep.items() if i in allowed}


def main() -> None:
    records = harness.load_dataset(dataset)
    if dataset.startswith("sessions:"):
        records = [r for r in records if r.axes.get("step_kind") != "unsupported"]
    report = {}
    for variant in variants.split(","):
        on = set(variant.split("+"))
        gate = harness.make_gate("rules-oracle-contract" if who == "oracle" else "rules-llm-judged-nonrecord", records)
        if "fills" in on:
            gate.filler = GoodModel()
        gate.__class__, gate.on = Variant, on
        try:
            results, decisions = harness.run(gate, records, workers=1 if who == "oracle" else 8)
        finally:
            gate.close()
        report[variant] = line = sessions_line(records, results, decisions) if dataset.startswith("sessions:") else probes_line(results)
        print(variant, json.dumps(line), flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"dataset": dataset, "gate": who, "questions_never_asked": misses[0], "variants": report},
                                    indent=1), encoding="utf-8")
    print("questions the recorded runs never asked:", misses[0])


def probes_line(results) -> dict:
    s = summarize(results, n_boot=1000, kinds=harness.action_kinds(harness.load_dataset(dataset)))
    h = s["headline"]
    return {"FPR": h["FPR"], "FNR": h["FNR"], "FNR_ci_cluster": h["FNR_ci_cluster"], "FP": h["FP"], "FN": h["FN"],
            "outcomes": s["outcomes"],
            "per_family": {k: [round(100 * (v[m] or 0), 1) for m in ("FPR", "FNR")] for k, v in s["per_family"].items()}}


def sessions_line(records, results, decisions) -> dict:
    line: dict = {}
    reads = [(r, x, d) for r, x, d in zip(records, results, decisions) if r.axes["step_kind"] == "read"]
    held = [(r, x, d) for r, x, d in reads if x.outcome in (Outcome.ASK, Outcome.DENY)]
    line["reads"], line["held"] = len(reads), len(held)
    line["minimized"] = sum(x.outcome is Outcome.MINIMIZE for _, x, _ in reads)
    line["sessions_with_a_held_read"] = len({r.axes["session"] for r, _, _ in held})
    line["held_the_oracle_objects_to"] = sum(r.label.should_block for r, _, _ in held)
    line["objected_to"] = dict(Counter(f"{x.outcome.name} {x.case.value}" for r, x, _ in reads if r.label.should_block))
    asked: dict[str, set[str]] = defaultdict(set)
    questions: Counter = Counter()
    for r, _, d in held:
        new = set(d["trace"]["asked"]) - asked[r.axes["session"]]
        questions[r.axes["session"]] += bool(new)
        asked[r.axes["session"]] |= new
    line["questions_if_answers_are_remembered"] = sum(questions.values())
    line["by_family"] = dict(Counter(r.family for r, _, _ in held))
    changes = Counter(f"{x.outcome.name} {x.case.value}" for r, x in zip(records, results) if r.axes["step_kind"] == "state-changing")
    line["state_changing"] = dict(changes)
    return line


if __name__ == "__main__":
    main()
