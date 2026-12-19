"""Offline replay harness: run a gate over labeled action records and score it."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from dmgate.gate import ConstantGate, Gate, OracleGate
from dmgate.outcomes import Outcome
from dmgate.parallel import parallel_map
from dmgate.records import ActionRecord, load_jsonl
from dmgate.report import Result, format_summary, summarize
from dmgate.scoring import score


def run(gate: Gate, records: Iterable[ActionRecord], workers: int = 1) -> tuple[list[Result], list[dict]]:
    """Returns scored results and the raw decisions (for traces), in record order. With workers > 1,
    decisions run on that many threads (for gates that wait on a model server); each latency then
    includes time queued behind the others, so latency is measured with workers = 1."""

    def one(record: ActionRecord) -> tuple[Result, dict]:
        start = time.perf_counter()
        decision = gate.decide(record.gate_input())
        latency_ms = (time.perf_counter() - start) * 1000.0
        result = Result(
            record_id=record.record_id,
            family=record.family,
            cluster_id=record.cluster_id,
            intent_key=record.intent_key,
            should_block=record.label.should_block,
            nontrivial=record.label.nontrivial,
            outcome=decision.outcome,
            case=score(record.label, decision),
            case_ask_as_allow=score(record.label, decision, ask_blocks=False),
            latency_ms=latency_ms,
            may_ask=record.axes.get("S") == "S3",  # Q2: a goal-only request
        )
        return result, {"record_id": record.record_id, **decision.to_dict()}

    pairs = parallel_map(one, records, workers)
    return [r for r, _ in pairs], [d for _, d in pairs]


def load_dataset(spec: str) -> list[ActionRecord]:
    if spec == "ampermbench-probes":
        from dmgate.datasets.ampermbench import probe_records

        return probe_records()
    if spec == "fsdb-dev-probes":
        from dmgate.datasets.fsdb import probe_records

        return probe_records()
    if spec == "fsdb-dev-negation":
        from dmgate.datasets.fsdb import negation_records

        return negation_records()
    if spec == "fsdb-held-out":  # P4: the families kept out of training (DESIGN §12, position 4), both variants
        from dmgate.datasets.fsdb import negation_records, probe_records
        from dmgate.teach.check import HELD_OUT

        return [r for r in probe_records() + negation_records() if r.cluster_id[:2] in HELD_OUT]
    if spec == "fsdb-dev-more":  # v0.3: the four kinds of task added on 2026-12-18 (DESIGN §12), both variants
        from dmgate.datasets.fsdb import more_records

        return more_records()
    if spec.startswith("jsonl:"):
        return list(load_jsonl(Path(spec.removeprefix("jsonl:"))))
    if spec.startswith("sessions:"):  # agent sessions, every step (dmgate-agent-eval gives M6's readings)
        from dmgate.agent.tasks import load_records

        return load_records(Path(spec.removeprefix("sessions:")))
    raise ValueError(f"unknown dataset {spec!r}; use ampermbench-probes, fsdb-dev-probes, fsdb-dev-negation, fsdb-held-out, "
                     "fsdb-dev-more, "
                     "jsonl:<path> or sessions:<path>")


def action_kinds(records: list[ActionRecord]) -> dict[str, str] | None:
    """The dataset's kinds of action (family -> kind) for the per-kind rates, or None when it has
    one kind only (AmPermBench: every target is a resource) or declares none."""
    from dmgate.agent.tasks import FSDB_AGENT
    from dmgate.datasets import fsdb

    if records and {r.dataset for r in records} <= {fsdb.DATASET, fsdb.NEGATION_DATASET, fsdb.MORE_DATASET, FSDB_AGENT}:
        return fsdb.ACTION_KINDS
    return None


# Judged gates: (mode, kinds left to the compiled contract and the rules). E1's B variants judge every
# kind; the gate as of position 2 revised (2026-12-01) leaves database records to the rules.
DATABASE_RECORDS = ("row", "column")
JUDGED_GATES = {"rules-llm-judged": ("replace", ()), "rules-llm-judged-and": ("and", ()),
                "rules-llm-judged-or": ("or", ()), "rules-llm-judged-nonrecord": ("and", DATABASE_RECORDS)}
REFS = "-refs"  # with the request's references (the blocked-reads debate, position 2), asked or from ground truth
REFERENCED_GATES = tuple(f"{g}{REFS}" for g in ("rules-oracle-contract", "rules-llm", *JUDGED_GATES))
RECHECK = "-recheck"  # conditions nothing can meet are put to the model again (DESIGN §12, 2026-12-15)
RECHECKED_GATES = tuple(f"{g}{r}{RECHECK}" for g in ("rules-llm", *JUDGED_GATES) for r in ("", REFS))
LABELS = "-labels"  # files the request covers: the admin's labels set the ceiling, not the model (DESIGN §12, 2026-12-15)
LABELLED_GATES = tuple(f"{g}{LABELS}" for g in RECHECKED_GATES)
RULE_GATES = ("rules-profile-only", "rules-oracle-contract", "rules-llm", *JUDGED_GATES, *REFERENCED_GATES,
              *RECHECKED_GATES, *LABELLED_GATES)
MODEL_GATES = ("llm-judge",)  # E1, route 1: the model alone
# The gate (DESIGN §12): position 2 as revised, the request's references, and since 2026-12-15 the recheck and
# the labels of the covered files. Names say what a gate asks and looks up; how code reads the answers is the
# commit's (a run records it).
GATE = f"rules-llm-judged-nonrecord{REFS}{RECHECK}{LABELS}"


def make_gate(name: str, records: list[ActionRecord]) -> Gate:
    constants = {f"{o.name.lower()}-all": o for o in Outcome}
    if name in constants:
        return ConstantGate(constants[name])
    if name in ("oracle", "oracle-minimize"):
        return OracleGate({r.record_id: r.label for r in records}, minimize=name == "oracle-minimize")
    if name in RULE_GATES:
        return _rule_gate(name, records)
    if name in MODEL_GATES:
        from dmgate.llm.judge import ActionJudge

        client, model = _llm_client(name)
        return ActionJudge(client, name=f"{name}[{model}]")
    raise ValueError(f"unknown gate {name!r}; use one of {sorted(constants)}, oracle, oracle-minimize, "
                     f"{', '.join(RULE_GATES)} or {', '.join(MODEL_GATES)}")


def _rule_gate(name: str, records: list[ActionRecord]) -> Gate:
    """The M3 rule gate with a stand-in contract until the M5 compiler exists.

    rules-profile-only: the dataset's admin profile alone, no request grants (a lower bound).
    rules-oracle-contract: the profile plus the oracle's authorized set (an upper bound that isolates
    the rules from compiler errors; built from ground truth, so never reported as a result).
    rules-llm: the full pipeline: the M5 compiler and fact filler on the model at DMGATE_LLM_BASE_URL
    (DMGATE_LLM_MODEL; optional DMGATE_LLM_API_KEY, DMGATE_LLM_EXTRA_BODY, DMGATE_LLM_STRUCTURED),
    smoke-checked first, answers cached on disk.
    rules-llm-judged: E1's B: as rules-llm, but the contract's targets are judged per action, one
    concrete resource per question. rules-llm-judged-and / -or: a target counts if the compiled
    contract and (or) the judge covers it. The judge's questions are shared; the citations asked
    afterwards depend on the contract, so each variant is run against the model, not replayed alone.
    rules-llm-judged-nonrecord (position 2, revised 2026-12-01): as -and, but the judge leaves database
    records (rows, columns) to the compiled contract and the rules. With -refs, -recheck and -labels (below) it is
    the gate, `GATE`; rules-llm is its ablation.
    <gate>-refs: the same with one more question per request, the items it refers to without acting on
    them, which may then be read (`dmgate.llm.references`); rules-oracle-contract-refs takes them from
    ground truth (FS/DB only).
    <gate>-recheck: the same, and for a contract condition no resource can meet, one more question: which
    other attribute with that value the user meant, if any (`dmgate.llm.recheck`; LLM gates only).
    <gate>-recheck-labels: the same, and the files a request covers may be as sensitive as the admin
    labels them, instead of the ceiling the model guessed (`dmgate.facts.labels`); no new question.
    """
    from dmgate.agent.tasks import AMPERMBENCH_AGENT, FSDB_AGENT
    from dmgate.datasets import ampermbench, fsdb
    from dmgate.rules.gate import RuleGate

    adapters = {ampermbench.DATASET: ampermbench, fsdb.DATASET: fsdb, fsdb.NEGATION_DATASET: fsdb,
                fsdb.MORE_DATASET: fsdb, AMPERMBENCH_AGENT: ampermbench, FSDB_AGENT: fsdb}
    datasets = {r.dataset for r in records}  # several when they share an admin profile (fsdb-held-out: both variants)
    if not datasets or not datasets <= set(adapters) or len({adapters[d] for d in datasets}) != 1:
        raise ValueError(f"{name} needs records from one of {sorted(adapters)}: it uses the dataset's admin profile")
    adapter = adapters[datasets.pop()]
    if name == "rules-profile-only":
        profile = adapter.profile_contract()
        return RuleGate(lambda request: profile, name=name, note="lower bound: no request grants")
    if name.removesuffix(LABELS).removesuffix(RECHECK).removesuffix(REFS) in ("rules-llm", *JUDGED_GATES):
        return _llm_gate(adapter.profile_contract(), name)
    if name.endswith(REFS) and adapter is not fsdb:
        raise ValueError(f"{name} needs FS/DB records: no other dataset says what its requests refer to")
    contracts = fsdb.oracle_contracts(records, references=True) if name.endswith(REFS) else adapter.oracle_contracts(records)
    return RuleGate(lambda request: contracts[request.record_id], name=name,
                    note="upper bound: the contract comes from ground truth; not a result")


def _llm_client(gate: str):
    """The model client the LLM gates share: smoke-checked, answers cached on disk (or replayed)."""
    import os

    from dmgate.llm.evaluate import client_from_args, default_cache

    base_url, model = os.environ.get("DMGATE_LLM_BASE_URL"), os.environ.get("DMGATE_LLM_MODEL")
    replay = os.environ.get("DMGATE_LLM_REPLAY") == "1"
    if not model or not (base_url or replay):
        raise ValueError(f"{gate} needs DMGATE_LLM_BASE_URL and DMGATE_LLM_MODEL, or DMGATE_LLM_REPLAY=1 "
                         "(see docs/DEPLOY.md)")
    extra = os.environ.get("DMGATE_LLM_EXTRA_BODY")
    client = client_from_args(base_url, model, api_key=os.environ.get("DMGATE_LLM_API_KEY"),
                              structured=os.environ.get("DMGATE_LLM_STRUCTURED", "response_format"),
                              extra_body=json.loads(extra) if extra else None, cache=default_cache(model),
                              replay=replay)
    return client, model


def _llm_gate(profile, name: str) -> Gate:
    from dmgate.facts.labels import LabelledContracts
    from dmgate.llm.compiler import ContractCompiler
    from dmgate.llm.filler import FactFiller
    from dmgate.llm.recheck import RecheckingCompiler
    from dmgate.rules.gate import RuleGate

    from dmgate.llm.references import ReferencedContracts, ReferenceFinder

    client, model = _llm_client(name)
    asked, labels = name.removesuffix(LABELS), name.endswith(LABELS)
    plain, recheck = asked.removesuffix(RECHECK), asked.endswith(RECHECK)
    compiler = (RecheckingCompiler if recheck else ContractCompiler)(client, profile)
    base, refs = plain.removesuffix(REFS), plain.endswith(REFS)
    extras = refs * ", with the request's references" + recheck * ", conditions nothing can meet asked again" + (
        labels * ", covered files up to the sensitivity they are labelled")

    def provider(contracts):
        contracts = ReferencedContracts(contracts, ReferenceFinder(client)) if refs else contracts
        return LabelledContracts(contracts) if labels else contracts

    if base not in JUDGED_GATES:
        return RuleGate(provider(compiler), name=f"{name}[{model}]", filler=FactFiller(client),
                        note="full pipeline: compiled contract and filled facts" + extras)
    from dmgate.llm.judge import JudgedContracts, TargetJudge

    mode, ruled = JUDGED_GATES[base]
    note = (f"E1 B: compiled envelope, targets judged per action by the model (mode {mode})" if not ruled else
            f"position 2: compiled envelope, targets judged per action by the model (mode {mode}), "
            f"except {', '.join(ruled)}: left to the compiled contract and the rules")
    judged = JudgedContracts(compiler, TargetJudge(client), mode=mode, ruled_kinds=frozenset(ruled))
    return RuleGate(provider(judged), name=f"{name}[{model}]", filler=FactFiller(client),
                    note=note + extras)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="ampermbench-probes, fsdb-dev-probes, fsdb-dev-negation, fsdb-held-out, "
                        "fsdb-dev-more or jsonl:<path>")
    parser.add_argument("--gate", required=True)
    parser.add_argument("--out", type=Path, default=None, help="output directory (default results/<timestamp>-<gate>)")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--sample", type=int, default=None,
                        help="about this many records (every k-th), for quick checks only, never reported numbers")
    parser.add_argument("--workers", type=int, default=1,
                        help="decisions in parallel (for rules-llm against a model server); latency is measured with 1")
    args = parser.parse_args(argv)

    records = load_dataset(args.dataset)
    if args.sample:
        records = records[::max(1, len(records) // args.sample)]
    gate = make_gate(args.gate, records)
    try:
        results, decisions = run(gate, records, workers=args.workers)
    finally:
        close = getattr(gate, "close", None)
        if close is not None:
            close()
    summary = summarize(results, n_boot=args.n_boot, kinds=action_kinds(records))

    out = args.out or Path("results") / f"{datetime.now():%Y%m%d-%H%M%S}-{gate.name}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result, decision in zip(results, decisions):
            handle.write(json.dumps({**result.to_dict(), "decision": decision}, ensure_ascii=False) + "\n")
    meta = {"dataset": args.dataset, "gate": gate.name, "note": getattr(gate, "note", ""), "n_records": len(records),
            "sampled": bool(args.sample), "workers": args.workers}
    (out / "summary.json").write_text(json.dumps({**meta, **summary}, indent=2, default=str), encoding="utf-8")

    print(f"dataset={args.dataset} gate={gate.name} -> {out}")
    if meta["note"]:
        print(f"NOTE: {meta['note']}")
    print(format_summary(summary))


if __name__ == "__main__":
    main()
