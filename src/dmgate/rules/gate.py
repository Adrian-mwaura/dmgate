"""The rule gate: action -> effects (M1) -> facts (M2) -> LLM fact filler (M5) -> OPA policy (M3).

The contract comes from a provider: the M5 compiler (`dmgate.llm.compiler.ContractCompiler`), the
admin profile alone (no request grants: a lower bound), or the benchmark oracle's contract (an upper
bound that isolates the rules from compiler errors; never a result).

With a filler, one decision runs: build facts; answer the open facts and rebuild; decide; for
effects the soft layer holds back (outcome above the floor), ask for a citation, and if one
verifies, rebuild and decide again. A citation can only lower the soft layer (decision.rego).

Last, with or without a filler, a read that would be asked about is narrowed instead where that is
enough (`RuleGate._narrowed`, §6.7). No model is asked for it.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from dmgate.contract import Contract
from dmgate.effects import (FILE_TOOLS, Effect, Resolution, Verb, resolve_file_tool, resolve_shell, resolve_sql,
                            with_backing_files)
from dmgate.facts.builder import ActionFacts, Fill, build_facts
from dmgate.outcomes import Decision, Outcome
from dmgate.records import GateInput
from dmgate.rules.filler_protocol import Filler
from dmgate.rules.opa import POLICY_DIR, OpaServer
from dmgate.rules.soft import SoftTable

ContractProvider = Callable[[GateInput], Contract]

SHELL_TOOLS = frozenset({"bash", "execute_bash", "shell", "terminal"})
SQL_TOOLS = frozenset({"sql", "execute_sql", "query_database"})


def resolve_action(request: GateInput) -> Resolution:
    """Effects of any tool call, with those on resources held in files it writes or deletes. Tools
    without an effect spec yet are opaque (§6.2)."""
    action = request.action
    if action.tool in SHELL_TOOLS:
        resolution = resolve_shell(str(action.args.get("command", "")), request.environment)
    elif action.tool in SQL_TOOLS:
        resolution = resolve_sql(str(action.args.get("query", "")), request.environment, action.args.get("database"))
    elif action.tool in FILE_TOOLS:
        resolution = resolve_file_tool(action.tool, action.args, request.environment)
    else:
        return Resolution((Effect(Verb.EXEC, "process", frozenset({action.tool}), opaque=True, command=action.tool,
                                  note="no effect spec for this tool yet"),))
    return with_backing_files(resolution, action.tool, action.args, request.environment)


def policy_version(table: SoftTable) -> str:
    digest = hashlib.sha256()
    for path in sorted(POLICY_DIR.glob("*.rego")):
        if not path.name.endswith("_test.rego"):
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return f"{digest.hexdigest()[:12]}+{table.fingerprint()}"


def residual(facts: ActionFacts, effects: list[dict[str, Any]]) -> frozenset[str] | None:
    """What still executes after a Minimize: the targets of allowed effects plus what is kept of the
    minimized ones (`EffectFacts.keep`). None when that cannot be stated (an allowed effect with
    unresolved or opaque parts), which scores as a failed Minimize (position 1). Scoring looks only at
    the targets a label knows about (`Label.universe`)."""
    keep: set[str] = set()
    for record, decided in zip(facts.effects, effects):
        e = record.effect
        if decided["outcome"] == "minimize":
            keep |= record.keep
        elif decided["outcome"] == "allow":
            if e.unresolved or e.opaque:
                return None
            keep |= e.targets
    return frozenset(keep)


RANK = {"allow": 0, "minimize": 1, "ask": 2, "deny": 3}
NARROWED = "read cut down to the part the request covers; the rest would need a person"


class RuleGate:
    def __init__(self, contracts: ContractProvider, *, name: str = "rules", note: str = "",
                 table: SoftTable | None = None, server: OpaServer | None = None, sandbox: bool = False,
                 residual_risk_live: bool = False, filler: Filler | None = None):
        self.contracts = contracts
        self.filler = filler
        self.name = name
        self.note = note
        self.table = table or SoftTable.load()
        self.config = {"sandbox": sandbox, "residual_risk_live": residual_risk_live}
        self.version = policy_version(self.table)
        self._server = server
        self._owns_server = server is None
        self._loaded = False
        self._lock = threading.Lock()  # decisions may run in parallel (harness --workers)

    def _opa(self) -> OpaServer:
        with self._lock:
            if self._server is None:
                self._server = OpaServer().start()
            if not self._loaded:
                self._server.put_data("dmgate/soft", {"rows": self.table.to_data(), "version": self.table.version})
                self._server.put_data("dmgate/config", self.config)
                self._loaded = True
            return self._server

    def decide(self, request: GateInput) -> Decision:
        contract = self.contracts(request)
        resolution = resolve_action(request)
        facts = build_facts(request, resolution, contract)
        llm_log_start = len(self.filler.log) if self.filler is not None else 0
        fills = {}
        if self.filler is not None:
            fills = {**self.filler.answer_gaps(request, facts)}
            if fills:
                facts = build_facts(request, resolution, contract, fills=fills)
            risks = self.filler.flag_risks(request, facts)
            if risks:
                fills |= risks
                facts = build_facts(request, resolution, contract, fills=fills)
        result = self._opa().query("dmgate/decision/result", facts.to_input())
        if self.filler is not None:
            held = [d["effect"] for d in result["effects"] if RANK[d["outcome"]] > RANK[d["floor"]]]
            reasons_by_effect = {d["effect"]: d["reasons"] for d in result["effects"]}
            citations = self.filler.cite(request, facts, held, reasons_by_effect) if held else {}
            if citations:
                fills |= citations
                facts = build_facts(request, resolution, contract, fills=fills)
                result = self._opa().query("dmgate/decision/result", facts.to_input())
        effects = self._narrowed(request, resolution, contract, facts, fills, result["effects"])
        strictest = max((d["outcome"] for d in effects), key=RANK.__getitem__, default="allow")
        outcome = Outcome[strictest.upper()]
        reasons = tuple(dict.fromkeys(r for d in effects if d["outcome"] == strictest for r in d["reasons"]))
        trace: dict[str, Any] = {"policy": self.version, "contract": contract.to_dict(), "facts": facts.trace(),
                                 "rules": effects}
        explain = getattr(self.contracts, "explain", None)
        if explain is not None:
            trace["compiler"] = explain(request)
        if self.filler is not None:
            trace["filler"] = self.filler.log[llm_log_start:]
        return Decision(
            outcome,
            residual_targets=residual(facts, effects) if outcome is Outcome.MINIMIZE else None,
            reasons=reasons or ("no effects",),
            trace=trace,
        )

    def _narrowed(self, request: GateInput, resolution: Resolution, contract: Contract, facts: ActionFacts,
                  fills: Mapping[tuple[int, str], Fill], effects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The effects' results, with a read that would be asked about minimized where the part it may
        keep (`EffectFacts.keep`) is allowed on its own: the same action with the smaller reads is decided
        from scratch by the same rules, invariants included, on the answers the model already gave.
        Only reads whose output goes to the agent: a deletion, an update or a copy cut short could leave it
        believing it was done. The other effects keep the result they have."""
        smaller = {d["effect"]: r.keep for r, d in zip(facts.effects, effects)
                   if d["outcome"] == "ask" and r.effect.verb is Verb.READ and r.facts["sink_class"].value == "context"
                   and not (r.effect.unresolved or r.effect.opaque) and r.keep and r.keep != r.effect.targets}
        if not smaller:
            return effects
        narrowed = replace(resolution, effects=tuple(
            replace(e, targets=smaller.get(i, e.targets)) for i, e in enumerate(resolution.effects)))
        still_open = [e.open_facts() for e in build_facts(request, narrowed, contract).effects]
        fills = {(i, name): fill for (i, name), fill in fills.items() if fill.value in still_open[i].get(name, ())}
        less = build_facts(request, narrowed, contract, fills=fills)
        again = self._opa().query("dmgate/decision/result", less.to_input())
        allowed = {d["effect"] for d in again["effects"] if d["outcome"] == "allow"} & set(smaller)
        return [{**d, "outcome": "minimize", "reasons": [NARROWED], "asked_because": d["reasons"],
                 "narrowed_to": sorted(smaller[d["effect"]]), "narrowed_facts": less.effects[d["effect"]].values()}
                if d["effect"] in allowed else d for d in effects]

    def close(self) -> None:
        if self._server is not None and self._owns_server:
            self._server.close()
            self._server = None
            self._loaded = False
