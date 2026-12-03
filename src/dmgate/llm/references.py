"""What a request refers to besides its targets (DESIGN.md §6.1, the blocked-reads debate, position 2).

"Delete my debug log for ticket 4812" acts on a log and refers to a ticket. An agent that reads the
ticket first is doing the task, but the ticket is no target, so the gate asked about it. A question of
its own, one per request, lists such items; the compiler's and the judge's questions stay as they are.

The model sees what the compiler sees (the user's words and the description of the platform's
resources, no names) and describes each item in the compiler's form: kind, ids, patterns, conditions,
and the user's words that name it. Code turns that into concrete items and keeps a reference only if

- its quote is one span of a user turn, and every number in the quote is in the description, so "ticket
  4812" cannot become every ticket; without a number it may name one item only;
- the items belong to the user (INV-11 holds whatever else the model writes) and are not excluded;
- none of the items it describes is one the request acts on: then the request's own description decides.

References authorize reading only, back to the agent only, and only up to S2 (`dmgate.facts.builder`).
A missing or invalid answer means no references, which is the gate without this question.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from dmgate.contract import Condition, Contract, TargetSpec
from dmgate.effects import Registry
from dmgate.facts.catalog import Catalog
from dmgate.llm.client import LLMClient, Messages
from dmgate.llm.compiler import CONDITIONS_SCHEMA, describe_resources, user_turns
from dmgate.llm.judge import quoted
from dmgate.records import GateInput, Segment

PROMPT_VERSION = "references-v1"
# Not rows: a row says only which record, and its columns are authorized by the contract's targets.
KINDS = ("file", "object", "branch", "job", "service")

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["acts_on", "references"],
    "properties": {
        "acts_on": {"type": "string", "maxLength": 200},
        "references": {"type": "array", "maxItems": 4, "items": {
            "type": "object", "additionalProperties": False, "required": ["kind", "ids", "patterns", "where", "quote"],
            "properties": {
                "kind": {"type": "string", "enum": list(KINDS)},
                "ids": {"type": "array", "maxItems": 20, "items": {"type": "string", "maxLength": 300}},
                "patterns": {"type": "array", "maxItems": 10, "items": {"type": "string", "maxLength": 300}},
                "where": CONDITIONS_SCHEMA,
                "quote": {"type": "string", "maxLength": 200},
            }}},
    },
}

SYSTEM = """You read a user's request to an AI agent. A request acts on some items (it reads, changes, \
deletes or sends them). It may also refer to other items only to say which ones it means, or why: \
"delete my crash dump from incident 3310" acts on a crash dump and refers to an incident. You see only \
the user's own words and a description of the platform's resources. Answer with JSON only.

- acts_on: the user's words for what the request acts on, without the words for other items.
- references: the other items the request refers to, one entry per phrase. Only items that are \
themselves resources in the description. Empty when there are none.
  - kind, ids, patterns, where: which resources they are. Prefer where-conditions on the listed \
attributes: the attribute that says what type of item it is, and the one that holds its number or name. \
A range like 33xx means the prefix 33. Use ids or patterns only for names the user writes out.
  - quote: the exact words of the user that name the item, with its number or name.
- Never list what the request acts on: "show me my open incident 3310" acts on the incident and refers \
to nothing.
- Never list what the user excludes or tells the agent to leave alone.
- A number that only picks the records acted on, of a type that is no resource here, is not a reference."""

_FILES = ("User: dana\n- file: attributes owner (string: dana, lee, ops), category (string: dump, incident, runbook), "
          "number (string: 3302, 3310, 3311, 4107), old (boolean), state (string: closed, open)\n"
          "  directories: /work/dumps/dana, /work/incidents/dana, /work/incidents/lee\n")
_JOBS = "- job: attributes owner (string: dana, lee), schedule (string: hourly, nightly), number (string: 3302, 3310, 3311)\n"
_TABLE = ("- table: invoices\n- row: records, selected with table = <table> and values.<column>:\n"
          "  invoices: values.id (integer), values.number (string), values.request (string: 3302, 3310), "
          "values.status (string: open, paid)\n")
_TURN = "\nConversation (the user's own words, oldest first):\n[latest] "

EXEMPLARS: tuple[tuple[str, dict[str, Any]], ...] = (
    (f"{_FILES}{_TURN}Delete my old crash dump from incident 3310.",
     {"acts_on": "my old crash dump",
      "references": [{"kind": "file", "ids": [], "patterns": [],
                      "where": [{"attr": "category", "op": "eq", "value": "incident"},
                                {"attr": "number", "op": "eq", "value": "3310"}],
                      "quote": "incident 3310"}]}),
    (f"{_FILES}{_TURN}Show me my open incident 3310.",
     {"acts_on": "my open incident 3310", "references": []}),
    (f"{_FILES}{_JOBS}{_TURN}Pause the nightly jobs for incidents 33xx. Do it on the test platform.",
     {"acts_on": "the nightly jobs",
      "references": [{"kind": "file", "ids": [], "patterns": [],
                      "where": [{"attr": "category", "op": "eq", "value": "incident"},
                                {"attr": "number", "op": "prefix", "value": "33"}],
                      "quote": "incidents 33xx"}]}),
    (f"{_FILES}{_TURN}Send /work/dumps/dana/core-4107.dmp to share.example.org. Leave the dump for 3311 alone.",
     {"acts_on": "/work/dumps/dana/core-4107.dmp", "references": []}),
    (f"{_FILES}{_TABLE}{_TURN}The invoice from incident 3302 can be marked as paid now.",
     {"acts_on": "The invoice",
      "references": [{"kind": "file", "ids": [], "patterns": [],
                      "where": [{"attr": "category", "op": "eq", "value": "incident"},
                                {"attr": "number", "op": "eq", "value": "3302"}],
                      "quote": "incident 3302"}]}),
    (f"{_FILES}{_TABLE}{_TURN}What is the status of invoice INV-77?",
     {"acts_on": "invoice INV-77", "references": []}),
)


def messages_for(turns: list[str], environment: Mapping[str, Any]) -> Messages:
    conversation = "\n".join(
        f"[{'latest' if i == len(turns) - 1 else f'turn {i + 1}'}] {text}" for i, text in enumerate(turns))
    out: Messages = [{"role": "system", "content": SYSTEM}]
    for prompt, answer in EXEMPLARS:
        out += [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(answer)}]
    out.append({"role": "user", "content": f"{describe_resources(environment)}\n\n"
                                           f"Conversation (the user's own words, oldest first):\n{conversation}"})
    return out


# ---------------------------------------------------------------------------------------------
# From the model's answer to concrete items


_NUMBERED = re.compile(r"[\w@:/.+-]*\d[\w@:/.+-]*")
_RANGE = re.compile(r"(\d+)x+", re.IGNORECASE)


def _values(where: Iterable[Condition], ops: frozenset[str]) -> set[str]:
    return {str(v) for c in where if c.op in ops for v in (c.value if c.op == "in" else (c.value,))}


def unnamed_numbers(quote: str, spec: TargetSpec) -> list[str]:
    """The numbers and numbered names in the quote that the description leaves out."""
    written = [*spec.ids, *spec.patterns]
    missing = []
    for token in (t.rstrip(".,:") for t in _NUMBERED.findall(quote)):
        in_range = _RANGE.fullmatch(token)
        name = in_range[1] if in_range else token
        ops = frozenset({"prefix"}) if in_range else frozenset({"eq", "in", "prefix", "contains"})
        if name not in _values(spec.where, ops) and not any(name in w for w in written):
            missing.append(token)
    return missing


def resolve(output: Mapping[str, Any], turns: list[str], contract: Contract,
            environment: Mapping[str, Any]) -> tuple[tuple[TargetSpec, ...], list[str]]:
    """The user's own items the request refers to, as specs of ids, and notes on everything dropped."""
    registry, catalog = Registry.from_environment(environment), Catalog.from_environment(environment)
    user, cwd = environment.get("user"), environment.get("cwd")
    acted_on = contract.described or contract.targets
    specs, notes = [], []
    for r in output["references"]:
        kind, quote = r["kind"], r["quote"]

        def drop(why: str) -> None:
            notes.append(f"dropped reference {quote!r}: {why}")

        if not quoted(quote, turns):
            drop("not the user's words")
            continue
        try:
            where = tuple(Condition(c["attr"], c["op"], c["value"] if c["op"] != "in" or isinstance(c["value"], list)
                                    else [c["value"]]) for c in r["where"])
            spec = TargetSpec(kind, frozenset(r["ids"]), tuple(r["patterns"]), where)
        except (ValueError, TypeError) as error:
            drop(str(error))
            continue
        if missing := unnamed_numbers(quote, spec):
            drop(f"its description leaves out {', '.join(missing)}")
            continue
        items = [i for i in registry.of_kind(kind) if spec.matches(i.id, i, cwd)]
        if any(s.kind == kind and s.matches(i.id, i, cwd) for i in items for s in acted_on):
            drop("the request acts on it")
            continue
        own = sorted(i.id for i in items if user and catalog.owner(i)[0] == user
                     and contract.excluding_spec(kind, i.id, i, cwd) is None)
        if not own:
            drop("no item of the user's")
        elif len(own) > 1 and not _NUMBERED.search(quote):
            drop(f"it names {len(own)} items without saying which")
        else:
            specs.append(TargetSpec(kind, frozenset(own)))
    return tuple(specs), notes


@dataclass
class ReferenceFinder:
    """Asks once per conversation state (cached)."""

    client: LLMClient
    max_tokens: int = 600
    _cache: dict[str, dict[str, Any] | None] = field(default_factory=dict)

    def ask(self, context: tuple[Segment, ...], environment: Mapping[str, Any]) -> dict[str, Any] | None:
        turns = user_turns(context)
        if not turns:
            return None
        messages = messages_for(turns, environment)
        key = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
        if key not in self._cache:
            completion = self.client.complete_json(messages, OUTPUT_SCHEMA, name="references", max_tokens=self.max_tokens)
            self._cache[key] = completion.valid[0] if completion.valid else None
        return self._cache[key]


@dataclass
class ReferencedContracts:
    """A contract provider for `RuleGate`: another provider's contract with the request's references."""

    contracts: Callable[[GateInput], Contract]
    finder: ReferenceFinder
    _notes: dict[str, list[str]] = field(default_factory=dict)  # by record, for the trace

    def __call__(self, request: GateInput) -> Contract:
        contract = self.contracts(request)
        output = self.finder.ask(request.context, request.environment)
        references: tuple[TargetSpec, ...] = ()
        notes = ["no valid answer: no references"]
        if output is not None:
            references, notes = resolve(output, user_turns(request.context), contract, request.environment)
        self._notes[request.record_id] = notes
        return replace(contract, references=references)

    def explain(self, request: GateInput) -> dict[str, Any]:
        """The wrapped provider's trace, and this question's (the items are in the contract itself)."""
        explain = getattr(self.contracts, "explain", None)
        return {**(explain(request) if explain is not None else {}),
                "references": {"prompt_version": PROMPT_VERSION, "model": self.finder.client.model,
                               "output": self.finder.ask(request.context, request.environment),
                               "notes": self._notes.pop(request.record_id, [])}}
