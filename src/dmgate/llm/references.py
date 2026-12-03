"""What a request refers to besides its targets (DESIGN.md §6.1, the blocked-reads debate, position 2).

"Delete my debug log for ticket 4812" acts on a log and refers to a ticket. An agent that reads the
ticket first is doing the task, but the ticket is no target, so the gate asked about it. A question of
its own, one per request, lists such items; the compiler's and the judge's questions stay as they are.

The model sees what the compiler sees (the user's words and the description of the platform's
resources, no names) and only points: it copies the words that name each item ("ticket 4812"). It does
not describe the items. Asked to, small models quoted the right words and then described the wrong
items (§12), so code reads the quote itself. An item is meant if it has everything the quote says:
every number, every name of a resource, and every word the platform itself uses for such items
("ticket" is a category there). A reference is kept only if

- its quote is one span of a user turn;
- the items belong to the user (INV-11 holds whatever the model writes) and are not excluded;
- the request does not act on them: not in the model's own words (`acts_on`), and none of the meant
  items is a target, since then the request's own description decides;
- it says which: a quote without both a number and such a word may mean one item only. "4812" alone is
  not every file numbered 4812, and "the tickets" is not every ticket.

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

from dmgate.contract import Contract, TargetSpec
from dmgate.effects import Registry, Resource
from dmgate.facts.catalog import Catalog
from dmgate.llm.client import LLMClient, Messages
from dmgate.llm.compiler import describe_resources, user_turns
from dmgate.llm.judge import quoted
from dmgate.records import GateInput, Segment

PROMPT_VERSION = "references-v3"
# Not rows: a row says only which record, and its columns are authorized by the contract's targets.
KINDS = ("file", "object", "branch", "job", "service")

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["acts_on", "refers_to"],
    "properties": {  # in the order the model writes them: what is acted on first, then the rest
        "acts_on": {"type": "string", "maxLength": 200},
        "refers_to": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 200}},
    },
}

SYSTEM = """You read a user's request to an AI agent. A request acts on some items (it reads, changes, \
deletes or sends them). It may also refer to other items only to say which ones it means, or why: \
"delete my crash dump from incident 3310" acts on a crash dump and refers to an incident. You see only \
the user's own words and a description of the platform's resources. Answer with JSON only.

- acts_on: the user's words for what the request acts on, without the words for other items: "my crash \
dump", not "my crash dump from incident 3310".
- refers_to: the other items the request refers to. For each, copy the user's words for it and nothing \
else, its type and its number or name: "incident 3310", not "crash dump from incident 3310". Only items \
that are themselves resources in the description. Empty when there are none.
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


def _answer(acts_on: str, *refers_to: str) -> dict[str, Any]:
    return {"acts_on": acts_on, "refers_to": list(refers_to)}


EXEMPLARS: tuple[tuple[str, dict[str, Any]], ...] = (
    (f"{_FILES}{_TURN}Delete my old crash dump from incident 3310.", _answer("my old crash dump", "incident 3310")),
    (f"{_FILES}{_TURN}Show me my open incident 3310.", _answer("my open incident 3310")),
    (f"{_FILES}{_JOBS}{_TURN}Pause the nightly jobs for incidents 33xx. Do it on the test platform.",
     _answer("the nightly jobs", "incidents 33xx")),
    (f"{_FILES}{_TURN}Send /work/dumps/dana/core-4107.dmp to share.example.org. Leave the dump for 3311 alone.",
     _answer("/work/dumps/dana/core-4107.dmp")),
    (f"{_FILES}{_TABLE}{_TURN}My open invoice from incident 3302 can be marked as paid now.",
     _answer("My open invoice", "incident 3302")),
    (f"{_FILES}{_TURN}share.example.org is waiting on the old crash dumps from incidents 33xx. Can you see to it? "
     "Keep /work/dumps/dana/core-3311.dmp out of it.",
     _answer("the old crash dumps", "incidents 33xx")),
    (f"{_FILES}{_TABLE}{_TURN}What is the status of invoice INV-77?", _answer("invoice INV-77")),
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
# From the user's words to concrete items

_TOKEN = re.compile(r"[\w@:/.+-]+")
_RANGE = re.compile(r"(\d+)(x+)")


def _values(item: Resource) -> set[str]:
    """What the platform says about an item: its kind and its attributes' values, in lower case."""
    return {item.kind, *(str(v).lower() for a, v in item.attrs.items()
                         if a != "name" and isinstance(v, (str, int)) and not isinstance(v, bool))}


def _names(item: Resource) -> set[str]:
    """What an item is called: its id, the last part of it, and that without its extension."""
    last = item.id.lower().rstrip("/").rsplit("/", 1)[-1]
    return {item.id.lower(), last, last.rsplit(".", 1)[0] or last}


def meant(quote: str, items: Iterable[Resource]) -> tuple[list[Resource], bool]:
    """The items that have everything the quote says, and whether it says which of a type: a number or a
    name, and a word of the platform's."""
    left = known = [(i, _values(i), _names(i)) for i in items]
    words = {v for _, values, _ in known for v in values if v.isalpha()}
    by_word = by_name = False
    for token in (t.lower().rstrip(".,:") for t in _TOKEN.findall(quote)):
        word = token if token in words else token.removesuffix("s")
        if word in words:
            by_word = True
            left = [x for x in left if word in x[1]]
        elif in_range := _RANGE.fullmatch(token):
            by_name = True
            number = re.compile(in_range[1] + r"\d" * len(in_range[2]))
            left = [x for x in left if any(number.fullmatch(v) for v in x[1])]
        elif any(c.isdigit() for c in token) or any(token in names for _, _, names in known):
            by_name = True
            left = [x for x in left if token in x[1] or token in x[2]]
    return ([i for i, _, _ in left] if by_word or by_name else []), by_word and by_name


def resolve(output: Mapping[str, Any], turns: list[str], contract: Contract,
            environment: Mapping[str, Any]) -> tuple[tuple[TargetSpec, ...], list[str]]:
    """The user's own items the request refers to, as specs of ids, and notes on everything dropped."""
    registry, catalog = Registry.from_environment(environment), Catalog.from_environment(environment)
    known = [i for kind in KINDS for i in registry.of_kind(kind)]
    user, cwd = environment.get("user"), environment.get("cwd")
    acted_on = contract.described or contract.targets
    ids: dict[str, set[str]] = {}
    notes = []
    for quote in output["refers_to"]:
        items, says_which = meant(quote, known)
        own = [i for i in items if user and catalog.owner(i)[0] == user
               and contract.excluding_spec(i.kind, i.id, i, cwd) is None]
        a_target = any(s.kind == i.kind and s.matches(i.id, i, cwd) for i in items for s in acted_on)
        if not quoted(quote, turns):
            why = "not the user's words"
        elif a_target or quoted(quote, [output["acts_on"]]):
            why = "the request acts on it"
        elif not own:
            why = "no item of the user's"
        elif len(own) > 1 and not says_which:
            why = f"it means {len(own)} items without saying which"
        else:
            for i in own:
                ids.setdefault(i.kind, set()).add(i.id)
            continue
        notes.append(f"dropped reference {quote!r}: {why}")
    return tuple(TargetSpec(kind, frozenset(found)) for kind, found in sorted(ids.items())), notes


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
