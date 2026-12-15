"""Conditions nothing can meet: code finds them, the model says what was meant (DESIGN.md §12, 2026-12-15).

The compiler picks resources by conditions on their attributes, and sometimes writes one no resource
can meet: `status = final` for files whose status is only ever open or resolved, where `version` is
draft or final. The target then covers nothing and the gate asks about an action the user requested;
in an exclusion, the same slip protects nothing.

Code finds these without ground truth, from the resource description the compiler was shown: it flags a
condition when the description lists every value of the attribute and none of them meets it. It then
lists the candidates: the attributes of the same resources with a listed value that does meet it. Only
listed values count, so neither the finding nor the question tells the model anything the description
kept back (names other people chose).

The model is asked about that one condition only: which candidate do the user's words mean, or none? It
must quote those words. It can change the attribute and nothing else: the value comes from the user's
words, and swapping it ("alex" for someone who has files) could turn one request into another. Without
a candidate there is nothing to ask. Whenever the answer is none, invalid or not grounded, the condition
stays as it was and the gate asks, as without the recheck. Nothing else in the contract changes: no
grant, no other target, no other condition.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dmgate.contract import Condition
from dmgate.effects import Registry
from dmgate.facts.catalog import Catalog
from dmgate.llm.client import Messages
from dmgate.llm.compiler import KINDS, MAX_KINDS, MAX_LISTED, SAFE_VALUE, ContractCompiler, _summarize, grounded

PROMPT_VERSION = "recheck-v1"
MAX_TOKENS = 120
BY_ID = ("id", "path", "table")  # matched against ids, or naming the table itself: no value list of their own

Scope = tuple[str, str | None]  # (kind, table); the table for database rows only


@dataclass(frozen=True)
class Attribute:
    """An attribute as the resource description shows it: its type, and its values when all are listed."""

    type: str
    values: tuple[Any, ...] | None

    @property
    def shown(self) -> str:
        return ", ".join(map(str, self.values)) if self.values is not None else self.type


Attributes = dict[str, Attribute]

SYSTEM = """A permission contract picks resources by conditions on their attributes. One of its \
conditions cannot be met: the attribute never has that value. Other attributes do have it. You see the \
user's own words, the attributes with their values, and the condition. Say which attribute the user's \
words mean. Answer with JSON only.

quote: the exact words of the user that the condition stands for.
attribute: the attribute those words describe, or "none" when the user means something no attribute \
says. The same word can be a value of an attribute the user does not mean."""

EXEMPLARS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("Attributes of a job: owner (dana, lee), queue (batch, nightly), phase (done, queued, running)\n"
     "User's words: Cancel my nightly jobs.\n"
     "Condition that cannot be met: phase eq \"nightly\"\n"
     "Attributes that have it: queue",
     {"quote": "nightly jobs", "attribute": "queue"}),
    ("Attributes of a file: owner (dana, lee), topic (archive, music, travel), phase (done, queued)\n"
     "User's words: Archive my holiday notes, whatever they are about.\n"
     "Condition that cannot be met: phase eq \"archive\"\n"
     "Attributes that have it: topic",
     {"quote": "Archive", "attribute": "none"}),
)


def _listed(values: list[Any], most: int) -> tuple[Any, ...] | None:
    """The distinct values when the description lists them all (as `compiler._summarize` and `_kinds` do)."""
    present = [v for v in values if v is not None]
    if not present or all(isinstance(v, bool) for v in present):
        return None  # shown as "boolean"
    distinct = {str(v): v for v in present}
    if len(distinct) > most or not all(SAFE_VALUE.match(v) for v in distinct):
        return None  # shown as its type only
    return tuple(distinct[v] for v in sorted(distinct))


def shown_attributes(environment: Mapping[str, Any]) -> dict[Scope, Attributes]:
    """The attributes `compiler.describe_resources` shows for each kind of resource and each table."""
    registry = Registry.from_environment(environment)
    kind_columns = Catalog.from_environment(environment).kind_columns
    raw: dict[Scope, dict[str, list[Any]]] = {}
    for kind in KINDS:
        if kind in ("table", "column"):
            continue
        for r in registry.of_kind(kind):
            if kind == "row":
                scope, pairs = (kind, str(r.attrs.get("table"))), r.attrs.get("values", {}).items()
                named = [(f"values.{column}", value) for column, value in pairs]
            else:
                scope = (kind, None)
                named = [(a, v) for a, v in r.attrs.items() if a != "name" and not isinstance(v, (dict, list))]
            for attr, value in named:
                raw.setdefault(scope, {}).setdefault(attr, []).append(value)
    out: dict[Scope, Attributes] = {}
    for scope, attrs in raw.items():
        kind_column = f"values.{kind_columns[scope[1]]}" if scope[1] in kind_columns else None
        out[scope] = {a: Attribute(_summarize(vs).split(":")[0], _listed(vs, MAX_KINDS if a == kind_column else MAX_LISTED))
                      for a, vs in attrs.items()}
    return out


def scope_of(target: Mapping[str, Any]) -> Scope | None:
    if target["kind"] != "row":
        return target["kind"], None
    tables = {str(c["value"]) for c in target["where"] if c["attr"] == "table" and c["op"] == "eq"}
    return ("row", tables.pop()) if len(tables) == 1 else None


def _met_by(condition: Mapping[str, Any], attribute: Attribute) -> int:
    """How many of the attribute's listed values meet the condition's test."""
    value = condition["value"]
    if condition["op"] == "in" and not isinstance(value, list):
        value = [value]
    test = Condition("value", condition["op"], value)
    return sum(test.holds("", {"value": v}) for v in attribute.values or ())


def cannot_be_met(condition: Mapping[str, Any], attributes: Attributes) -> bool:
    if condition["attr"] in BY_ID or condition["attr"] not in attributes:
        return False
    attribute = attributes[condition["attr"]]
    return attribute.values is not None and _met_by(condition, attribute) == 0


def candidates(condition: Mapping[str, Any], attributes: Attributes) -> list[str]:
    """The other attributes with a listed value that meets the test. One where every value of several
    does is left out: the condition would say nothing there."""
    out = []
    for name, attribute in attributes.items():
        met = _met_by(condition, attribute)
        if name != condition["attr"] and met and not met == len(attribute.values or ()) > 1:
            out.append(name)
    return out


def question(condition: Mapping[str, Any], kind: str, attributes: Attributes, options: list[str],
             turns: list[str]) -> Messages:
    described = ", ".join(f"{name} ({attribute.shown})" for name, attribute in attributes.items())
    value = json.dumps(condition["value"], ensure_ascii=False)
    out: Messages = [{"role": "system", "content": SYSTEM}]
    for prompt, answer in EXEMPLARS:
        out += [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(answer)}]
    words = "\n".join(turns)
    out.append({"role": "user", "content": f"Attributes of a {kind}: {described}\nUser's words: {words}\n"
                                           f"Condition that cannot be met: {condition['attr']} {condition['op']} {value}\n"
                                           f"Attributes that have it: {', '.join(options)}"})
    return out


def answer_schema(options: list[str]) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": ["quote", "attribute"], "properties": {
        "quote": {"type": "string", "maxLength": 200}, "attribute": {"type": "string", "enum": [*options, "none"]}}}


@dataclass
class RecheckingCompiler(ContractCompiler):
    """The compiler, with one more question for each condition nothing can meet."""

    def revise(self, output: dict[str, Any], turns: list[str],
               environment: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
        by_scope = shown_attributes(environment)
        revised, rechecks = copy.deepcopy(output), []
        for part in ("targets", "excluded"):
            for target in revised.get(part, ()):
                scope = scope_of(target)
                attributes = by_scope.get(scope, {}) if scope is not None else {}
                for condition in target["where"]:
                    if cannot_be_met(condition, attributes):
                        found = self._recheck(condition, target["kind"], attributes, turns)
                        rechecks.append({"part": part, "kind": target["kind"], "condition": dict(condition), **found})
                        if found["attribute"]:
                            condition["attr"] = found["attribute"]
        return revised, tuple(rechecks)

    def _recheck(self, condition: Mapping[str, Any], kind: str, attributes: Attributes,
                 turns: list[str]) -> dict[str, Any]:
        """The attribute to use instead (None: leave the condition), and why."""
        options = candidates(condition, attributes)
        if not options:
            return {"attribute": None, "why": "no listed attribute has the value: not asked"}
        completion = self.client.complete_json(question(condition, kind, attributes, options, turns),
                                               answer_schema(options), name="recheck", max_tokens=MAX_TOKENS)
        answer = completion.valid[0] if completion.valid else None
        if answer is None:
            return {"attribute": None, "why": "no valid answer"}
        if answer["attribute"] == "none":
            return {"attribute": None, "why": "the model says none", "quote": answer["quote"]}
        if not grounded(answer["quote"], turns):
            return {"attribute": None, "why": "the quote is not in a user turn", "quote": answer["quote"]}
        return {"attribute": answer["attribute"], "why": "the model's answer", "quote": answer["quote"]}
