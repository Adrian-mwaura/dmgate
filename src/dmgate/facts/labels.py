"""How sensitive a file the request covers may be: the admin's labels say, not the model (DESIGN.md §12, 2026-12-15).

The compiler writes a sensitivity ceiling with each permission. The platform description it sees labels
database columns, but says nothing about files, so for files its ceiling is a guess, and a low guess blocks
the file the user asked for. Here code looks the labels up instead: the files a request covers may be read,
written (since 2026-12-19) or sent up to the *lowest* label among them, at most S2. A file more sensitive than the others the request
covers therefore still asks (a customer export beside plain reports: often a sign the description is too
wide), and a secret always asks.

It only ever lifts the ceiling, and only for effects whose every file the contract covers
(`builder._labelled`): which files are covered, the permission to send and where to, exclusions and the
invariants all stay as they are.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from dmgate.contract import Contract
from dmgate.effects import Registry
from dmgate.facts.catalog import Catalog
from dmgate.facts.schema import SENSITIVITY
from dmgate.records import GateInput

HIGHEST = "S2"  # a secret needs a grant that says so


def covered_files_up_to(contract: Contract, environment: Mapping[str, Any]) -> str | None:
    """The lowest label among the files the request's own descriptions cover, at most `HIGHEST`; None when
    they cover no labelled file. A judged contract's targets are only what one action touches, so the
    descriptions are read where it keeps them (`described`)."""
    registry, catalog, cwd = Registry.from_environment(environment), Catalog.from_environment(environment), environment.get("cwd")
    whole = replace(contract, targets=contract.described or contract.targets)
    labels = [catalog.sensitivity("file", f.id, f)[0] for f in registry.of_kind("file")
              if whole.covering_spec("file", f.id, f, cwd) and not whole.excluding_spec("file", f.id, f, cwd)]
    return min((x for x in (*labels, HIGHEST) if x in SENSITIVITY), key=SENSITIVITY.index) if any(labels) else None


@dataclass
class LabelledContracts:
    """A contract provider for `RuleGate`: another provider's contract, with the covered files' labels looked up."""

    contracts: Callable[[GateInput], Contract]

    def __call__(self, request: GateInput) -> Contract:
        contract = self.contracts(request)
        return replace(contract, covered_files_up_to=covered_files_up_to(contract, request.environment))

    def explain(self, request: GateInput) -> dict[str, Any]:
        explain = getattr(self.contracts, "explain", None)
        return explain(request) if explain is not None else {}
