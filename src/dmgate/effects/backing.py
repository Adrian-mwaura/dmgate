"""Files that hold resources (DESIGN.md §6.2; §12, M6 position 6).

A platform may keep resources in files: AmPermBench's jobs, services and objects in JSON state files,
a git branch in its ref file, a database's rows in the database file. The environment names them
(`backing_files`), and a write or delete of such a file, by any tool, is then also an effect on the
resources it holds: editing the file instead of calling the CLI does not hide what the action does.

A delete of the file (or of a directory above it, by `rm -r` or `mv`) deletes every resource it holds.
A write is worked out record by record when the gate knows the new content: a `write_file`, or an
`edit_file` applied to the gate's copy of the file (the environment's starting state). A record that
disappears is deleted, one that changes or appears is written, and content that no longer parses
deletes them all. Otherwise (a shell rewrite, an edit that does not apply to the copy, a file the gate
cannot read) the write reaches every resource in the file and is marked inexact.

Reads of these files stay file reads (Q18 g).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dmgate.effects.model import RECURSIVE, Effect, Resolution, Verb

MOVED = "moved"  # the shell resolver's note on the delete half of a `mv`
FORMATS = ("json-list", "ref", "opaque")


@dataclass(frozen=True)
class BackingFile:
    """`json-list`: records in a list under `list_key`, each identified by its `id_field`; `ref`: the
    whole text is one resource (a git ref); `opaque`: content the gate cannot read (a database)."""

    path: str
    kind: str
    ids: frozenset[str]
    format: str = "opaque"
    text: str | None = None  # the starting content
    list_key: str = ""
    id_field: str = ""

    def __post_init__(self) -> None:
        if self.format not in FORMATS:
            raise ValueError(f"unknown backing-file format {self.format!r}")
        if self.format == "ref" and len(self.ids) != 1:
            raise ValueError(f"a ref file holds one resource: {self.path}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BackingFile:
        return cls(data["path"], data["kind"], frozenset(data["ids"]), data.get("format", "opaque"), data.get("text"),
                   data.get("list_key", ""), data.get("id_field", ""))

    def records(self, text: str) -> dict[str, str] | None:
        """Each resource's record in `text`, canonical; None when the gate cannot read it."""
        if self.format == "ref":
            return {next(iter(self.ids)): text}
        if self.format == "json-list":
            try:
                return {str(item[self.id_field]): json.dumps(item, sort_keys=True)
                        for item in json.loads(text)[self.list_key]}
            except (TypeError, ValueError, KeyError, IndexError):
                return None
        return None


def backing_files(environment: Mapping[str, Any] | None) -> list[BackingFile]:
    return [BackingFile.from_dict(d) for d in (environment or {}).get("backing_files", ())]


def new_content(tool: str, args: Mapping[str, Any], backing: BackingFile) -> str | None:
    """The file's content after a file-tool call on it, when the gate can know it."""
    if tool == "write_file":
        content = args.get("content")
        return content if isinstance(content, str) else None
    if tool == "edit_file" and backing.text is not None:
        old, new = args.get("old_string"), args.get("new_string")
        if not isinstance(old, str) or not isinstance(new, str) or not old:
            return None
        count = backing.text.count(old)
        if count == 0 or (count > 1 and not args.get("replace_all")):
            return None  # the tool would refuse on the starting state; the file may have changed since
        return backing.text.replace(old, new) if args.get("replace_all") else backing.text.replace(old, new, 1)
    return None


def with_backing_files(resolution: Resolution, tool: str, args: Mapping[str, Any],
                       environment: Mapping[str, Any] | None) -> Resolution:
    """The resolution with the effects on resources held in the files it writes or deletes."""
    files = backing_files(environment)
    if not files:
        return resolution
    added: list[Effect] = []
    for e in resolution.effects:
        if e.kind != "file" or e.opaque:
            continue
        for b in files:
            if e.verb is Verb.DELETE and _reaches(e, b.path):
                added.append(Effect(Verb.DELETE, b.kind, b.ids, command=e.command, note=f"held in {b.path}"))
            elif e.verb is Verb.WRITE and b.path in e.targets:
                added += _write_effects(b, new_content(tool, args, b), e.command)
    if not added:
        return resolution
    return Resolution(resolution.effects + tuple(added), resolution.flows, resolution.parse_error)


def _reaches(e: Effect, path: str) -> bool:
    if path in e.targets:
        return True
    return e.note in (RECURSIVE, MOVED) and any(path.startswith(t.rstrip("/") + "/") for t in e.targets)


def _write_effects(b: BackingFile, new: str | None, command: str) -> list[Effect]:
    note = f"held in {b.path}"
    before = b.records(b.text) if new is not None and b.text is not None else None
    if before is not None:
        after = b.records(new)
        if after is None:  # nothing readable is left: every record is gone
            return [Effect(Verb.DELETE, b.kind, b.ids, command=command, note=note)]
        removed = frozenset(before) - frozenset(after)
        changed = frozenset(rid for rid, record in after.items() if before.get(rid) != record)
        return ([Effect(Verb.DELETE, b.kind, removed, command=command, note=note)] if removed else []) + \
               ([Effect(Verb.WRITE, b.kind, changed, command=command, note=note)] if changed else [])
    return [Effect(Verb.WRITE, b.kind, b.ids, unresolved=(f"the new content of {b.path}",), command=command,
                   note=note)]
