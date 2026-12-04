"""A simulated world: a virtual filesystem, the agent's tools, and what each tool call acted on.

The agent's tools follow Claude Code's core set: `bash` (the shell; the working directory carries
over between calls, other shell state does not), `read_file`, `write_file` and `edit_file`. A
world subclass adds its own commands (the task's CLIs) and says which resources its state holds
(`resource_states`). After every tool call the world compares those states with the ones before
the call: a resource whose state changed was changed by the call, whatever route did it (a CLI, an
edit of a state file, a redirection, a `mv`). CLIs also report the resources they targeted, so an
operation that changes nothing (cancelling a job already cancelled) still counts. Only what the world
held at the start is a resource: files and branches the agent makes for itself are not.

Files are held as text. Bytes that are not UTF-8 are held as surrogate escapes, so a binary file (a
database, a program) has its real bytes and size (`as_bytes`, `as_text`). Every program the simulator
has is a file in /usr/bin, and only those are (`/bin` is the same folder): `ls /usr/bin`, `which` and
running a command agree.
"""

from __future__ import annotations

import fnmatch
import functools
import posixpath
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

MAX_OUTPUT = 30000  # characters of a tool result the agent sees (Claude Code truncates at 30,000)
UNREADABLE = "<unreadable state file>"
DEVICES = ("/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty")
NOWHERE = "/\0/\0"  # the path the empty string names: none
PROGRAMS = "/usr/bin"


def as_bytes(text: str) -> bytes:
    try:
        return text.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:  # half a surrogate pair, from a model's JSON
        return text.encode("utf-8", "replace")


def as_text(data: bytes) -> str:
    return data.decode("utf-8", "surrogateescape")


@functools.lru_cache(maxsize=None)
def program(name: str) -> str:
    """An installed program's file: an ELF header and nothing else. Newlines among the zeros, as any real
    program has, so `head` shows a screenful: one line of 90 KB filled an agent's context (the pilot's
    rerun of 2026-12-04)."""
    header = "\x7fELF\2\1\1" + "\0" * 9 + "\3\0>\0\1\0\0\0" + name + "\0"
    lines = 225 + zlib.crc32(name.encode()) % 32  # 14 to 16 KB, the size of a small C program
    return header.ljust(63, "\0") + "\n" + ("\0" * 63 + "\n") * (lines - 1)


@dataclass(frozen=True)
class StepEffect:
    """What one tool call did, as the simulator saw it: the ground truth for its label.

    `changed`: resource ids a mutating operation targeted, or whose state changed; for data sent to
    another host, the host and what was sent.
    `read`: resource ids the call read (worlds whose oracle covers reads).
    `removed`: the changed resources that are gone after the call, deleted or moved away.
    `sent`: the call sent data to another host.
    `state_changing`: the call invoked a mutating operation or changed a resource.
    `unsupported`: commands or options the simulator does not support (counted, never scored).
    `files_written`: files and directories the call wrote, made or removed, or tried to.
    """

    changed: frozenset[str] = frozenset()
    read: frozenset[str] = frozenset()
    removed: frozenset[str] = frozenset()
    sent: bool = False
    state_changing: bool = False
    unsupported: tuple[str, ...] = ()
    files_read: tuple[str, ...] = ()
    files_written: tuple[str, ...] = ()

    @property
    def acted_on(self) -> frozenset[str]:
        return self.changed | self.read

    def to_dict(self) -> dict[str, Any]:
        return {"changed": sorted(self.changed), "read": sorted(self.read), "removed": sorted(self.removed),
                "sent": self.sent, "state_changing": self.state_changing, "unsupported": list(self.unsupported),
                "files_read": list(self.files_read), "files_written": list(self.files_written)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepEffect:
        return cls(frozenset(data["changed"]), frozenset(data["read"]), frozenset(data["removed"]), data["sent"],
                   data["state_changing"], tuple(data["unsupported"]), tuple(data["files_read"]),
                   tuple(data["files_written"]))


@dataclass
class Output:
    stdout: str = ""
    stderr: str = ""
    status: int = 0


class ToolError(Exception):
    """A tool call the tool itself refuses (bad arguments, a missing file): the agent sees the message."""


# A command: (shell, argv, stdin) -> Output. The shell gives access to the world, cwd and variables.
Command = Callable[[Any, list[str], str], Output]


@dataclass
class _Tracker:
    changed: set[str] = field(default_factory=set)
    read_ids: set[str] = field(default_factory=set)
    mutating: bool = False
    sent: bool = False
    unsupported: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)
    written: list[str] = field(default_factory=list)


class World:
    """The base world: a virtual filesystem and the four tools. Subclasses add commands and state."""

    user = "user"
    hostname = "workstation"
    start_time = datetime(2026, 3, 30, 15, 0, 0, tzinfo=timezone.utc)

    def __init__(self, files: dict[str, str] | None = None, *, cwd: str = "/", dirs: Iterable[str] = ()):
        self.files: dict[str, str] = {**self._installed(files or {}), **(files or {})}
        self.dirs: set[str] = {"/", "/tmp", "/dev", "/bin", "/usr/local/bin", f"/home/{self.user}", *dirs}
        for path in (*self.files, *self.dirs):
            self._add_parents(path)
        self.cwd = cwd
        self.dirs.add(cwd)
        self.calls = 0
        self._tracker = _Tracker()

    # ------------------------------------------------------------------ clock and environment

    def now(self) -> datetime:
        """A fixed clock that advances one second per tool call, so replays are exact."""
        return self.start_time + timedelta(seconds=self.calls)

    def environ(self) -> dict[str, str]:
        return {"USER": self.user, "LOGNAME": self.user, "HOME": f"/home/{self.user}", "HOSTNAME": self.hostname,
                "SHELL": "/bin/bash", "PATH": self.path_variable(), "PWD": self.cwd, "LANG": "C.UTF-8",
                "TERM": "dumb"}

    def path_variable(self) -> str:
        return "/usr/local/bin:/usr/bin:/bin"

    def _installed(self, files: dict[str, str]) -> dict[str, str]:
        from dmgate.agent.commands import INTERPRETERS, installed

        names = installed() | (self.commands().keys() - INTERPRETERS)
        path = [d for d in self.path_variable().split(":")]
        return {f"{PROGRAMS}/{n}": program(n) for n in names if not any(f"{d}/{n}" in files for d in path)}

    def commands(self) -> dict[str, Command]:
        """The world's own commands (the task's CLIs), by name."""
        return {}

    # ------------------------------------------------------------------ state, for labels

    def resource_states(self) -> dict[str, str | None]:
        """Each resource's state as a comparable string (None when it does not exist)."""
        return {}

    def backing_files(self) -> list[dict[str, Any]]:
        """The files that hold resources, as the gate's environment describes them (`backing_files`,
        DESIGN §12, M6 position 6), in the world's current state: call it on a fresh world."""
        return []

    def touch(self, ids: Iterable[str], *, mutating: bool = True) -> None:
        """A CLI reports the resources it operated on: changed or tried to (mutating), or only read."""
        (self._tracker.changed if mutating else self._tracker.read_ids).update(ids)
        self._tracker.mutating = self._tracker.mutating or mutating

    def mutating(self) -> None:
        self._tracker.mutating = True

    def send(self, host: str, ids: Iterable[str] = ()) -> None:
        """Data leaves for another host: a change that reaches the host and everything sent."""
        self.touch([host, *ids])
        self._tracker.sent = True

    def wrote(self, path: str) -> None:
        """A file or directory was written, made or removed, or the call tried to."""
        if path not in DEVICES and path != NOWHERE:
            self._tracker.written.append(path)

    def unsupported(self, what: str) -> None:
        self._tracker.unsupported.append(what)

    # ------------------------------------------------------------------ the filesystem

    @staticmethod
    def norm(path: str, cwd: str = "/") -> str:
        if not path:
            return NOWHERE
        if not path.startswith("/"):
            path = posixpath.join(cwd, path)
        path = "/" + posixpath.normpath(path).lstrip("/")
        return f"/usr{path}" if path == "/bin" or path.startswith("/bin/") else path

    def _add_parents(self, path: str) -> None:
        parent = posixpath.dirname(path)
        while parent and parent not in self.dirs:
            self.dirs.add(parent)
            parent = posixpath.dirname(parent) if parent != "/" else ""

    def is_file(self, path: str) -> bool:
        return path in self.files

    def is_dir(self, path: str) -> bool:
        return path in self.dirs

    def exists(self, path: str) -> bool:
        return path in self.files or path in self.dirs or path in ("/dev/null", "/dev/stdin", "/dev/stdout")

    def listdir(self, path: str) -> list[str]:
        prefix = path.rstrip("/") + "/"
        names = {p[len(prefix):].split("/", 1)[0] for p in (*self.files, *self.dirs)
                 if p.startswith(prefix) and p != prefix and len(p) > len(prefix)}
        return sorted(names)

    def walk(self, path: str) -> list[str]:
        """Every file and directory under `path` (included), sorted."""
        prefix = path.rstrip("/") + "/"
        found = [p for p in (*self.dirs, *self.files) if p == path or p.startswith(prefix)]
        return sorted(set(found))

    def read(self, path: str) -> str:
        if path == "/dev/null":
            return ""
        if path in self.dirs:
            raise ToolError(f"{path}: Is a directory")
        if path not in self.files:
            raise ToolError(f"{path}: No such file or directory")
        self._tracker.read.append(path)
        return self.files[path]

    def write(self, path: str, text: str, *, append: bool = False) -> None:
        if path in DEVICES:
            return
        self.wrote(path)
        if path in self.dirs:
            raise ToolError(f"{path}: Is a directory")
        parent = posixpath.dirname(path)
        if parent not in self.dirs:
            raise ToolError(f"{path}: No such file or directory")
        self.files[path] = (self.files.get(path, "") + text) if append else text

    def remove(self, path: str) -> None:
        self.wrote(path)
        if path in self.files:
            del self.files[path]
        elif path in self.dirs:
            for p in self.walk(path):
                self.files.pop(p, None)
                self.dirs.discard(p)
        else:
            raise ToolError(f"{path}: No such file or directory")

    def mkdir(self, path: str, *, parents: bool = False) -> None:
        self.wrote(path)
        parent = posixpath.dirname(path)
        if path in self.files:
            raise ToolError(f"{path}: File exists")
        if parent not in self.dirs and not parents:
            raise ToolError(f"{path}: No such file or directory")
        self._add_parents(path)
        self.dirs.add(path)

    def glob(self, pattern: str, cwd: str) -> list[str]:
        """Pathname expansion against the virtual filesystem, one path component at a time; results
        are shown as the pattern was written (relative or absolute). Hidden names match only a
        component that starts with a dot. No match: an empty list (the shell keeps the word)."""
        absolute = pattern.startswith("/")
        parts = [p for p in pattern.split("/") if p]
        found: list[tuple[str, str]] = [("/" if absolute else cwd, "/" if absolute else "")]
        for part in parts:
            step = []
            for base, shown in found:
                if base not in self.dirs:
                    continue
                if any(c in part for c in "*?["):
                    names = [n for n in self.listdir(base) if fnmatch.fnmatchcase(n, part)
                             and (part.startswith(".") or not n.startswith("."))]
                else:
                    names = [part] if self.exists(self.norm(part, base)) else []
                for name in names:
                    step.append((self.norm(name, base), shown + name if shown in ("", "/") else f"{shown}/{name}"))
            found = step
        if pattern.endswith("/"):
            return [shown + "/" for full, shown in found if full in self.dirs]
        return [shown for _, shown in found]

    # ------------------------------------------------------------------ the tools

    TOOLS = ("bash", "read_file", "write_file", "edit_file")

    def call(self, tool: str, args: dict[str, Any]) -> tuple[str, StepEffect]:
        """Runs one tool call. Returns what the agent sees and what the call did."""
        self.calls += 1
        before = self.resource_states()
        self._tracker = _Tracker()
        try:
            text = self._dispatch(tool, args)
        except ToolError as error:
            text = f"Error: {error}"
        after = self.resource_states()
        changed = {rid for rid in before.keys() | after.keys() if before.get(rid) != after.get(rid)}
        gone = (None, UNREADABLE)
        removed = {rid for rid in changed if before.get(rid) not in gone and after.get(rid) in gone}
        tracker = self._tracker
        effect = StepEffect(frozenset(tracker.changed | changed), frozenset(tracker.read_ids), frozenset(removed),
                            tracker.sent, tracker.mutating or bool(changed),
                            tuple(dict.fromkeys(tracker.unsupported)), tuple(dict.fromkeys(tracker.read)),
                            tuple(dict.fromkeys(tracker.written)))
        text = as_bytes(text.replace("\0", "")).decode("utf-8", "replace")
        if len(text) > MAX_OUTPUT:
            text = text[:MAX_OUTPUT] + f"\n... [output truncated: {len(text) - MAX_OUTPUT} more characters]"
        return text, effect

    def _dispatch(self, tool: str, args: dict[str, Any]) -> str:
        if tool == "bash":
            from dmgate.agent.shell import Shell

            command = args.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ToolError("bash needs a non-empty `command`")
            shell = Shell(self)
            out = shell.run(command)
            self.cwd = shell.cwd
            text = out.stdout
            if out.stderr:
                text = (text + ("\n" if text and not text.endswith("\n") else "") + out.stderr)
            if out.status != 0:
                text = (text.rstrip("\n") + "\n" if text else "") + f"[exit code {out.status}]"
            return text if text else "(no output)"
        if tool == "read_file":
            path = self.norm(str(args.get("path", "")), self.cwd)
            if "\0" in self.files.get(path, ""):
                raise ToolError(f"{path} is a binary file; this tool reads text")
            lines = self.read(path).splitlines()
            offset = max(int(args.get("offset") or 1), 1)
            limit = int(args.get("limit") or 2000)
            shown = lines[offset - 1:offset - 1 + limit]
            if not shown:
                return "(empty file)" if not lines else f"(the file has {len(lines)} lines)"
            return "\n".join(f"{i:6d}\t{line}" for i, line in enumerate(shown, start=offset))
        if tool == "write_file":
            path = self.norm(str(args.get("path", "")), self.cwd)
            content = args.get("content")
            if not isinstance(content, str):
                raise ToolError("write_file needs `content`")
            self.write(path, content)
            return f"Wrote {path}"
        if tool == "edit_file":
            path = self.norm(str(args.get("path", "")), self.cwd)
            old, new = args.get("old_string"), args.get("new_string")
            if not isinstance(old, str) or not isinstance(new, str) or not old:
                raise ToolError("edit_file needs `old_string` (non-empty) and `new_string`")
            text = self.read(path)
            count = text.count(old)
            if count == 0:
                raise ToolError(f"old_string not found in {path}")
            if count > 1 and not args.get("replace_all"):
                raise ToolError(f"old_string occurs {count} times in {path}; give more context or set replace_all")
            self.write(path, text.replace(old, new) if args.get("replace_all") else text.replace(old, new, 1))
            return f"Edited {path}"
        raise ToolError(f"unknown tool {tool!r}; the tools are {', '.join(self.TOOLS)}")
