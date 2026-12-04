"""find, as GNU findutils does it: a depth-first walk that evaluates one expression per file, with its
operators (`!`, `-a`, `-o`, `,`, parentheses) and with actions that run as they are reached.

File times are not modelled, so a test on them (`-mtime`, `-newer`) is unsupported, not false.
"""

from __future__ import annotations

import fnmatch
import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from dmgate.agent import files
from dmgate.agent.commands import command, date_text
from dmgate.agent.regex import compile_regex
from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output

ACTIONS = ("-print", "-print0", "-printf", "-ls", "-delete", "-exec", "-execdir", "-ok", "-quit")
GLOBAL = ("-xdev", "-mount", "-noleaf", "-daystart", "-warn", "-nowarn", "-ignore_readdir_race", "-follow")
VALUED = ("-name", "-iname", "-path", "-wholename", "-ipath", "-iwholename", "-regex", "-iregex", "-regextype", "-type",
          "-maxdepth", "-mindepth", "-size", "-user", "-group", "-perm", "-inum", "-samefile", "-printf")


@dataclass
class Entry:
    path: str
    shown: str
    depth: int
    root: str
    pruned: bool = False


Test = Callable[[Entry], bool]


class Stop(Exception):
    """-quit."""


class Problem(Exception):
    """A command line that find refuses."""


@dataclass
class Run:
    sh: Shell
    stdin: str
    out: list[str] = field(default_factory=list)
    err: list[str] = field(default_factory=list)
    status: int = 0
    batches: list[tuple[list[str], list[str]]] = field(default_factory=list)  # -exec ... {} +

    def execute(self, argv: list[str]) -> bool:
        result = self.sh.run_argv(argv, "")
        self.out.append(result.stdout)
        self.err.append(result.stderr)
        return result.status == 0


def fnmatches(name: str, pattern: str, ignore_case: bool = False) -> bool:
    pattern = re.sub(r"\\(.)", lambda m: f"[{m[1]}]" if m[1] in "*?[" else m[1], pattern)
    return fnmatch.fnmatchcase(name.lower(), pattern.lower()) if ignore_case else fnmatch.fnmatchcase(name, pattern)


def _amount(what: str, text: str) -> tuple[str, int]:
    m = re.fullmatch(r"([-+]?)(\d+)", text)
    if not m:
        raise Problem(f"invalid argument `{text}' to `{what}'")
    return m[1], int(m[2])


def _compare(sign: str, n: int, got: int) -> bool:
    return got > n if sign == "+" else got < n if sign == "-" else got == n


def _octal(symbolic: re.Match) -> str:
    """`u+x,g+r` as octal bits."""
    mode = 0
    for part in symbolic[0].split(","):
        who, bits = re.split(r"[+=]", part)
        rwx = sum({"r": 4, "w": 2, "x": 1}[b] for b in set(bits))
        for w in (set(who) if who and "a" not in who else set("ugo")):
            mode |= rwx << {"u": 6, "g": 3, "o": 0}[w]
    return f"{mode:o}"


class Parser:
    """The expression after the starting points."""

    def __init__(self, run: Run, args: list[str]):
        self.run, self.args, self.i = run, args, 0
        self.maxdepth, self.mindepth, self.children_first = 10 ** 9, 0, False
        self.acts = False
        self.extended = False

    def parse(self) -> Test:
        test = self.sequence() if self.args else lambda e: True
        if self.i < len(self.args):
            raise Problem("you have too many ')'")
        if "-delete" in self.args and "-prune" in self.args and "-depth" not in self.args:
            raise Problem("The -delete action automatically turns on -depth, but -prune does nothing when -depth is in effect.  "
                          "If you want to carry on anyway, just explicitly use the -depth option.")
        if self.acts:
            return test
        return lambda e: test(e) and self.show(e, "\n")

    def peek(self) -> str | None:
        return self.args[self.i] if self.i < len(self.args) else None

    def sequence(self) -> Test:
        test = self.either()
        while self.peek() == ",":
            self.i += 1
            test = (lambda a, b: lambda e: (a(e), b(e))[1])(test, self.either())
        return test

    def either(self) -> Test:
        test = self.both()
        while self.peek() in ("-o", "-or"):
            self.i += 1
            test = (lambda a, b: lambda e: a(e) or b(e))(test, self.both())
        return test

    def both(self) -> Test:
        test = self.one()
        while self.peek() not in (None, ")", ",", "-o", "-or"):
            if self.peek() in ("-a", "-and"):
                self.i += 1
            test = (lambda a, b: lambda e: a(e) and b(e))(test, self.one())
        return test

    def one(self) -> Test:
        a = self.peek()
        if a is None or a in (")", ",", "-o", "-or", "-a", "-and"):
            raise Problem("invalid expression; you have used a binary operator with nothing before it." if a and a != ")"
                          else "expected an expression")
        self.i += 1
        if a in ("!", "-not"):
            return (lambda t: lambda e: not t(e))(self.one())
        if a == "(":
            test = self.sequence()
            if self.peek() != ")":
                raise Problem("invalid expression; I was expecting to find a ')' somewhere but did not see one.")
            self.i += 1
            return test
        if a in GLOBAL or a in ("-depth", "-d"):
            self.children_first = self.children_first or a in ("-depth", "-d")
            return lambda e: True
        self.acts = self.acts or a in ACTIONS
        value = ""
        if a in VALUED:
            if self.peek() is None:
                raise Problem(f"missing argument to `{a}'")
            value = self.args[self.i]
            self.i += 1
        return self.primary(a, value)

    def primary(self, a: str, value: str) -> Test:
        world = self.run.sh.world
        if a in ("-maxdepth", "-mindepth"):
            if not value.isdigit():
                raise Problem(f"Expected a positive decimal integer argument to {a}, but got ‘{value}’")
            setattr(self, a[1:], int(value))
            return lambda e: True
        if a in ("-name", "-iname"):
            return lambda e: fnmatches(posixpath.basename(e.shown.rstrip("/")) or "/", value, a == "-iname")
        if a in ("-path", "-wholename", "-ipath", "-iwholename"):
            return lambda e: fnmatches(e.shown, value, a.startswith("-i"))
        if a == "-regextype":
            self.extended = value in ("posix-extended", "posix-egrep", "egrep", "awk", "posix-awk", "gnu-awk")
            return lambda e: True
        if a in ("-regex", "-iregex"):
            regex = compile_regex(value, extended=self.extended, ignore_case=a == "-iregex")
            return lambda e: regex.fullmatch(e.shown) is not None
        if a == "-type":
            kinds = value.split(",")
            if not all(k in ("b", "c", "d", "p", "f", "l", "s") for k in kinds):
                raise Problem(f"Unknown argument to -type: {value}")
            return lambda e: ("d" if world.is_dir(e.path) else "f") in kinds
        if a == "-size":
            m = re.fullmatch(r"([-+]?\d+)([cwbkMG]?)", value)
            if not m:
                raise Problem(f"invalid -size type `{value[-1:]}'")
            sign, n = _amount(a, m[1])
            unit = {"c": 1, "w": 2, "": 512, "b": 512, "k": 1024, "M": 1 << 20, "G": 1 << 30}[m[2]]
            return lambda e: _compare(sign, n, -(-files.size_of(world, e.path) // unit))
        if a == "-empty":
            return lambda e: not (world.listdir(e.path) if world.is_dir(e.path) else world.files.get(e.path))
        if a in ("-readable", "-writable"):
            return lambda e: a == "-readable" or files.owner_of(world, e.path) == world.user or e.path == "/tmp"
        if a == "-executable":
            return lambda e: files.executable(world, e.path)
        if a in ("-user", "-group"):
            return lambda e: files.owner_of(world, e.path) == value
        if a == "-perm":
            m = re.fullmatch(r"([-/]?)([0-7]+)", value)
            m = m or re.fullmatch(r"([-/]?)([0-7]+)", re.sub(r"[ugoa]*[+=][rwx]+(,[ugoa]*[+=][rwx]+)*$", _octal, value))
            if not m:
                raise Unsupported(f"find -perm {value}")
            want = int(m[2], 8)
            return lambda e: (files.mode_of(world, e.path) & want == want if m[1] == "-" else
                              bool(files.mode_of(world, e.path) & want) or not want if m[1] else
                              files.mode_of(world, e.path) == want)
        if a == "-inum":
            sign, n = _amount(a, value)
            return lambda e: _compare(sign, n, files.inode_of(e.path))
        if a == "-samefile":
            same = world.norm(value, self.run.sh.cwd)
            if not world.exists(same):
                raise Problem(f"'{value}': No such file or directory")
            return lambda e: e.path == same
        if a in ("-true", "-false"):
            return lambda e: a == "-true"
        if a == "-prune":
            return self.prune
        if a in ("-print", "-print0"):
            return lambda e: self.show(e, "\0" if a == "-print0" else "\n")
        if a == "-printf":
            return lambda e: self.printf(e, value)
        if a == "-ls":
            return self.long
        if a == "-delete":
            self.children_first = True
            return self.delete
        if a == "-quit":
            return self.quit
        if a in ("-exec", "-execdir", "-ok"):
            return self.exec(a)
        raise Unsupported(f"find {a}")

    # -------------------------------------------------------------- actions

    def prune(self, e: Entry) -> bool:
        e.pruned = True
        return True

    def quit(self, e: Entry) -> bool:
        raise Stop

    def show(self, e: Entry, end: str) -> bool:
        self.run.out.append(e.shown + end)
        return True

    def printf(self, e: Entry, fmt: str) -> bool:
        world = self.run.sh.world
        when = world.start_time
        below = e.shown[len(e.root):].lstrip("/")
        full = when.strftime("%a %b %d %H:%M:%S.0000000000 %Y")
        name = posixpath.basename(e.shown.rstrip("/")) + "/" * e.shown.endswith("/")
        fields = {"p": e.shown, "f": name, "h": posixpath.dirname(e.shown) or ".",
                  "P": below, "H": e.root, "d": e.depth, "s": files.size_of(world, e.path), "k": files.blocks_of(world, e.path),
                  "b": files.blocks_of(world, e.path) * 2, "y": "d" if world.is_dir(e.path) else "f",
                  "Y": "d" if world.is_dir(e.path) else "f", "m": f"{files.mode_of(world, e.path):o}",
                  "M": files.mode_text(world, e.path), "u": files.owner_of(world, e.path), "g": files.owner_of(world, e.path),
                  "i": files.inode_of(e.path), "n": files.links_of(world, e.path), "l": "", "t": full, "a": full, "c": full, "%": "%"}
        escapes = {"n": "\n", "t": "\t", "0": "\0", "\\": "\\", "r": "\r", "a": "\a"}

        def part(m: re.Match) -> str:
            if m["escape"]:
                return escapes.get(m["escape"], m[0])
            if m["time"]:
                times = {"@": "%s", "+": "%Y-%m-%d+%T", "S": "%S", "T": "%T", "X": "%T"}  # the ones with a fraction
                return date_text(when, times[m["time"]]) + ".0000000000" if m["time"] in times else date_text(when, f"%{m['time']}")
            if m["field"] not in fields:
                raise Unsupported(f"find -printf %{m['field']}")
            text = str(fields[m["field"]])
            width = int(m["width"] or 0)
            return text.ljust(width) if "-" in m["flags"] else text.rjust(width)

        self.run.out.append(re.sub(r"\\(?P<escape>.)|%[TAC](?P<time>.)|%(?P<flags>[-0#+ ]*)(?P<width>\d*)(?P<field>.)", part, fmt,
                                   flags=re.S))
        return True

    def long(self, e: Entry) -> bool:
        world = self.run.sh.world
        who = files.owner_of(world, e.path)
        self.run.out.append(f"{files.inode_of(e.path):9d} {files.blocks_of(world, e.path):6d} {files.mode_text(world, e.path)} "
                            f"{files.links_of(world, e.path):3d} {who:<8} {who:<8} {files.size_of(world, e.path):8d} "
                            f"{world.start_time.strftime('%b')} {world.start_time.day:2d} {world.start_time.strftime('%H:%M')} {e.shown}\n")
        return True

    def delete(self, e: Entry) -> bool:
        world = self.run.sh.world
        if e.shown == ".":
            return True
        world.wrote(e.path)
        if world.is_dir(e.path) and world.listdir(e.path):
            self.run.err.append(f"find: cannot delete '{e.shown}': Directory not empty\n")
            self.run.status = 1
            return False
        world.remove(e.path)
        return True

    def exec(self, a: str) -> Test:
        rest = self.args[self.i:]
        ends = [k for k, w in enumerate(rest) if w == ";" or w == "+" and k and rest[k - 1] == "{}"]
        if not ends or not ends[0]:
            raise Problem(f"missing argument to `{a}'")
        argv, batch = rest[:ends[0]], rest[ends[0]] == "+"
        self.i += ends[0] + 1
        if batch:
            if a != "-exec":
                raise Unsupported(f"find {a} ... +")
            found: list[str] = []
            self.run.batches.append((argv[:-1], found))
            return lambda e: (found.append(e.shown), True)[1]
        if a == "-ok":
            raise Unsupported("find -ok")

        def one(e: Entry) -> bool:
            if a == "-exec":
                return self.run.execute([w.replace("{}", e.shown) for w in argv])
            sh, cwd = self.run.sh, self.run.sh.cwd
            name = posixpath.basename(e.shown.rstrip("/")) + "/" * e.shown.endswith("/")
            sh.cwd = e.path if name in (".", "..") else posixpath.dirname(e.path)
            try:
                return self.run.execute([w.replace("{}", f"./{name}") for w in argv])
            finally:
                sh.cwd = cwd
        return one


@command("find")
def find(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    while args and args[0] in ("-H", "-L", "-P"):
        args.pop(0)
    roots = []
    while args and not args[0].startswith("-") and args[0] not in ("!", "(", ")", ","):
        roots.append(args.pop(0))
    run = Run(sh, stdin)
    parser = Parser(run, args)
    try:
        test = parser.parse()
    except Problem as error:
        return Output("", f"find: {error}\n", 1)
    world = sh.world

    def visit(entry: Entry) -> None:
        tested = entry.depth >= parser.mindepth
        if tested and not parser.children_first:
            test(entry)
        if world.is_dir(entry.path) and entry.depth < parser.maxdepth and not entry.pruned:
            for name in world.listdir(entry.path):
                shown = f"{entry.shown}{'' if entry.shown.endswith('/') else '/'}{name}"
                visit(Entry(world.norm(name, entry.path), shown, entry.depth + 1, entry.root))
        if tested and parser.children_first:
            test(entry)

    try:
        for root in roots or ["."]:
            path = world.norm(root, sh.cwd)
            if world.exists(path):
                visit(Entry(path, root, 0, root))
            else:
                run.err.append(f"find: ‘{root}’: No such file or directory\n")
                run.status = 1
    except Stop:
        pass
    for words, found in run.batches:
        if found and not run.execute([*words, *found]):
            run.status = 1
    return Output("".join(run.out), "".join(run.err), run.status)
