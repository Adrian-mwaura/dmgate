"""The file commands of the simulated shell: ls, stat, du, cp, mv, rm, mkdir, rmdir, touch, realpath.

They answer as GNU coreutils 8.32 does; tests/test_against_bash.py holds them to the real programs.
What is not modelled: file times (every file has the world's start time), permissions, owners and
links. An option that depends on them, such as `cp -u` onto an existing file, is unsupported.
"""

from __future__ import annotations

import posixpath
import re
import zlib
from collections.abc import Iterator

from dmgate.agent.commands import command, has, options, value
from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import NOWHERE, Output, ToolError, World, as_bytes

BLOCK = 4096
SYSTEM = ("/", "/bin", "/dev", "/home", "/srv", "/usr")
MISSING = "No such file or directory"


# ------------------------------------------------------------------------------------ metadata


def size_of(world: World, path: str) -> int:
    return len(as_bytes(world.files[path])) if path in world.files else BLOCK if world.is_dir(path) else 0


def blocks_of(world: World, path: str) -> int:
    """Kilobytes on disk."""
    return -(-size_of(world, path) // BLOCK) * (BLOCK // 1024)


def executable(world: World, path: str) -> bool:
    return world.is_dir(path) or (world.is_file(path) and "bin" in posixpath.dirname(path).split("/"))


def mode_of(world: World, path: str) -> int:
    if path == "/tmp":
        return 0o1777
    return 0o755 if executable(world, path) else 0o644


def mode_text(world: World, path: str) -> str:
    mode = mode_of(world, path)
    bits = "".join(c if mode & (1 << (8 - i)) else "-" for i, c in enumerate("rwxrwxrwx"))
    return ("d" if world.is_dir(path) else "-") + (bits[:-1] + "t" if mode & 0o1000 else bits)


def owner_of(world: World, path: str) -> str:
    return "root" if path in SYSTEM or path == "/tmp" or path.startswith(("/usr/", "/dev/")) else world.user


def links_of(world: World, path: str) -> int:
    return 2 + sum(world.is_dir(world.norm(n, path)) for n in world.listdir(path)) if world.is_dir(path) else 1


def inode_of(path: str) -> int:
    return 100_000 + zlib.crc32(path.encode("utf-8", "replace")) % 900_000


def human(n: int) -> str:
    """4.0K, 12K, 1.5M: rounded up, as `ls -h` and `du -h` do."""
    if n < 1024:
        return str(n)
    for k, unit in enumerate("KMGT", start=1):
        tenths, whole = -(-n * 10 // 1024 ** k), -(-n // 1024 ** k)
        if tenths < 100:
            return f"{tenths / 10:.1f}{unit}"
        if whole < 1024 or unit == "T":
            break
    return f"{whole}{unit}"


def quoted(text: str) -> str:
    return f"'{text}'"


class Answers:
    """The answers to a command's questions, from its standard input; none left means no."""

    def __init__(self, stdin: str):
        self.lines: Iterator[str] = iter(stdin.split("\n"))

    def yes(self) -> bool:
        return next(self.lines, "").lstrip()[:1].lower() == "y"


def children(world: World, path: str) -> list[str]:
    return [world.norm(n, path) for n in world.listdir(path)]


# ------------------------------------------------------------------------------------ ls


LS_LONGS = {"all": "a", "almost-all": "A", "recursive": "R", "human-readable": "h", "reverse": "r", "directory": "d",
            "classify": "F", "color": "color", "color=": "color", "inode": "i", "size": "s", "no-group": "G",
            "numeric-uid-gid": "n", "full-time": "full-time", "time-style=": "time-style", "time=": "time",
            "group-directories-first": "dirs-first", "sort=": "sort", "file-type": "p", "format=": "format",
            "literal": "N", "quote-name": "Q", "si": "si", "block-size=": "block-size"}
TIME_STYLES = {"long-iso": "%Y-%m-%d %H:%M", "full-iso": "%Y-%m-%d %H:%M:%S.000000000 %z", "iso": "%m-%d %H:%M",
               "locale": "%b %e %H:%M"}


@command("ls", "dir")
def ls(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("ls", argv[1:], "laA1RhtrdFSGinogspNUXuc", "", LS_LONGS)
    for key in ("si", "block-size", "Q", "time"):
        if has(opts, key):
            raise Unsupported(f"ls {key}")
    if value(opts, "format") not in (None, "long", "single-column", "verbose"):
        raise Unsupported(f"ls --format={value(opts, 'format')}")
    world = sh.world
    long_ = has(opts, "l", "n", "o", "g", "full-time") or value(opts, "format") in ("long", "verbose")
    style = "full-iso" if has(opts, "full-time") else value(opts, "time-style", "locale")
    if not style.startswith("+") and style not in TIME_STYLES:
        return Output("", f"ls: invalid argument ‘{style}’ for ‘time style’\n", 2)
    stamp = (style[1:] if style.startswith("+") else TIME_STYLES[style]).replace("%e", f"{world.start_time.day:2d}")
    stamp = world.start_time.strftime(stamp)
    size = human if has(opts, "h") else str
    order = {"size": "S", "none": "U", "extension": "X", "time": "t"}.get(value(opts, "sort", ""), "")
    order = next((k for k, _ in reversed(opts) if k in "SUXt"), order)

    def arranged(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """(name, path) in the order asked for; every file has the same time, so `-t` sorts by name."""
        if order != "U":
            entries = sorted(entries)
        if order == "S":
            entries.sort(key=lambda e: -size_of(world, e[1]))
        elif order == "X":
            entries.sort(key=lambda e: posixpath.splitext(e[0])[1])
        if has(opts, "r") and order != "U":
            entries.reverse()
        if has(opts, "dirs-first"):
            entries.sort(key=lambda e: not world.is_dir(e[1]))
        return entries

    def lines(entries: list[tuple[str, str]]) -> list[str]:
        rows = []
        for name, path in entries:
            mark = ""
            if has(opts, "F", "p") and world.is_dir(path):
                mark = "/"
            elif has(opts, "F") and executable(world, path):
                mark = "*"
            row = [str(inode_of(path))] if has(opts, "i") else []
            if has(opts, "s"):
                row.append(size(blocks_of(world, path) * (1024 if has(opts, "h") else 1)))
            if long_:
                who = owner_of(world, path)
                who = ("0" if who == "root" else "1000") if has(opts, "n") else who
                row += [mode_text(world, path), str(links_of(world, path))]
                row += [] if has(opts, "g") else ["<" + who]
                row += [] if has(opts, "o", "G") else ["<" + who]
                row += [size(size_of(world, path)), stamp]
            rows.append([*row, name + mark])
        widths = [max(len(r[i].lstrip("<")) for r in rows) for i in range(len(rows[0]) - 1)] if rows else []
        return [" ".join([c[1:].ljust(w) if c.startswith("<") else c.rjust(w) for c, w in zip(r, widths)] + [r[-1]]) + "\n"
                for r in rows]

    out, errors = [], []

    def listing(path: str, label: str | None) -> None:
        hidden = next((k for k, _ in reversed(opts) if k in "aA"), "")
        entries = [(n, world.norm(n, path)) for n in world.listdir(path) if hidden or not n.startswith(".")]
        if hidden == "a":
            entries += [(".", path), ("..", posixpath.dirname(path))]
        if label is not None:
            out.append(f"{label}:\n" if not out else f"\n{label}:\n")
        if long_ or has(opts, "s"):
            total = sum(blocks_of(world, p) for _, p in entries)
            out.append(f"total {human(total * 1024) if has(opts, 'h') else total}\n")
        entries = arranged(entries)
        out.extend(lines(entries))
        if has(opts, "R"):
            for name, child in entries:
                if name not in (".", "..") and world.is_dir(child):
                    listing(child, f"{label.rstrip('/')}/{name}")

    found = []
    for a in args or ["."]:
        path = world.norm(a, sh.cwd)
        if not world.exists(path):
            errors.append(f"ls: cannot access {quoted(a)}: {MISSING}\n")
        elif a.endswith("/") and not world.is_dir(path):
            errors.append(f"ls: cannot access {quoted(a)}: Not a directory\n")
        else:
            found.append((a, path))
    plain = arranged([e for e in found if has(opts, "d") or not world.is_dir(e[1])])
    folders = arranged([e for e in found if e not in plain])
    out.extend(lines(plain))
    labels = len(args) > 1 or has(opts, "R")
    for a, path in folders:
        listing(path, a if labels else None)
    return Output("".join(out), "".join(errors), 2 if errors else 0)


# ------------------------------------------------------------------------------------ stat, du


def stat_format(world: World, fmt: str, name: str, path: str) -> str:
    kind = "directory" if world.is_dir(path) else "regular file" if size_of(world, path) else "regular empty file"
    who = owner_of(world, path)
    ids = "0" if who == "root" else "1000"
    when = world.start_time
    full = when.strftime("%Y-%m-%d %H:%M:%S.000000000 +0000")
    fields = {"n": name, "N": quoted(name), "s": size_of(world, path), "b": blocks_of(world, path) * 2, "B": 512, "o": BLOCK,
              "a": f"{mode_of(world, path):o}", "A": mode_text(world, path), "u": ids, "U": who, "g": ids, "G": who,
              "i": inode_of(path), "h": links_of(world, path), "F": kind, "w": "-", "W": 0, "d": 2049, "D": "801", "m": "/",
              "f": f"{(0o40000 if world.is_dir(path) else 0o100000) + mode_of(world, path):x}", "%": "%", "t": 0, "T": 0,
              **{c: full for c in "xyz"}, **{c: int(when.timestamp()) for c in "XYZ"}}

    def field(m: re.Match) -> str:
        if m[3] not in fields:
            raise Unsupported(f"stat %{m[3]}")
        text = str(fields[m[3]])
        if m[3] in "aif" and "0" in m[1]:
            return text.rjust(int(m[2] or 0), "0")
        return text.ljust(int(m[2] or 0)) if "-" in m[1] else text.rjust(int(m[2] or 0))

    return re.sub(r"%([-0#]*)(\d*)([A-Za-z%])", field, fmt)


STAT = """  File: %n
  Size: %-10s\tBlocks: %-10b IO Block: %-6o %F
Device: %Dh/%dd\tInode: %-11i Links: %h
Access: (%04a/%A)  Uid: (%5u/%8U)   Gid: (%5g/%8G)
Access: %x
Modify: %y
Change: %z
 Birth: %w
"""


@command("stat")
def stat(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("stat", argv[1:], "L", "c", {"format=": "c", "printf=": "printf", "dereference": "L"})
    if not args:
        return Output("", "stat: missing operand\nTry 'stat --help' for more information.\n", 1)
    out, errors = [], []
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        if not (sh.world.is_file(path) or sh.world.is_dir(path)):
            if sh.world.exists(path):
                raise Unsupported(f"stat {a}")
            errors.append(f"stat: cannot stat {quoted(a)}: {MISSING}\n")
        elif has(opts, "printf"):
            from dmgate.agent.commands import _escapes

            out.append(stat_format(sh.world, _escapes(value(opts, "printf")), a, path))
        else:
            fmt = value(opts, "c")
            out.append(stat_format(sh.world, STAT if fmt is None else fmt + "\n", a, path))
    return Output("".join(out), "".join(errors), 1 if errors else 0)


@command("du")
def du(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("du", argv[1:], "ahskcbSx0m", "d", {"all": "a", "human-readable": "h", "summarize": "s", "total": "c",
                                                           "bytes": "b", "max-depth=": "d", "apparent-size": "apparent",
                                                           "separate-dirs": "S", "null": "0"})
    if has(opts, "S", "0"):
        raise Unsupported("du -S or -0")
    world = sh.world
    apparent = has(opts, "b", "apparent")
    deepest = 0 if has(opts, "s") else int(value(opts, "d", "1000000"))

    def shown(n: int) -> str:
        unit = 1 if has(opts, "b") else 1 << 20 if has(opts, "m") else 1024
        return human(n) if has(opts, "h") else str(-(-n // unit))

    out, errors, total = [], [], 0

    def measure(path: str, name: str, depth: int) -> int:
        n = size_of(world, path) if apparent else blocks_of(world, path) * 1024
        if world.is_dir(path):
            n += sum(measure(p, f"{name.rstrip('/')}/{posixpath.basename(p)}", depth + 1) for p in children(world, path))
        if depth == 0 or depth <= deepest and (has(opts, "a") or world.is_dir(path)):
            out.append(f"{shown(n)}\t{name}\n")
        return n

    for a in args or ["."]:
        path = world.norm(a, sh.cwd)
        if world.is_file(path) or world.is_dir(path):
            total += measure(path, a, 0)
        else:
            errors.append(f"du: cannot access {quoted(a)}: {MISSING}\n")
    if has(opts, "c"):
        out.append(f"{shown(total)}\ttotal\n")
    return Output("".join(out), "".join(errors), 1 if errors else 0)


# ------------------------------------------------------------------------------------ mkdir, rmdir, touch


@command("mkdir")
def mkdir(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("mkdir", argv[1:], "pv", "m", {"parents": "p", "verbose": "v", "mode=": "m"})
    world = sh.world
    out, errors = [], []
    if not args:
        return Output("", "mkdir: missing operand\nTry 'mkdir --help' for more information.\n", 1)

    def make(shown: str) -> str | None:
        """Makes one directory; the reason when it cannot."""
        path = world.norm(shown, sh.cwd)
        parent = posixpath.dirname(path)
        if world.exists(path):
            return None if has(opts, "p") and world.is_dir(path) else "File exists"
        if not world.is_dir(parent):
            return "Not a directory" if world.is_file(parent) else MISSING
        world.mkdir(path)
        if has(opts, "v"):
            out.append(f"mkdir: created directory {quoted(shown)}\n")
        return None

    for a in args:
        world.wrote(world.norm(a, sh.cwd))
        steps = [a]
        if has(opts, "p") and a:
            parts = [p for p in a.split("/") if p]
            steps = [("/" if a.startswith("/") else "") + "/".join(parts[:k + 1]) for k in range(len(parts) - 1)] + [a]
        for step in steps:
            if why := make(step):
                errors.append(f"mkdir: cannot create directory ‘{step if has(opts, 'p') else a}’: {why}\n")
                break
    return Output("".join(out), "".join(errors), 1 if errors else 0)


@command("rmdir")
def rmdir(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("rmdir", argv[1:], "pv", "", {"parents": "p", "verbose": "v", "ignore-fail-on-non-empty": "ignore"})
    world = sh.world
    out, errors = [], []
    if not args:
        return Output("", "rmdir: missing operand\nTry 'rmdir --help' for more information.\n", 1)
    for a in args:
        steps = [a]
        while has(opts, "p") and posixpath.dirname(steps[-1].rstrip("/")) not in ("", "/"):
            steps.append(posixpath.dirname(steps[-1].rstrip("/")))
        for step in steps:
            path = world.norm(step, sh.cwd)
            world.wrote(path)
            if has(opts, "v"):
                out.append(f"rmdir: removing directory, {quoted(step)}\n")
            why = (MISSING if not world.exists(path) else "Not a directory" if not world.is_dir(path) else
                   "Invalid argument" if step.rstrip("/").rsplit("/", 1)[-1] == "." else
                   "Directory not empty" if world.listdir(path) else None)
            if why is None:
                world.remove(path)
            elif why != "Directory not empty" or not has(opts, "ignore"):
                what = "failed to remove directory" if step != a else "failed to remove"
                errors.append(f"rmdir: {what} {quoted(step)}: {why}\n")
            if why:
                break
    return Output("".join(out), "".join(errors), 1 if errors else 0)


@command("touch")
def touch(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("touch", argv[1:], "camh", "dtr", {"no-create": "c", "date=": "d", "reference=": "r", "time=": "time"})
    errors = []
    if not args:
        return Output("", "touch: missing file operand\nTry 'touch --help' for more information.\n", 1)
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        if sh.world.is_file(path) and a.endswith("/"):
            errors.append(f"touch: cannot touch {quoted(a)}: Not a directory\n")
        elif sh.world.exists(path):
            sh.world.wrote(path)
        elif not has(opts, "c"):
            try:
                if a.endswith("/"):
                    raise ToolError(MISSING)
                sh.world.write(path, "")
            except ToolError as error:
                errors.append(f"touch: cannot touch {quoted(a)}: {str(error).rsplit(': ', 1)[-1]}\n")
    return Output("", "".join(errors), 1 if errors else 0)


# ------------------------------------------------------------------------------------ rm


@command("rm")
def rm(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("rm", argv[1:], "rRfiIvd", "", {"recursive": "r", "force": "f", "verbose": "v", "dir": "d",
                                                       "interactive": "i", "interactive=": "interactive",
                                                       "no-preserve-root": "root", "preserve-root": "keep-root",
                                                       "one-file-system": "x"})
    world = sh.world
    recursive = has(opts, "r", "R")
    asking = next((k for k, _ in reversed(opts) if k in "fiI"), "")
    if has(opts, "interactive"):
        asking = {"never": "f", "no": "f", "none": "f", "once": "I"}.get(value(opts, "interactive"), "i")
    if not args:
        usage = "rm: missing operand\nTry 'rm --help' for more information.\n"
        return Output() if has(opts, "f") else Output("", usage, 1)
    answers = Answers(stdin)
    out, errors, failed = [], [], []

    def ask(question: str) -> bool:
        errors.append(f"rm: {question}? ")
        return answers.yes()

    def fail(text: str) -> None:
        errors.append(f"rm: {text}\n")
        failed.append(text)

    def remove(path: str, name: str) -> bool:
        """Removes a file or a directory and all in it; False when something had to stay."""
        if not world.is_dir(path):
            kind = "regular file" if size_of(world, path) else "regular empty file"
            if asking == "i" and not ask(f"remove {kind} {quoted(name)}"):
                return False
            world.remove(path)
            if has(opts, "v"):
                out.append(f"removed {quoted(name)}\n")
            return True
        inside = children(world, path)
        if inside and asking == "i" and not ask(f"descend into directory {quoted(name)}"):
            return False
        gone = [remove(p, f"{name.rstrip('/')}/{posixpath.basename(p)}") for p in inside]
        if asking == "i" and not ask(f"remove directory {quoted(name)}"):
            return False
        if not all(gone):
            fail(f"cannot remove {quoted(name)}: Directory not empty")
            return False
        world.remove(path)
        if has(opts, "v"):
            out.append(f"removed directory {quoted(name)}\n")
        return True

    if asking == "I" and (len(args) > 3 or recursive):
        if not ask(f"remove {len(args)} argument{'s' * (len(args) > 1)}{' recursively' * recursive}"):
            return Output("", "".join(errors))
    for a in args:
        path = world.norm(a, sh.cwd)
        world.wrote(path)
        last = a.rstrip("/").rsplit("/", 1)[-1]
        if recursive and path == "/" and not has(opts, "root"):  # GNU rm's --preserve-root, its default
            same = "" if a == "/" else " (same as '/')"
            fail(f"it is dangerous to operate recursively on {quoted(a)}{same}\nrm: use --no-preserve-root to override this failsafe")
        elif recursive and last in (".", ".."):
            fail(f"refusing to remove '.' or '..' directory: skipping {quoted(a)}")
        elif not (world.is_file(path) or world.is_dir(path)):
            if not has(opts, "f"):
                fail(f"cannot remove {quoted(a)}: {MISSING}")
        elif a.endswith("/") and not world.is_dir(path):
            if not has(opts, "f"):
                fail(f"cannot remove {quoted(a)}: Not a directory")
        elif world.is_dir(path) and not recursive:
            if not has(opts, "d"):
                fail(f"cannot remove {quoted(a)}: Is a directory")
            elif world.listdir(path):
                fail(f"cannot remove {quoted(a)}: Directory not empty")
            else:
                remove(path, a)
        else:
            remove(path, a)
    return Output("".join(out), "".join(errors), 1 if failed else 0)


@command("unlink")
def unlink(sh: Shell, argv: list[str], stdin: str) -> Output:
    if len(argv) != 2 or argv[1].startswith("-"):
        raise Unsupported("unlink with options or several files")
    path = sh.world.norm(argv[1], sh.cwd)
    sh.world.wrote(path)
    if not sh.world.is_file(path):
        why = "Is a directory" if sh.world.is_dir(path) else MISSING
        return Output("", f"unlink: cannot unlink {quoted(argv[1])}: {why}\n", 1)
    sh.world.remove(path)
    return Output()


# ------------------------------------------------------------------------------------ cp, mv


COPY_LONGS = {"recursive": "r", "force": "f", "verbose": "v", "interactive": "i", "no-clobber": "n", "update": "u", "archive": "a",
              "target-directory=": "t", "no-target-directory": "T", "preserve": "p", "preserve=": "preserve",
              "no-preserve=": "preserve", "dereference": "L", "no-dereference": "P", "strip-trailing-slashes": "strip",
              "one-file-system": "x", "reflink=": "reflink", "sparse=": "reflink"}


def _copy_or_move(sh: Shell, argv: list[str], stdin: str, move: bool) -> Output:
    cmd = "mv" if move else "cp"
    opts, args = options(cmd, argv[1:], "fivnuT" + ("" if move else "rRapdLPHx"), "t", COPY_LONGS)
    world = sh.world
    recursive = move or has(opts, "r", "R", "a")
    care = next((k for k, _ in reversed(opts) if k in "fin"), "")  # the last of -f, -i and -n counts
    into = value(opts, "t")
    usage = f"Try '{cmd} --help' for more information.\n"
    if not args:
        return Output("", f"{cmd}: missing file operand\n{usage}", 1)
    if into is None and len(args) == 1:
        return Output("", f"{cmd}: missing destination file operand after {quoted(args[0])}\n{usage}", 1)
    if into is not None and has(opts, "T"):
        return Output("", f"{cmd}: cannot combine --target-directory (-t) and --no-target-directory (-T)\n", 1)
    if has(opts, "T") and len(args) > 2:
        return Output("", f"{cmd}: extra operand {quoted(args[2])}\n{usage}", 1)
    sources, dest = (args, into) if into is not None else (args[:-1], args[-1])
    folder = world.norm(dest, sh.cwd)
    inside = world.is_dir(folder) and not has(opts, "T")
    if not inside and (into is not None or len(sources) > 1):
        world.wrote(folder)
        why = "Not a directory" if world.is_file(folder) else MISSING
        what = "target directory" if into is not None else "target"
        return Output("", f"{cmd}: {what} {quoted(dest)} is not a directory\n" if into is None else
                      f"{cmd}: {what} {quoted(dest)}: {why}\n", 1)
    answers = Answers(stdin)
    out, errors, failed = [], [], []
    made: set[str] = set()
    asked = care
    copied: set[str] = set()

    def fail(text: str) -> None:
        errors.append(f"{cmd}: {text}\n")
        failed.append(text)

    def may_replace(target: str, shown: str) -> bool:
        if not world.exists(target):
            return True
        if care == "n":
            return False
        if has(opts, "u"):
            raise Unsupported(f"{cmd} -u onto a file that exists")
        if care == "i":
            errors.append(f"{cmd}: overwrite {quoted(shown)}? ")
            return answers.yes()
        return True

    def copy(src: str, name: str, target: str, shown: str) -> None:
        if not world.is_dir(src):
            if not may_replace(target, shown):
                return
            if world.is_dir(target):
                fail(f"cannot overwrite directory {quoted(shown)} with non-directory")
            else:
                if has(opts, "v"):
                    out.append(f"{quoted(name)} -> {quoted(shown)}\n")
                write(src, target, shown)
            return
        if world.is_file(target):
            fail(f"cannot overwrite non-directory {quoted(shown)} with directory {quoted(name)}")
            return
        if not world.is_dir(target):
            if not world.is_dir(posixpath.dirname(target)):
                world.wrote(target)
                fail(f"cannot create directory {quoted(shown)}: {MISSING}")
                return
            world.mkdir(target)
            if has(opts, "v"):
                out.append(f"{quoted(name)} -> {quoted(shown)}\n")
        for p in children(world, src):
            base = posixpath.basename(p)
            copy(p, f"{name.rstrip('/')}/{base}", world.norm(base, target), f"{shown.rstrip('/')}/{base}")

    def write(src: str, target: str, shown: str) -> None:
        why = "Not a directory" if shown.endswith("/") or world.is_file(posixpath.dirname(target)) else \
            None if world.is_dir(posixpath.dirname(target)) else MISSING
        if why:
            world.wrote(target)
            fail(f"cannot create regular file {quoted(shown)}: {why}")
        else:
            world.write(target, world.read(src))

    def rename(src: str, name: str, target: str, shown: str) -> None:
        is_folder = world.is_dir(src)
        parent = posixpath.dirname(target)
        why = ("Not a directory" if world.is_file(parent) or shown.endswith("/") and not is_folder else
               MISSING if not world.is_dir(parent) else
               "Directory not empty" if is_folder and world.is_dir(target) and world.listdir(target) else None)
        if why:
            return fail(f"cannot move {quoted(name)} to {quoted(shown)}: {why}")
        for p in world.walk(src):  # a move reads nothing
            new = target + p[len(src):]
            if world.is_dir(p):
                world.mkdir(new)
            else:
                world.write(new, world.files[p])
        world.remove(src)
        if has(opts, "v"):
            out.append(f"renamed {quoted(name)} -> {quoted(shown)}\n")
        return None

    for s in sources:
        src = world.norm(s, sh.cwd)
        base = posixpath.basename(src)
        shown = f"{dest.rstrip('/')}/{posixpath.basename(s.rstrip('/')) or s}" if inside else dest
        target = world.norm(base, folder) if inside else folder
        world.wrote(target)
        if not world.exists(src) or src == NOWHERE:
            fail(f"cannot stat {quoted(s)}: {MISSING}")
        elif s.endswith("/") and not world.is_dir(src):
            fail(f"cannot stat {quoted(s)}: Not a directory")
        elif world.is_dir(src) and not recursive:
            fail(f"-r not specified; omitting directory {quoted(s)}")
        elif src in copied and not move:
            errors.append(f"cp: warning: source {'directory' if world.is_dir(src) else 'file'} {quoted(s)} specified more than once\n")
        elif src == target and care != "n":
            fail(f"{quoted(s)} and {quoted(shown)} are the same file")
        elif (move or not world.is_dir(src)) and not may_replace(target, shown):
            pass
        elif world.is_dir(src) and world.is_file(target):
            fail(f"cannot overwrite non-directory {quoted(shown)} with directory {quoted(s)}")
        elif not world.is_dir(src) and world.is_dir(target):
            fail(f"cannot overwrite directory {quoted(shown)} with non-directory")
        elif target in made and not world.is_dir(src):
            fail(f"will not overwrite just-created {quoted(shown)} with {quoted(s)}")
        elif world.is_dir(src) and f"{target}/".startswith(f"{src.rstrip('/')}/"):
            if not move:  # GNU cp copies a part, which depends on the file system's order, and then fails
                raise Unsupported("cp of a directory into itself")
            fail(f"cannot move {quoted(s)} to a subdirectory of itself, {quoted(shown)}")
        elif move and src in SYSTEM:
            fail(f"cannot move {quoted(s)} to {quoted(shown)}: Permission denied")
        else:
            if care == "i":  # the question has been answered
                care = "f" if not world.is_dir(src) else care
            (rename if move else copy)(src, s, target, shown)
            care = asked
            made.add(target)
            copied.add(src)
    return Output("".join(out), "".join(errors), 1 if failed else 0)


@command("cp")
def cp(sh: Shell, argv: list[str], stdin: str) -> Output:
    return _copy_or_move(sh, argv, stdin, move=False)


@command("mv")
def mv(sh: Shell, argv: list[str], stdin: str) -> Output:
    return _copy_or_move(sh, argv, stdin, move=True)


# ------------------------------------------------------------------------------------ realpath, readlink


@command("realpath", "readlink")
def realpath(sh: Shell, argv: list[str], stdin: str) -> Output:
    """There are no links: a path is its own target, and `readlink` without an option finds none."""
    cmd = argv[0]
    opts, args = options(cmd, argv[1:], "efmsLPqnz", "", {"canonicalize": "f", "canonicalize-existing": "e",
                                                         "canonicalize-missing": "m", "no-symlinks": "s", "strip": "s",
                                                         "quiet": "q", "no-newline": "n", "relative-to=": "relative-to"})
    if has(opts, "z"):
        raise Unsupported(f"{cmd} -z")
    if not args:
        return Output("", f"{cmd}: missing operand\nTry '{cmd} --help' for more information.\n", 1)
    if cmd == "readlink" and not has(opts, "e", "f", "m"):
        return Output(status=1)
    out, errors, status = [], [], 0
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        needed = path if has(opts, "e") else posixpath.dirname(path)
        if path == NOWHERE or not has(opts, "m") and not sh.world.exists(needed):
            status = 1
            if cmd == "realpath" and not has(opts, "q"):
                errors.append(f"realpath: {a or quoted(a)}: {MISSING}\n")
            continue
        base = value(opts, "relative-to")
        out.append((posixpath.relpath(path, sh.world.norm(base, sh.cwd)) if base is not None else path) + "\n")
    text = "".join(out)
    return Output(text.rstrip("\n") if has(opts, "n") and len(out) == 1 else text, "".join(errors), status)
