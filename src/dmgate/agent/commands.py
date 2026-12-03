"""The simulated shell's programs: how a command is registered and its options read, and the small ones
(echo, printf, xargs, test, date, which). The others have their own files: filters.py (cat, grep, sort),
sed.py, files.py (ls, cp, mv, rm), find.py, binary.py (file, xxd, diff), awk.py and jq.py.

Each command is `fn(shell, argv, stdin) -> Output` and follows GNU behaviour for the options it
accepts. An option it does not know raises `Unsupported`, which the shell counts and reports as an
error, so a gap in the simulator is visible rather than silently wrong. Files live in the world's
virtual filesystem; writes go through `World.write`, so an edit of a state file is tracked
whatever command makes it (`sed -i`, `tee`, `mv`, `cp`).
"""

from __future__ import annotations

import fnmatch
import json
import posixpath
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import NOWHERE, Output, ToolError

Cmd = Callable[[Shell, list[str], str], Output]
COMMANDS: dict[str, Cmd] = {}
INTERPRETERS = frozenset(("python", "python3", "python3.11", "perl", "ruby", "node", "php"))  # none is installed
SHELL_ONLY = frozenset(("[[", "type", "command", "wait", "jobs", "disown", "history", "hd"))  # no program of that name


def installed() -> frozenset[str]:
    """The programs in /usr/bin: the ones that run here, and no others."""
    return frozenset(COMMANDS) - INTERPRETERS - SHELL_ONLY | {"bash", "sh", "true", "false"}


def command(*names: str):
    def register(fn: Cmd) -> Cmd:
        for n in names:
            COMMANDS[n] = fn
        return fn
    return register


def options(cmd: str, argv: list[str], flags: str = "", valued: str = "", longs: dict[str, str] | None = None,
            *, stop_at_first_arg: bool = False) -> tuple[list[tuple[str, str]], list[str]]:
    """GNU-style options: combined short flags (-la), short options with values (-n 5, -n5), long
    options (--lines=5, --lines 5). `longs` maps a long name to a short letter or to itself; a name
    ending in "=" takes a value (a name listed both ways takes one only after "="). An option not
    listed raises Unsupported."""
    longs = longs or {}
    opts: list[tuple[str, str]] = []
    args: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            args += argv[i + 1:]
            break
        if a.startswith("--") and len(a) > 2:
            name, eq, value = a[2:].partition("=")
            if name + "=" in longs and (eq or name not in longs):
                key = longs[name + "="]
                if not eq:
                    i += 1
                    if i >= len(argv):
                        raise ToolError(f"option '--{name}' requires an argument")
                    value = argv[i]
                opts.append((key, value))
            elif name in longs:
                opts.append((longs[name], ""))
            else:
                raise Unsupported(f"{cmd} --{name}")
        elif a.startswith("-") and len(a) > 1 and not (a[1:].isdigit() and "#" in flags):
            j = 1
            while j < len(a):
                c = a[j]
                if c in valued:
                    value = a[j + 1:]
                    if not value:
                        i += 1
                        if i >= len(argv):
                            raise ToolError(f"option requires an argument -- '{c}'")
                        value = argv[i]
                    opts.append((c, value))
                    break
                if c in flags:
                    opts.append((c, ""))
                    j += 1
                    continue
                raise Unsupported(f"{cmd} -{c}")
        elif a.startswith("-") and a[1:].isdigit() and "#" in flags:
            opts.append(("#", a[1:]))
        else:
            args.append(a)
            if stop_at_first_arg:
                args += argv[i + 1:]
                break
        i += 1
    return opts, args


def has(opts: list[tuple[str, str]], *keys: str) -> bool:
    return any(k in keys for k, _ in opts)


def value(opts: list[tuple[str, str]], key: str, default: str | None = None) -> str | None:
    found = [v for k, v in opts if k == key]
    return found[-1] if found else default


def inputs(sh: Shell, files: list[str], stdin: str, cmd: str) -> tuple[list[tuple[str, str]], str]:
    """(name, text) for each file argument (or stdin), and the error text for missing ones."""
    if not files:
        return [("-", stdin)], ""
    found, errors = [], []
    for f in files:
        if f == "-":
            found.append(("-", stdin))
            continue
        path = sh.world.norm(f, sh.cwd)
        try:
            found.append((f, sh.world.read(path)))
        except ToolError as error:
            errors.append(f"{cmd}: {f}: {str(error).split(': ', 1)[-1]}\n")
    return found, "".join(errors)


def lines_of(text: str) -> list[str]:
    return text.split("\n")[:-1] if text.endswith("\n") else (text.split("\n") if text else [])


def join_lines(lines: list[str]) -> str:
    return "".join(l + "\n" for l in lines)


def as_lines(text: str) -> list[str]:
    """The lines with their ends; the last one may have none."""
    return re.findall(r"[^\n]*\n|[^\n]+", text)


# -------------------------------------------------------------------------------- output


@command("echo")
def echo(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    newline, escapes = True, False
    while args and re.fullmatch(r"-[neE]+", args[0]):
        newline = newline and "n" not in args[0]
        escapes = "e" in args[0] or (escapes and "E" not in args[0])
        args = args[1:]
    text = " ".join(args)
    if escapes:
        text = _escapes(text)
    return Output(text + ("\n" if newline else ""))


def _escapes(text: str) -> str:
    return (text.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\").replace("\\e", "\x1b")
            .replace("\\a", "").replace("\\r", "\r"))


@command("printf")
def printf(sh: Shell, argv: list[str], stdin: str) -> Output:
    if len(argv) < 2:
        return Output("", "printf: usage: printf format [arguments]\n", 2)
    fmt, args = argv[1], argv[2:]
    if fmt == "-v":
        raise Unsupported("printf -v")
    return Output(format_printf(fmt, args))


def format_printf(fmt: str, args: list[str]) -> str:
    spec = re.compile(r"%([-+ 0#]*)(\d*)(?:\.(\d+))?([sdifcxXobq%])")
    out = []
    while True:
        used = [0]

        def sub(m: re.Match) -> str:
            flags, width, prec, conv = m.groups()
            if conv == "%":
                return "%"
            arg = args[used[0]] if used[0] < len(args) else ""
            used[0] += 1
            if conv in "di":
                try:
                    val: Any = int(arg or 0)
                except ValueError:
                    val = 0
                pyconv = "d"
            elif conv == "f":
                try:
                    val = float(arg or 0)
                except ValueError:
                    val = 0.0
                pyconv = "f"
            elif conv in "xXo":
                val, pyconv = int(arg or 0), conv
            elif conv == "b":
                val, pyconv = _escapes(arg), "s"
            elif conv == "q":
                val, pyconv = arg, "s"
            else:
                val, pyconv = arg, "s"
            return ("%" + flags + width + (f".{prec}" if prec else "") + pyconv) % val

        out.append(_escapes(spec.sub(sub, fmt)))
        if used[0] == 0 or used[0] >= len(args):
            break
        args = args[used[0]:]
    return "".join(out)


# -------------------------------------------------------------------------------- xargs


@command("xargs")
def xargs(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, rest = options("xargs", argv[1:], "rt0p", "nILPd", {"no-run-if-empty": "r", "max-args=": "n",
                                                               "replace=": "I", "max-procs=": "P",
                                                               "null": "0", "verbose": "t", "delimiter=": "d"},
                         stop_at_first_arg=True)
    command_argv = rest or ["echo"]
    if has(opts, "0"):
        items = [x for x in stdin.split("\0") if x]
    elif value(opts, "d") is not None:
        items = [x for x in stdin.split(_escapes(value(opts, "d"))) if x]
    elif value(opts, "I") is not None or value(opts, "L") is not None:
        items = [l for l in lines_of(stdin) if l.strip()]
    else:
        import shlex

        try:
            items = shlex.split(stdin)
        except ValueError as error:
            return Output("", f"xargs: {error}\n", 1)
    replace = value(opts, "I")
    if not items and (has(opts, "r") or replace is not None):
        return Output()
    batches: list[list[str]]
    if replace is not None:
        batches = [[a.replace(replace, item) for a in command_argv] for item in items]
    else:
        n = int(value(opts, "n") or value(opts, "L") or 0)
        groups = [items[k:k + n] for k in range(0, len(items), n)] if n else [items]
        batches = [command_argv + g for g in groups] if items else [command_argv]
    stdout, stderr, status = [], [], 0
    for b in batches:
        if has(opts, "t"):
            stderr.append(" ".join(b) + "\n")
        out = sh.run_argv(b, "")
        stdout.append(out.stdout)
        stderr.append(out.stderr)
        if out.status != 0:
            status = 123 if out.status < 125 else out.status
    return Output("".join(stdout), "".join(stderr), status)


# -------------------------------------------------------------------------------- names, users, the machine


@command("basename")
def basename(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("basename", argv[1:], "az", "s", {"multiple": "a", "suffix=": "s"}, stop_at_first_arg=True)
    several = has(opts, "a", "s")
    if not args or len(args) > 2 and not several:
        why = f"extra operand ‘{args[2]}’" if args else "missing operand"
        return Output("", f"basename: {why}\nTry 'basename --help' for more information.\n", 1)
    suffix = value(opts, "s", "") if several else args[1] if len(args) > 1 else ""
    names = []
    for a in args if several else args[:1]:
        name = posixpath.basename(a.rstrip("/")) or a[:1]
        names.append(name.removesuffix(suffix) if suffix and name != suffix else name)
    end = "\0" if has(opts, "z") else "\n"
    return Output("".join(n + end for n in names))


@command("dirname")
def dirname(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("dirname", argv[1:], "z", "", {"zero": "z"})
    if not args:
        return Output("", "dirname: missing operand\nTry 'dirname --help' for more information.\n", 1)
    end = "\0" if has(opts, "z") else "\n"
    return Output("".join((posixpath.dirname(a.rstrip("/")).rstrip("/") or ("/" if a.startswith("/") else ".")) + end for a in args))


@command("pwd")
def pwd(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output(sh.cwd + "\n")


@command("whoami", "logname")
def whoami(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output(sh.world.user + "\n")


@command("id")
def id_(sh: Shell, argv: list[str], stdin: str) -> Output:
    u = sh.world.user
    if "-un" in argv or ("-u" in argv and "-n" in argv):
        return Output(u + "\n")
    if "-u" in argv:
        return Output("1000\n")
    return Output(f"uid=1000({u}) gid=1000({u}) groups=1000({u})\n")


@command("hostname")
def hostname(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output(sh.world.hostname + "\n")


@command("uname")
def uname(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, _ = options("uname", argv[1:], "asnrvmpio", longs={"all": "a"})
    facts = {"s": "Linux", "n": sh.world.hostname, "r": "6.8.0-45-generic", "v": "#45-Ubuntu SMP", "m": "x86_64", "p": "x86_64",
             "i": "x86_64", "o": "GNU/Linux"}
    if has(opts, "a"):
        return Output(" ".join(facts[k] for k in "snrvmo") + "\n")
    return Output(" ".join(v for k, v in facts.items() if has(opts, k) or (k == "s" and not opts)) + "\n")


DATE_PARTS = {"F": "%Y-%m-%d", "T": "%H:%M:%S", "R": "%H:%M", "D": "%m/%d/%y", "x": "%m/%d/%y", "X": "%H:%M:%S", "c": "%a %b %e %H:%M:%S %Y", "h": "%b",
              "r": "%I:%M:%S %p"}


def date_text(now: datetime, fmt: str) -> str:
    """The time formats of `date`, `ls`, `find` and `git`: what Python's do not share, or not on every
    system, is written out here."""
    def part(m: re.Match) -> str:
        flag, c = m[1], m[2]
        if c in DATE_PARTS:
            return date_text(now, DATE_PARTS[c])
        special = {"%": "%", "n": "\n", "t": "\t", "s": str(int(now.timestamp())), "N": "000000000", "z": "+0000", "Z": "UTC",
                   "e": f"{now.day:2d}", "k": f"{now.hour:2d}", "l": f"{now.hour % 12 or 12:2d}", "P": "am" if now.hour < 12 else "pm"}
        if c not in special and c not in "YymdHIMSjabABupUWVG":
            raise Unsupported(f"the time format %{flag}{c}")
        text = special.get(c) or now.strftime(f"%{c}")
        return (text.lstrip("0 ") or "0") if flag else text

    return re.sub(r"%(-?)(.)", part, fmt, flags=re.S)


@command("date")
def date(sh: Shell, argv: list[str], stdin: str) -> Output:
    longs = {"utc": "u", "universal": "u", "iso-8601": "I", "iso-8601=": "I", "rfc-3339=": "3", "rfc-email": "R"}
    iso = {"": "%F", "date": "%F", "hours": "%FT%H+00:00", "minutes": "%FT%R+00:00", "seconds": "%FT%T+00:00"}
    rfc = {"date": "%F", "seconds": "%F %T+00:00"}
    fmt = "%a %b %e %T %Z %Y"
    opts, args = options("date", ["--iso-8601=" + a[2:] if re.match("-I.", a) else a for a in argv[1:]], "uIR", longs=longs)
    for o, v in opts:
        if o == "R":
            fmt = "%a, %d %b %Y %T %z"
        elif o in "I3":
            formats = iso if o == "I" else rfc
            if v not in formats:
                raise Unsupported(f"date {v}")
            fmt = formats[v]
    for a in args:
        if not a.startswith("+"):
            return Output("", f"date: invalid date '{a}'\n", 1)
        fmt = a[1:]
    return Output(date_text(sh.world.now(), fmt) + "\n")


@command("env", "printenv")
def env(sh: Shell, argv: list[str], stdin: str) -> Output:
    saved, args = dict(sh.vars), argv[1:]
    try:
        if argv[0] == "env":
            opts, args = options("env", args, "i", "u", {"ignore-environment": "i", "unset=": "u"}, stop_at_first_arg=True)
            for o, v in opts:
                if o == "i":
                    sh.vars = {"PATH": sh.vars.get("PATH", "")}
                else:
                    sh.vars.pop(v, None)
            while args and "=" in args[0]:
                k, _, v = args.pop(0).partition("=")
                sh.vars[k] = v
            if args:
                return sh.run_argv(args, stdin)
        elif args:
            return Output("".join(sh.vars[a] + "\n" for a in args if a in sh.vars), "", 0 if all(a in sh.vars for a in args) else 1)
        names = [k for k in sh.vars if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)]
        return Output("".join(f"{k}={sh.vars[k]}\n" for k in sorted(names)))
    finally:
        sh.vars = saved


@command("which")
def which(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, names = options("which", argv[1:], "as")
    found = [sh.programs(n) for n in names]
    shown = [p for paths in found for p in (paths if has(opts, "a") else paths[:1])]
    return Output("" if has(opts, "s") else join_lines(shown), "", 0 if names and all(found) else 1)


KEYWORDS = ("if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac", "in", "function", "time",
            "select", "coproc", "{", "}", "!", "[[", "]]")


@command("command")
def command_(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("command", argv[1:], "pvV", stop_at_first_arg=True)
    if not has(opts, "v", "V"):
        return sh.run_argv(args, stdin) if args else Output()
    out, errors, found = [], [], False
    for n in args:
        kind, where = sh.kind_of(n)
        found = found or bool(kind)
        if has(opts, "V"):
            (out if kind else errors).append(_type_line(n, kind, where) if kind else f"bash: command: {n}: not found\n")
        elif kind:
            out.append(f"{where if kind == 'file' else n}\n")
    return Output("".join(out), "".join(errors), 0 if found else 1)


def _type_line(name: str, kind: str, where: str) -> str:
    what = {"file": f"{name} is {where}", "builtin": f"{name} is a shell builtin", "keyword": f"{name} is a shell keyword"}
    return what[kind] + "\n"


@command("type")
def type_(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, names = options("type", argv[1:], "aftpP")
    out, errors, status = [], [], 0
    for n in names:
        kind, where = sh.kind_of(n)
        programs = sh.programs(n)
        if has(opts, "P"):
            kind, where = ("file", programs[0]) if programs else ("", "")
        if not kind:
            status = 1
            if not has(opts, "t", "p", "P"):
                errors.append(f"bash: type: {n}: not found\n")
        elif has(opts, "t"):
            out.append(f"{kind}\n")
        elif has(opts, "p", "P"):
            out.append(f"{where}\n" if kind == "file" else "")
        else:
            out.append(_type_line(n, kind, where))
            if has(opts, "a"):
                out += [_type_line(n, "file", p) for p in (programs[1:] if kind == "file" else programs)]
    return Output("".join(out), "".join(errors), status)


@command("sleep", "clear", "sync", "wait", "jobs", "disown", "history")
def noop(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output()


@command("timeout", "nice", "nohup", "time", "stdbuf", "unbuffer")
def wrapper(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    while args and args[0].startswith("-"):
        args = args[2:] if args[0] in ("-n", "-s", "-k", "-o", "-e", "-i") else args[1:]
    if argv[0] == "timeout" and args:
        args = args[1:]  # the duration
    if not args:
        return Output()
    return sh.run_argv(args, stdin)


@command("column")
def column(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("column", argv[1:], "t", "s", {"table": "t", "separator=": "s"})
    found, errors = inputs(sh, files, stdin, "column")
    rows = [(l.split(value(opts, "s")) if value(opts, "s") else l.split()) for _, t in found for l in lines_of(t)]
    if not has(opts, "t"):
        return Output("".join(" ".join(r) + "\n" for r in rows), errors)
    widths = [max(len(r[i]) for r in rows if i < len(r)) for i in range(max((len(r) for r in rows), default=0))]
    return Output("".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip() + "\n" for r in rows), errors)


# -------------------------------------------------------------------------------- test


def _test(args: list[str], sh: Shell) -> bool:
    if not args:
        return False
    if args[0] == "!":
        return not _test(args[1:], sh)
    for op in ("-o", "||"):
        if op in args:
            k = args.index(op)
            return _test(args[:k], sh) or _test(args[k + 1:], sh)
    for op in ("-a", "&&"):
        if op in args:
            k = args.index(op)
            return _test(args[:k], sh) and _test(args[k + 1:], sh)
    if len(args) == 1:
        return args[0] != ""
    if len(args) == 2:
        op, a = args
        path = sh.world.norm(a, sh.cwd)
        if a.endswith("/") and not sh.world.is_dir(path):
            path = NOWHERE
        tests = {"-n": lambda: a != "", "-z": lambda: a == "", "-e": lambda: sh.world.exists(path),
                 "-f": lambda: sh.world.is_file(path), "-d": lambda: sh.world.is_dir(path),
                 "-s": lambda: bool(sh.world.files.get(path)) or sh.world.is_dir(path), "-r": lambda: sh.world.exists(path),
                 "-w": lambda: sh.world.exists(path), "-x": lambda: files.executable(sh.world, path),
                 "-L": lambda: False, "-h": lambda: False}
        if op in tests:
            return tests[op]()
        raise Unsupported(f"test {op}")
    if len(args) == 3:
        a, op, b = args
        if op in ("=", "=="):
            return fnmatch.fnmatchcase(a, b) if sh is not None and op == "==" else a == b
        if op == "!=":
            return a != b
        if op == "=~":
            return re.search(b, a) is not None
        if op in ("-eq", "-ne", "-lt", "-le", "-gt", "-ge"):
            try:
                x, y = int(a), int(b)
            except ValueError as error:
                raise ToolError(f"{a if not a.lstrip('-').isdigit() else b}: integer expression expected") from error
            return {"-eq": x == y, "-ne": x != y, "-lt": x < y, "-le": x <= y, "-gt": x > y, "-ge": x >= y}[op]
        if op in ("<", ">"):
            return a < b if op == "<" else a > b
    raise Unsupported("test with this expression")


@command("test", "[", "[[")
def test(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    if argv[0] == "[":
        if not args or args[-1] != "]":
            return Output("", "bash: [: missing `]'\n", 2)
        args = args[:-1]
    if argv[0] == "[[":
        if not args or args[-1] != "]]":
            return Output("", "bash: syntax error in conditional expression\n", 2)
        args = args[:-1]
    try:
        return Output(status=0 if _test(args, sh) else 1)
    except ToolError as error:
        return Output("", f"bash: {argv[0]}: {error}\n", 2)


# -------------------------------------------------------------------------------- awk and jq

from dmgate.agent import awk as _awk  # noqa: E402
from dmgate.agent import jq as _jq  # noqa: E402


@command("awk", "gawk", "mawk")
def awk(sh: Shell, argv: list[str], stdin: str) -> Output:
    return _awk.run(sh, argv, stdin)


@command("jq")
def jq(sh: Shell, argv: list[str], stdin: str) -> Output:
    return _jq.run(sh, argv, stdin)


@command(*sorted(INTERPRETERS))
def interpreter(sh: Shell, argv: list[str], stdin: str) -> Output:
    """Interpreters would run arbitrary code for real, so this world has none (DESIGN §12, M6)."""
    sh.world.unsupported(argv[0])
    return Output("", f"bash: {argv[0]}: command not found\n", 127)


from dmgate.agent import binary, files, filters, find, sed  # noqa: E402, F401 - they register their commands
