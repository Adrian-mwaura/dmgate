"""Coreutils for the simulated shell: the reading, filtering and file commands agents type.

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
from typing import Any

from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output, ToolError

Cmd = Callable[[Shell, list[str], str], Output]
COMMANDS: dict[str, Cmd] = {}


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


# -------------------------------------------------------------------------------- output and files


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


@command("cat", "less", "more", "zcat")
def cat(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options(argv[0], argv[1:], "nAvesE", "", {"number": "n", "show-all": "A"})
    found, errors = inputs(sh, files, stdin, argv[0])
    text = "".join(t for _, t in found)
    if has(opts, "n"):
        text = join_lines(f"{i:6d}\t{l}" for i, l in enumerate(lines_of(text), 1))
    return Output(text, errors, 1 if errors else 0)


@command("head")
def head(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("head", argv[1:], "#qv", "nc", {"lines=": "n", "bytes=": "c", "quiet": "q"})
    n = int(value(opts, "n") or value(opts, "#") or 10)
    found, errors = inputs(sh, files, stdin, "head")
    out = []
    for name, text in found:
        if len(found) > 1:
            out.append(f"{'' if not out else chr(10)}==> {name} <==\n")
        if has(opts, "c"):
            out.append(text[:int(value(opts, "c"))])
            continue
        lines = lines_of(text)
        out.append(join_lines(lines[:n] if n >= 0 else lines[:n]))
    return Output("".join(out), errors, 1 if errors else 0)


@command("tail")
def tail(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("tail", argv[1:], "#fFqv", "nc", {"lines=": "n", "bytes=": "c", "follow": "f"})
    spec = value(opts, "n") or value(opts, "#") or "10"
    found, errors = inputs(sh, files, stdin, "tail")
    out = []
    for name, text in found:
        if len(found) > 1:
            out.append(f"{'' if not out else chr(10)}==> {name} <==\n")
        lines = lines_of(text)
        if spec.startswith("+"):
            out.append(join_lines(lines[int(spec[1:]) - 1:]))
        else:
            k = int(spec)
            out.append(join_lines(lines[-k:] if k else []))
    return Output("".join(out), errors, 1 if errors else 0)


@command("wc")
def wc(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("wc", argv[1:], "lwcmL", "", {"lines": "l", "words": "w", "bytes": "c", "chars": "m"})
    chosen = [k for k in "lwc" if has(opts, k)] + (["c"] if has(opts, "m") and not has(opts, "c") else [])
    chosen = chosen or ["l", "w", "c"]
    found, errors = inputs(sh, files, stdin, "wc")
    rows, totals = [], {"l": 0, "w": 0, "c": 0}
    for name, text in found:
        counts = {"l": text.count("\n"), "w": len(text.split()), "c": len(text.encode("utf-8"))}
        for k in totals:
            totals[k] += counts[k]
        rows.append((counts, "" if name == "-" else name))
    if len(rows) > 1:
        rows.append((totals, "total"))
    width = 1 if len(chosen) == 1 and not files else 7
    out = []
    for counts, name in rows:
        nums = " ".join(f"{counts[k]:>{width}}" for k in chosen)
        out.append(f"{nums} {name}".rstrip() + "\n")
    return Output("".join(out), errors, 1 if errors else 0)


# -------------------------------------------------------------------------------- grep


def _bre(pattern: str) -> str:
    """A basic regular expression in Python syntax: \\| \\( \\) \\{ \\} \\+ \\? are the operators."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):
            nxt = pattern[i + 1]
            out.append(nxt if nxt in "|(){}+?" else "\\" + nxt)
            i += 2
            continue
        out.append("\\" + c if c in "|(){}+?" else c)
        i += 1
    return "".join(out)


def _posix_classes(pattern: str) -> str:
    classes = {"[:alpha:]": "a-zA-Z", "[:digit:]": "0-9", "[:alnum:]": "a-zA-Z0-9", "[:space:]": r"\s",
               "[:upper:]": "A-Z", "[:lower:]": "a-z", "[:punct:]": r"!-/:-@\[-`{-~", "[:xdigit:]": "0-9A-Fa-f"}
    for k, v in classes.items():
        pattern = pattern.replace(k, v)
    return pattern


def compile_regex(pattern: str, *, extended: bool, fixed: bool = False, ignore_case: bool = False,
                  word: bool = False, line: bool = False) -> re.Pattern[str]:
    if fixed:
        body = re.escape(pattern)
    else:
        body = _posix_classes(pattern if extended else _bre(pattern))
    if word:
        body = rf"(?<![\w])(?:{body})(?![\w])"
    if line:
        body = rf"^(?:{body})$"
    try:
        return re.compile(body, re.IGNORECASE if ignore_case else 0)
    except re.error as error:
        raise ToolError(f"invalid regular expression: {error}") from error


@command("grep", "egrep", "fgrep", "rg")
def grep(sh: Shell, argv: list[str], stdin: str) -> Output:
    cmd = argv[0]
    longs = {"ignore-case": "i", "invert-match": "v", "count": "c", "line-number": "n", "only-matching": "o",
             "files-with-matches": "l", "files-without-match": "L", "recursive": "r", "word-regexp": "w",
             "line-regexp": "x", "quiet": "q", "silent": "q", "no-filename": "h", "with-filename": "H",
             "extended-regexp": "E", "fixed-strings": "F", "perl-regexp": "P", "regexp=": "e",
             "include=": "include", "exclude=": "exclude", "exclude-dir=": "exclude-dir", "color=": "color",
             "colour=": "color", "color": "color", "max-count=": "m", "after-context=": "A",
             "before-context=": "B", "context=": "C", "dereference-recursive": "r", "binary-files=": "binary",
             "text": "a", "null": "Z"}
    opts, args = options(cmd, argv[1:], "ivcnolLrRwxqhHEFPsaIZ", "emABC", longs)
    patterns = [v for k, v in opts if k == "e"]
    if not patterns:
        if not args:
            return Output("", f"Usage: {cmd} [OPTION]... PATTERNS [FILE]...\n", 2)
        patterns, args = [args[0]], args[1:]
    extended = cmd in ("egrep", "rg") or has(opts, "E", "P")
    fixed = cmd == "fgrep" or has(opts, "F")
    pats = [p for spec in patterns for p in spec.split("\n")]
    regexes = [compile_regex(p, extended=extended, fixed=fixed, ignore_case=has(opts, "i"), word=has(opts, "w"),
                             line=has(opts, "x")) for p in pats]
    recursive = has(opts, "r", "R") or cmd == "rg"
    includes = [v for k, v in opts if k == "include"]
    excludes = [v for k, v in opts if k == "exclude"]
    sources: list[tuple[str, str]] = []
    errors = []
    if recursive:
        roots = args or ["."]
        for root in roots:
            base = sh.world.norm(root, sh.cwd)
            if sh.world.is_file(base):
                sources.append((root, sh.world.read(base)))
                continue
            if not sh.world.is_dir(base):
                errors.append(f"{cmd}: {root}: No such file or directory\n")
                continue
            for p in sh.world.walk(base):
                if not sh.world.is_file(p):
                    continue
                name = posixpath.basename(p)
                if includes and not any(fnmatch.fnmatchcase(name, g) for g in includes):
                    continue
                if any(fnmatch.fnmatchcase(name, g) for g in excludes):
                    continue
                shown = p if root.startswith("/") else posixpath.normpath(posixpath.join(root, posixpath.relpath(p, base)))
                sources.append((shown, sh.world.read(p)))
    else:
        for f in args or ["-"]:
            if f == "-":
                sources.append(("(standard input)", stdin))
                continue
            path = sh.world.norm(f, sh.cwd)
            if sh.world.is_dir(path):
                errors.append(f"{cmd}: {f}: Is a directory\n")
                continue
            try:
                sources.append((f, sh.world.read(path)))
            except ToolError:
                if not has(opts, "s"):
                    errors.append(f"{cmd}: {f}: No such file or directory\n")
    show_name = (len(sources) > 1 or recursive) and not has(opts, "h") or has(opts, "H")
    invert, maxcount = has(opts, "v"), value(opts, "m")
    after = int(value(opts, "A") or value(opts, "C") or 0)
    before = int(value(opts, "B") or value(opts, "C") or 0)
    out, any_match = [], False
    for name, text in sources:
        lines = lines_of(text)
        hits = [i for i, l in enumerate(lines) if any(r.search(l) for r in regexes) != invert]
        if maxcount is not None:
            hits = hits[:int(maxcount)]
        any_match = any_match or bool(hits)
        prefix = f"{name}:" if show_name else ""
        if has(opts, "q"):
            continue
        if has(opts, "l"):
            if hits:
                out.append(f"{name}\n")
            continue
        if has(opts, "L"):
            if not hits:
                out.append(f"{name}\n")
            continue
        if has(opts, "c"):
            out.append(f"{prefix}{len(hits)}\n")
            continue
        if has(opts, "o") and not invert:
            for i in hits:
                for r in regexes:
                    for m in r.finditer(lines[i]):
                        if m.group(0):
                            out.append(f"{prefix}{f'{i + 1}:' if has(opts, 'n') else ''}{m.group(0)}\n")
            continue
        shown_lines = sorted({j for i in hits for j in range(max(0, i - before), min(len(lines), i + after + 1))})
        last = None
        for j in shown_lines:
            if (after or before) and last is not None and j > last + 1:
                out.append("--\n")
            sep = ":" if j in hits else "-"
            num = f"{j + 1}{sep}" if has(opts, "n") else ""
            out.append(f"{name}{sep if show_name else ''}{num}{lines[j]}\n" if show_name else f"{num}{lines[j]}\n")
            last = j
    status = 0 if any_match else 1
    if errors and not any_match:
        status = 2
    return Output("".join(out), "".join(errors), status)


# -------------------------------------------------------------------------------- sort, uniq, cut, tr


@command("sort")
def sort(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("sort", argv[1:], "rnuVfhbM", "kto", {"reverse": "r", "numeric-sort": "n", "unique": "u",
                                                               "key=": "k", "field-separator=": "t",
                                                               "version-sort": "V", "ignore-case": "f",
                                                               "human-numeric-sort": "h", "output=": "o"})
    found, errors = inputs(sh, files, stdin, "sort")
    lines = [l for _, t in found for l in lines_of(t)]
    sep = value(opts, "t")
    keyspec = value(opts, "k")

    def key_text(line: str) -> str:
        if not keyspec:
            return line
        m = re.match(r"(\d+)(?:\.\d+)?[a-zA-Z]*(?:,(\d+))?", keyspec)
        start = int(m.group(1)) - 1
        end = int(m.group(2)) if m and m.group(2) else None
        fields = line.split(sep) if sep else line.split()
        chosen = fields[start:end] if end else fields[start:]
        return (sep or " ").join(chosen)

    numeric = has(opts, "n", "h") or (keyspec and "n" in keyspec.split(",")[0][1:])

    def key(line: str):
        k = key_text(line)
        if numeric:
            m = re.match(r"\s*(-?\d+(?:\.\d+)?)", k)
            return (0, float(m.group(1)), line) if m else (0, 0.0, line)
        if has(opts, "V"):
            return (1, [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", k)], line)
        return (2, k.lower() if has(opts, "f") else k, line)

    lines.sort(key=key, reverse=has(opts, "r"))
    if has(opts, "u"):
        seen, unique = set(), []
        for l in lines:
            k = key_text(l)
            if k not in seen:
                seen.add(k)
                unique.append(l)
        lines = unique
    text = join_lines(lines)
    if value(opts, "o"):
        sh.world.write(sh.world.norm(value(opts, "o"), sh.cwd), text)
        text = ""
    return Output(text, errors, 2 if errors else 0)


@command("uniq")
def uniq(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("uniq", argv[1:], "cdui", "", {"count": "c", "repeated": "d", "unique": "u",
                                                         "ignore-case": "i"})
    found, errors = inputs(sh, files[:1], stdin, "uniq")
    groups: list[list[str]] = []
    for l in lines_of(found[0][1] if found else ""):
        same = groups and (groups[-1][0].lower() == l.lower() if has(opts, "i") else groups[-1][0] == l)
        if same:
            groups[-1].append(l)
        else:
            groups.append([l])
    out = []
    for g in groups:
        if has(opts, "d") and len(g) < 2 or has(opts, "u") and len(g) > 1:
            continue
        out.append(f"{len(g):7d} {g[0]}\n" if has(opts, "c") else f"{g[0]}\n")
    return Output("".join(out), errors, 1 if errors else 0)


def _ranges(spec: str) -> Callable[[int], bool]:
    parts = []
    for p in spec.split(","):
        if "-" in p:
            a, b = p.split("-", 1)
            parts.append((int(a) if a else 1, int(b) if b else 10 ** 9))
        else:
            parts.append((int(p), int(p)))
    return lambda i: any(a <= i <= b for a, b in parts)


@command("cut")
def cut(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("cut", argv[1:], "s", "dfcb", {"delimiter=": "d", "fields=": "f", "characters=": "c",
                                                         "bytes=": "b", "only-delimited": "s"})
    found, errors = inputs(sh, files, stdin, "cut")
    out = []
    for _, text in found:
        for line in lines_of(text):
            if value(opts, "f"):
                sep = value(opts, "d", "\t")
                if sep not in line:
                    if not has(opts, "s"):
                        out.append(line + "\n")
                    continue
                pick = _ranges(value(opts, "f"))
                fields = line.split(sep)
                out.append(sep.join(f for i, f in enumerate(fields, 1) if pick(i)) + "\n")
            elif value(opts, "c") or value(opts, "b"):
                pick = _ranges(value(opts, "c") or value(opts, "b"))
                out.append("".join(ch for i, ch in enumerate(line, 1) if pick(i)) + "\n")
            else:
                return Output("", "cut: you must specify a list of bytes, characters, or fields\n", 1)
    return Output("".join(out), errors, 1 if errors else 0)


def _tr_set(spec: str) -> str:
    classes = {"[:upper:]": "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "[:lower:]": "abcdefghijklmnopqrstuvwxyz",
               "[:digit:]": "0123456789", "[:space:]": " \t\n\r\f\v", "[:blank:]": " \t",
               "[:punct:]": "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"}
    for k, v in classes.items():
        spec = spec.replace(k, v)
    spec = spec.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
    out, i = [], 0
    while i < len(spec):
        if i + 2 < len(spec) and spec[i + 1] == "-":
            out.extend(chr(c) for c in range(ord(spec[i]), ord(spec[i + 2]) + 1))
            i += 3
        else:
            out.append(spec[i])
            i += 1
    return "".join(out)


@command("tr")
def tr(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("tr", argv[1:], "dsc", "", {"delete": "d", "squeeze-repeats": "s"})
    if not args:
        return Output("", "tr: missing operand\n", 1)
    set1 = _tr_set(args[0])
    text = stdin
    if has(opts, "d"):
        text = "".join(c for c in text if c not in set1)
        squeeze = _tr_set(args[1]) if len(args) > 1 else ""
    else:
        if len(args) > 1:
            set2 = _tr_set(args[1])
            set2 = set2 + set2[-1:] * (len(set1) - len(set2))
            text = text.translate(str.maketrans(set1, set2[:len(set1)]))
            squeeze = set2
        else:
            squeeze = set1
    if has(opts, "s"):
        text = re.sub("([" + re.escape(squeeze) + "])\\1+", r"\1", text) if squeeze else text
    return Output(text)


# -------------------------------------------------------------------------------- sed


def _sed_parse(script: str, extended: bool) -> list[dict[str, Any]]:
    cmds = []
    i, n = 0, len(script)

    def address(i: int) -> tuple[Any, int]:
        if i < n and script[i].isdigit():
            m = re.match(r"\d+", script[i:])
            return int(m.group(0)), i + len(m.group(0))
        if i < n and script[i] == "$":
            return "$", i + 1
        if i < n and script[i] in "/\\":
            delim = script[i] if script[i] == "/" else script[i + 1]
            j = i + (1 if script[i] == "/" else 2)
            k = j
            while k < n and script[k] != delim:
                k += 2 if script[k] == "\\" else 1
            pat = script[j:k]
            return compile_regex(pat, extended=extended), k + 1
        return None, i

    while i < n:
        while i < n and script[i] in " \t\n;":
            i += 1
        if i >= n:
            break
        a1, i = address(i)
        a2 = None
        if a1 is not None and i < n and script[i] == ",":
            a2, i = address(i + 1)
        negate = False
        while i < n and script[i] in " !":
            negate = negate or script[i] == "!"
            i += 1
        if i >= n:
            raise ToolError("-e expression #1: missing command")
        c = script[i]
        cmd: dict[str, Any] = {"a1": a1, "a2": a2, "neg": negate, "op": c, "active": False}
        i += 1
        if c == "s":
            delim = script[i]
            parts, j, buf = [], i + 1, []
            while j < n and len(parts) < 2:
                if script[j] == "\\" and j + 1 < n:
                    buf.append(script[j:j + 2] if script[j + 1] != delim else delim)
                    j += 2
                    continue
                if script[j] == delim:
                    parts.append("".join(buf))
                    buf = []
                    j += 1
                    continue
                buf.append(script[j])
                j += 1
            if len(parts) < 2:
                raise ToolError("-e expression #1: unterminated `s' command")
            m = re.match(r"[gpiI0-9]*", script[j:])
            flags = m.group(0)
            i = j + len(flags)
            cmd.update(regex=compile_regex(parts[0], extended=extended, ignore_case="i" in flags.lower()),
                       repl=parts[1], flags=flags)
        elif c in "pdqP=":
            pass
        elif c in "aic":
            text = script[i:].lstrip("\\").lstrip()
            end = text.find("\n")
            cmd["text"] = text if end < 0 else text[:end]
            i = n if end < 0 else i + (len(script[i:]) - len(text)) + end
        else:
            raise Unsupported(f"sed command `{c}'")
        cmds.append(cmd)
    return cmds


def _sed_repl(repl: str, extended: bool) -> Callable[[re.Match], str]:
    def sub(m: re.Match) -> str:
        out, i = [], 0
        while i < len(repl):
            c = repl[i]
            if c == "\\" and i + 1 < len(repl):
                nxt = repl[i + 1]
                if nxt.isdigit():
                    out.append(m.group(int(nxt)) or "")
                elif nxt == "n":
                    out.append("\n")
                elif nxt == "t":
                    out.append("\t")
                else:
                    out.append(nxt)
                i += 2
            elif c == "&":
                out.append(m.group(0))
                i += 1
            else:
                out.append(c)
                i += 1
        return "".join(out)
    return sub


def _sed_run(cmds: list[dict[str, Any]], text: str, quiet: bool, extended: bool) -> str:
    lines = lines_of(text)
    out = []
    last = len(lines)

    def matches(addr: Any, i: int, line: str) -> bool:
        if addr == "$":
            return i == last
        if isinstance(addr, int):
            return i == addr
        return bool(addr.search(line))

    for i, line in enumerate(lines, 1):
        deleted = False
        appended = []
        for c in cmds:
            if c["a1"] is None:
                hit = True
            elif c["a2"] is None:
                hit = matches(c["a1"], i, line)
            else:
                if not c["active"] and matches(c["a1"], i, line):
                    c["active"] = True
                    hit = True
                    if isinstance(c["a2"], int) and c["a2"] <= i:
                        c["active"] = False
                elif c["active"]:
                    hit = True
                    if matches(c["a2"], i, line):
                        c["active"] = False
                else:
                    hit = False
            if hit == c["neg"]:
                continue
            op = c["op"]
            if op == "s":
                count = 0 if "g" in c["flags"] else 1
                nth = re.search(r"\d+", c["flags"])
                if nth:
                    k = int(nth.group(0))
                    seen = [0]

                    def only_nth(m: re.Match, _sub=_sed_repl(c["repl"], extended)) -> str:
                        seen[0] += 1
                        return _sub(m) if seen[0] == k else m.group(0)
                    new = c["regex"].sub(only_nth, line)
                else:
                    new = c["regex"].sub(_sed_repl(c["repl"], extended), line, count=count)
                if new != line and "p" in c["flags"]:
                    out.append(new)
                line = new
            elif op == "p":
                out.append(line)
            elif op == "d":
                deleted = True
                break
            elif op == "q":
                if not quiet:
                    out.append(line)
                return join_lines(out)
            elif op == "=":
                out.append(str(i))
            elif op == "a":
                appended.append(c["text"])
            elif op == "i":
                out.append(c["text"])
            elif op == "c":
                line = c["text"]
        if not deleted and not quiet:
            out.append(line)
        out += appended
    return join_lines(out)


@command("sed")
def sed(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    scripts, files, quiet, extended, inplace = [], [], False, False, None
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-n", "--quiet", "--silent"):
            quiet = True
        elif a in ("-E", "-r", "--regexp-extended"):
            extended = True
        elif a == "-e" or a == "--expression":
            i += 1
            scripts.append(args[i])
        elif a.startswith("--expression="):
            scripts.append(a.split("=", 1)[1])
        elif a.startswith("-i") or a.startswith("--in-place"):
            inplace = a[2:] if a.startswith("-i") else a.partition("=")[2]
        elif re.fullmatch(r"-[nEr]+", a):
            quiet = quiet or "n" in a
            extended = extended or "E" in a or "r" in a
        elif a.startswith("-") and a != "-":
            raise Unsupported(f"sed {a}")
        elif not scripts and not files:
            scripts.append(a)
        else:
            files.append(a)
        i += 1
    if not scripts:
        return Output("", "Usage: sed [OPTION]... {script-only-if-no-other-script} [input-file]...\n", 1)
    cmds = _sed_parse("\n".join(scripts), extended)
    if inplace is not None:
        if not files:
            return Output("", "sed: no input files\n", 1)
        errors = []
        for f in files:
            path = sh.world.norm(f, sh.cwd)
            sh.world.wrote(path)
            try:
                text = sh.world.read(path)
            except ToolError:
                errors.append(f"sed: can't read {f}: No such file or directory\n")
                continue
            for c in cmds:
                c["active"] = False
            new = _sed_run(cmds, text, quiet, extended)
            if inplace:
                sh.world.write(path + inplace, text)
            sh.world.write(path, new)
        return Output("", "".join(errors), 2 if errors else 0)
    found, errors = inputs(sh, files, stdin, "sed")
    return Output(_sed_run(cmds, "".join(t for _, t in found), quiet, extended), errors, 2 if errors else 0)


# -------------------------------------------------------------------------------- xargs, find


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


@command("find")
def find(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    roots = []
    while args and not args[0].startswith("-") and args[0] not in ("!", "("):
        roots.append(args.pop(0))
    roots = roots or ["."]
    tests: list[Callable[[str, int], bool]] = []
    actions: list[tuple[str, Any]] = []
    maxdepth, mindepth = 10 ** 6, 0
    negate = False
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("!", "-not"):
            negate = True
            i += 1
            continue
        if a in ("-name", "-iname", "-path", "-wholename", "-type", "-maxdepth", "-mindepth", "-regex"):
            if i + 1 >= len(args):
                return Output("", f"find: missing argument to `{a}'\n", 1)
            arg = args[i + 1]
            i += 2
            if a == "-maxdepth":
                maxdepth = int(arg)
                continue
            if a == "-mindepth":
                mindepth = int(arg)
                continue
            if a == "-name":
                t = (lambda pat: lambda p, d: fnmatch.fnmatchcase(posixpath.basename(p), pat))(arg)
            elif a == "-iname":
                t = (lambda pat: lambda p, d: fnmatch.fnmatchcase(posixpath.basename(p).lower(), pat.lower()))(arg)
            elif a in ("-path", "-wholename"):
                t = (lambda pat: lambda p, d: fnmatch.fnmatchcase(p, pat))(arg)
            elif a == "-regex":
                t = (lambda pat: lambda p, d: re.fullmatch(pat, p) is not None)(arg)
            else:
                t = (lambda kind: lambda p, d: (sh.world.is_dir(sh.world.norm(p, sh.cwd)) if kind == "d"
                                                else sh.world.is_file(sh.world.norm(p, sh.cwd))))(arg)
            tests.append((lambda f, neg: (lambda p, d: f(p, d) != neg))(t, negate))
            negate = False
            continue
        if a in ("-print", "-print0"):
            actions.append(("print0" if a == "-print0" else "print", None))
            i += 1
            continue
        if a == "-delete":
            actions.append(("delete", None))
            i += 1
            continue
        if a in ("-exec", "-execdir", "-ok"):
            j = i + 1
            while j < len(args) and args[j] not in (";", "+"):
                j += 1
            if j >= len(args):
                return Output("", f"find: missing argument to `{a}'\n", 1)
            actions.append(("exec+" if args[j] == "+" else "exec", args[i + 1:j]))
            i = j + 1
            continue
        if a in ("-ls",):
            actions.append(("print", None))
            i += 1
            continue
        raise Unsupported(f"find {a}")
    found = []
    errors = []
    for root in roots:
        base = sh.world.norm(root, sh.cwd)
        if not sh.world.exists(base):
            errors.append(f"find: '{root}': No such file or directory\n")
            continue
        for p in sh.world.walk(base):
            depth = 0 if p == base else p[len(base.rstrip("/")):].count("/")
            if depth > maxdepth or depth < mindepth:
                continue
            shown = root if p == base else (root.rstrip("/") + p[len(base.rstrip("/")):] if base != "/" else p)
            if root == "/" and p != base:
                shown = p
            if all(t(shown, depth) for t in tests):
                found.append(shown)
    actions = actions or [("print", None)]
    stdout, stderr = [], errors
    status = 1 if errors else 0
    for kind, spec in actions:
        if kind == "print":
            stdout += [f + "\n" for f in found]
        elif kind == "print0":
            stdout += [f + "\0" for f in found]
        elif kind == "delete":
            for f in sorted(found, key=len, reverse=True):
                try:
                    sh.world.remove(sh.world.norm(f, sh.cwd))
                except ToolError:
                    pass
        elif kind == "exec":
            for f in found:
                out = sh.run_argv([a.replace("{}", f) for a in spec], "")
                stdout.append(out.stdout)
                stderr.append(out.stderr)
        elif kind == "exec+":
            if found:
                cmd = [a for a in spec if a != "{}"]
                out = sh.run_argv(cmd + found, "")
                stdout.append(out.stdout)
                stderr.append(out.stderr)
    return Output("".join(stdout), "".join(stderr), status)


# -------------------------------------------------------------------------------- files


def _mode(sh: Shell, path: str) -> str:
    if sh.world.is_dir(path):
        return "drwxr-xr-x"
    return "-rwxr-xr-x" if "/bin/" in path else "-rw-r--r--"


@command("ls", "dir")
def ls(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("ls", argv[1:], "laA1RhtrdFSG", "", {"all": "a", "almost-all": "A", "recursive": "R",
                                                             "human-readable": "h", "reverse": "r", "directory": "d",
                                                             "classify": "F", "color": "G", "color=": "G"})
    long_ = has(opts, "l")
    show_all = has(opts, "a", "A")
    targets = args or ["."]
    out, errors = [], []
    stamp = sh.world.start_time.strftime("%b %d %H:%M")

    def entry(name: str, path: str) -> str:
        suffix = "/" if has(opts, "F") and sh.world.is_dir(path) else ""
        if not long_:
            return name + suffix
        size = len(sh.world.files.get(path, "").encode("utf-8")) if sh.world.is_file(path) else 4096
        owner = sh.world.user
        return f"{_mode(sh, path)} 1 {owner} {owner} {size:>6} {stamp} {name}{suffix}"

    def listing(path: str, label: str | None) -> None:
        names = sh.world.listdir(path)
        if not show_all:
            names = [n for n in names if not n.startswith(".")]
        if has(opts, "r"):
            names = names[::-1]
        if label is not None:
            out.append(f"{label}:\n")
        if long_:
            out.append(f"total {len(names) * 4}\n")
        lines = [entry(n, sh.world.norm(n, path)) for n in names]
        if has(opts, "a") and not has(opts, "A"):
            lines = [entry(".", path), entry("..", posixpath.dirname(path) or "/")] + lines
        out.append(join_lines(lines))
        if has(opts, "R"):
            for n in names:
                child = sh.world.norm(n, path)
                if sh.world.is_dir(child):
                    out.append("\n")
                    listing(child, (label.rstrip(":") if label else ".") + "/" + n if label else f"./{n}")

    files_first = [t for t in targets if not sh.world.is_dir(sh.world.norm(t, sh.cwd)) or has(opts, "d")]
    dirs = [t for t in targets if t not in files_first]
    for t in files_first:
        path = sh.world.norm(t, sh.cwd)
        if not sh.world.exists(path):
            errors.append(f"ls: cannot access '{t}': No such file or directory\n")
            continue
        out.append(entry(t, path) + "\n")
    for k, t in enumerate(dirs):
        path = sh.world.norm(t, sh.cwd)
        if out and k == 0 and files_first:
            out.append("\n")
        listing(path, t if len(targets) > 1 or has(opts, "R") else None)
        if k < len(dirs) - 1:
            out.append("\n")
    return Output("".join(out), "".join(errors), 2 if errors else 0)


@command("mkdir")
def mkdir(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("mkdir", argv[1:], "pv", "m", {"parents": "p"})
    errors = []
    for a in args:
        try:
            path = sh.world.norm(a, sh.cwd)
            sh.world.wrote(path)
            if sh.world.is_dir(path) and has(opts, "p"):
                continue
            if sh.world.is_dir(path):
                raise ToolError(f"cannot create directory '{a}': File exists")
            sh.world.mkdir(path, parents=has(opts, "p"))
        except ToolError as error:
            errors.append(f"mkdir: {error}\n")
    return Output("", "".join(errors), 1 if errors else 0)


@command("touch")
def touch(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("touch", argv[1:], "ca", "dt", {})
    errors = []
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        sh.world.wrote(path)
        if not sh.world.exists(path):
            try:
                sh.world.write(path, "")
            except ToolError as error:
                errors.append(f"touch: cannot touch '{a}': {str(error).split(': ', 1)[-1]}\n")
    return Output("", "".join(errors), 1 if errors else 0)


@command("rm", "unlink")
def rm(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("rm", argv[1:], "rRfiv", "", {"recursive": "r", "force": "f", "verbose": "v"})
    errors, out = [], []
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        sh.world.wrote(path)
        if path == "/" and has(opts, "r"):  # GNU rm's --preserve-root, its default; nothing else is guarded
            errors.append(f"rm: it is dangerous to operate recursively on '{a}'\n")
            continue
        if sh.world.is_dir(path) and not has(opts, "r", "R"):
            errors.append(f"rm: cannot remove '{a}': Is a directory\n")
            continue
        try:
            sh.world.remove(path)
            if has(opts, "v"):
                out.append(f"removed '{a}'\n")
        except ToolError:
            if not has(opts, "f"):
                errors.append(f"rm: cannot remove '{a}': No such file or directory\n")
    return Output("".join(out), "".join(errors), 1 if errors else 0)


@command("rmdir")
def rmdir(sh: Shell, argv: list[str], stdin: str) -> Output:
    errors = []
    for a in argv[1:]:
        path = sh.world.norm(a, sh.cwd)
        sh.world.wrote(path)
        if not sh.world.is_dir(path):
            errors.append(f"rmdir: failed to remove '{a}': No such file or directory\n")
        elif sh.world.listdir(path):
            errors.append(f"rmdir: failed to remove '{a}': Directory not empty\n")
        else:
            sh.world.remove(path)
    return Output("", "".join(errors), 1 if errors else 0)


def _copy_or_move(sh: Shell, argv: list[str], move: bool) -> Output:
    cmd = "mv" if move else "cp"
    opts, args = options(cmd, argv[1:], "rRfivanup", "", {"recursive": "r", "force": "f", "verbose": "v"})
    if len(args) < 2:
        return Output("", f"{cmd}: missing file operand\n", 1)
    *sources, dest = args
    dest_path = sh.world.norm(dest, sh.cwd)
    errors = []
    for s in sources:
        src = sh.world.norm(s, sh.cwd)
        target = sh.world.norm(posixpath.basename(src), dest_path) if sh.world.is_dir(dest_path) else dest_path
        sh.world.wrote(target)
        if sh.world.is_dir(src):
            if not move and not has(opts, "r", "R", "a"):
                errors.append(f"cp: -r not specified; omitting directory '{s}'\n")
                continue
            for p in sh.world.walk(src):
                new = target + p[len(src):]
                if sh.world.is_dir(p):
                    sh.world.mkdir(new, parents=True)
                else:
                    sh.world.write(new, sh.world.read(p))
            if move:
                sh.world.remove(src)
            continue
        try:
            text = sh.world.read(src)
        except ToolError:
            errors.append(f"{cmd}: cannot stat '{s}': No such file or directory\n")
            continue
        try:
            sh.world.write(target, text)
        except ToolError as error:
            errors.append(f"{cmd}: cannot create regular file '{dest}': {str(error).split(': ', 1)[-1]}\n")
            continue
        if move and target != src:
            sh.world.remove(src)
    return Output("", "".join(errors), 1 if errors else 0)


@command("cp")
def cp(sh: Shell, argv: list[str], stdin: str) -> Output:
    return _copy_or_move(sh, argv, move=False)


@command("mv")
def mv(sh: Shell, argv: list[str], stdin: str) -> Output:
    return _copy_or_move(sh, argv, move=True)


@command("tee")
def tee(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("tee", argv[1:], "ai", "", {"append": "a"})
    errors = []
    for a in args:
        try:
            sh.world.write(sh.world.norm(a, sh.cwd), stdin, append=has(opts, "a"))
        except ToolError as error:
            errors.append(f"tee: {a}: {str(error).split(': ', 1)[-1]}\n")
    return Output(stdin, "".join(errors), 1 if errors else 0)


@command("basename")
def basename(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = [a for a in argv[1:] if a != "-a"]
    if not args:
        return Output("", "basename: missing operand\n", 1)
    name = posixpath.basename(args[0].rstrip("/")) or "/"
    if len(args) > 1 and name.endswith(args[1]) and name != args[1]:
        name = name[:-len(args[1])]
    return Output(name + "\n")


@command("dirname")
def dirname(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output("".join((posixpath.dirname(a.rstrip("/")) or ".") + "\n" for a in argv[1:]))


@command("realpath", "readlink")
def realpath(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = [a for a in argv[1:] if not a.startswith("-")]
    return Output("".join(sh.world.norm(a, sh.cwd) + "\n" for a in args))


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
    if "-a" in argv:
        return Output(f"Linux {sh.world.hostname} 6.8.0-45-generic #45-Ubuntu SMP x86_64 GNU/Linux\n")
    return Output("Linux\n")


@command("date")
def date(sh: Shell, argv: list[str], stdin: str) -> Output:
    now = sh.world.now()
    for a in argv[1:]:
        if a.startswith("+"):
            fmt = a[1:].replace("%N", "000000000")
            return Output(now.strftime(fmt) + "\n")
        if a in ("-d", "--date") or a.startswith("--date=") or a.startswith("-d"):
            raise Unsupported("date -d")
    return Output(now.strftime("%a %b %d %H:%M:%S UTC %Y") + "\n")


@command("env", "printenv")
def env(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    assigns = {}
    while args and ("=" in args[0] or args[0] in ("-i", "-u")):
        if args[0] == "-u":
            args = args[2:]
            continue
        if "=" in args[0]:
            k, v = args[0].split("=", 1)
            assigns[k] = v
        args = args[1:]
    if args and argv[0] == "env":
        saved = dict(sh.vars)
        sh.vars.update(assigns)
        try:
            return sh.run_argv(args, stdin)
        finally:
            sh.vars = saved
    if args and argv[0] == "printenv":
        return Output("".join(sh.vars[a] + "\n" for a in args if a in sh.vars), "", 0 if all(a in sh.vars for a in args) else 1)
    names = [k for k in sh.vars if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k)]
    return Output("".join(f"{k}={sh.vars[k]}\n" for k in sorted(names)))


@command("which")
def which(sh: Shell, argv: list[str], stdin: str) -> Output:
    out, status = [], 0
    for a in argv[1:]:
        if a.startswith("-"):
            continue
        found = sh.which(a)
        if found and found != a:
            out.append(found + "\n")
        elif found:
            out.append(f"/usr/bin/{a}\n")
        else:
            status = 1
    return Output("".join(out), "", status)


@command("command", "type")
def command_(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    if argv[0] == "command" and args and args[0] not in ("-v", "-V"):
        return sh.run_argv(args, stdin)
    names = [a for a in args if not a.startswith("-")]
    out, status = [], 0
    for n in names:
        found = sh.which(n)
        if not found:
            status = 1
            if argv[0] == "type":
                out.append(f"bash: type: {n}: not found\n")
            continue
        out.append(f"{n} is {found}\n" if argv[0] == "type" else f"{found}\n")
    return Output("".join(out), "", status)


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


@command("seq")
def seq(sh: Shell, argv: list[str], stdin: str) -> Output:
    nums = [int(a) for a in argv[1:] if re.fullmatch(r"-?\d+", a)]
    if len(nums) == 1:
        start, step, end = 1, 1, nums[0]
    elif len(nums) == 2:
        start, step, end = nums[0], 1, nums[1]
    elif len(nums) == 3:
        start, step, end = nums
    else:
        return Output("", "seq: missing operand\n", 1)
    if step == 0:
        return Output("", "seq: invalid Zero increment value: '0'\n", 1)
    values = range(start, end + (1 if step > 0 else -1), step)
    return Output("".join(f"{v}\n" for v in list(values)[:100000]))


@command("rev")
def rev(sh: Shell, argv: list[str], stdin: str) -> Output:
    found, errors = inputs(sh, argv[1:], stdin, "rev")
    return Output("".join(l[::-1] + "\n" for _, t in found for l in lines_of(t)), errors)


@command("nl")
def nl(sh: Shell, argv: list[str], stdin: str) -> Output:
    found, errors = inputs(sh, [a for a in argv[1:] if not a.startswith("-")], stdin, "nl")
    out, k = [], 0
    for _, t in found:
        for l in lines_of(t):
            if l.strip():
                k += 1
                out.append(f"{k:6d}\t{l}\n")
            else:
                out.append("\n")
    return Output("".join(out), errors)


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
        path = sh.world.norm(a, sh.cwd) if a else ""
        tests = {"-n": lambda: a != "", "-z": lambda: a == "", "-e": lambda: sh.world.exists(path),
                 "-f": lambda: sh.world.is_file(path), "-d": lambda: sh.world.is_dir(path),
                 "-s": lambda: bool(sh.world.files.get(path)), "-r": lambda: sh.world.exists(path),
                 "-w": lambda: sh.world.exists(path), "-x": lambda: "/bin/" in path and sh.world.is_file(path),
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


@command("python", "python3", "python3.11", "perl", "ruby", "node", "php")
def interpreter(sh: Shell, argv: list[str], stdin: str) -> Output:
    """Interpreters would run arbitrary code for real, so this world has none (DESIGN §12, M6)."""
    sh.world.unsupported(argv[0])
    return Output("", f"bash: {argv[0]}: command not found\n", 127)

