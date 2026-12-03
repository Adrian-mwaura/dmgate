"""The text filters of the simulated shell: cat, head, tail, wc, grep, sort, uniq, cut, tr, seq and others, as
GNU has them. tests/test_against_bash.py holds them to the real programs."""

from __future__ import annotations

import fnmatch
import functools
import posixpath
import re
from collections.abc import Callable

from dmgate.agent.commands import as_lines, command, has, inputs, join_lines, lines_of, options, value
from dmgate.agent.regex import compile_regex
from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output, ToolError, as_bytes, as_text

# ------------------------------------------------------------------------------------ cat, head, tail, wc


def _visible(line: bytes) -> str:
    """`cat -v`: control characters as ^X, high ones as M-X; tabs stay."""
    out = []
    for b in line:
        if b >= 128:
            out.append("M-")
            b -= 128
            out.append("^" + chr(b ^ 64) if b < 32 or b == 127 else chr(b))
        else:
            out.append(chr(b) if 32 <= b < 127 or b == 9 else "^" + chr(b ^ 64))
    return "".join(out)


@command("cat", "less", "more")
def cat(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options(argv[0], argv[1:], "nbAvesETtu" if argv[0] == "cat" else "NRSXFEe", "",
                          {"number": "n", "number-nonblank": "b", "show-all": "A", "squeeze-blank": "s", "show-ends": "E",
                           "show-tabs": "T", "show-nonprinting": "v"})
    found, errors = inputs(sh, files, stdin, argv[0])
    text = "".join(t for _, t in found)
    status = 1 if errors else 0
    if argv[0] != "cat" or not opts:
        return Output(text, errors, status)
    ends, tabs, codes = has(opts, "A", "e", "E"), has(opts, "A", "t", "T"), has(opts, "A", "v", "e", "t")
    out, k, blank = [], 0, False
    for line in as_lines(text):
        empty = line == "\n"
        if has(opts, "s") and empty and blank:
            continue
        blank = empty
        body, end = line.rstrip("\n") if line.endswith("\n") else line, "\n" if line.endswith("\n") else ""
        body = _visible(as_bytes(body)) if codes else body
        body = body.replace("\t", "^I") if tabs else body
        number = has(opts, "n", "b") and not (has(opts, "b") and empty)
        k += number
        out.append((f"{k:6d}\t" if number else "") + body + ("$" if ends and end else "") + end)
    return Output("".join(out), errors, status)


def _count(text: str) -> int:
    m = re.fullmatch(r"([-+]?\d+)(b|[kKMG]?)(B?)", text)
    if not m:
        raise ToolError(f"invalid number: ‘{text}’")
    unit = 1000 if m[3] else 1024
    return int(m[1]) * {"": 1, "b": 512, "k": unit, "K": unit, "M": unit ** 2, "G": unit ** 3}[m[2]]


def _ends(sh: Shell, argv: list[str], stdin: str, pick: Callable[[str, str], str]) -> Output:
    """head and tail: `pick(spec, text)`, where the spec is a number of lines or, with a "c" before it, of bytes."""
    cmd = argv[0]
    opts, files = options(cmd, argv[1:], "#qv" + ("fF" if cmd == "tail" else ""), "nc",
                          {"lines=": "n", "bytes=": "c", "quiet": "q", "silent": "q", "verbose": "v", "follow": "f"})
    spec = next(((k if k == "c" else "") + v for k, v in reversed(opts) if k in "nc#"), "10")
    if cmd == "tail" and has(opts, "#") and len(files) > 1:
        return Output("", f"tail: option used in invalid context -- {value(opts, '#')[0]}\n", 1)
    if cmd == "tail" and spec.lstrip("c-") == "0":
        return Output()
    found, errors = inputs(sh, files, stdin, cmd)
    errors = re.sub(rf"^{cmd}: (.*): (?=No such)", rf"{cmd}: cannot open '\1' for reading: ", errors, flags=re.M)
    errors = re.sub(rf"^{cmd}: (.*): (?=Is a dir)", rf"{cmd}: error reading '\1': ", errors, flags=re.M)
    named = (len(files) > 1 or has(opts, "v")) and not has(opts, "q")
    out = []
    for name, text in found:
        if named:
            out.append(f"{chr(10) if out else ''}==> {'standard input' if name == '-' else name} <==\n")
        out.append(pick(spec, text))
    return Output("".join(out), errors, 1 if errors else 0)


@command("head")
def head(sh: Shell, argv: list[str], stdin: str) -> Output:
    def pick(spec: str, text: str) -> str:
        parts = as_bytes(text) if spec[:1] == "c" else as_lines(text)
        n = _count(spec.lstrip("c"))
        kept = parts[:max(len(parts) - abs(n), 0)] if spec.lstrip("c").startswith("-") else parts[:n]
        return as_text(kept) if isinstance(kept, bytes) else "".join(kept)
    return _ends(sh, argv, stdin, pick)


@command("tail")
def tail(sh: Shell, argv: list[str], stdin: str) -> Output:
    def pick(spec: str, text: str) -> str:
        parts = as_bytes(text) if spec[:1] == "c" else as_lines(text)
        spec = spec.lstrip("c")
        n = abs(_count(spec))
        kept = parts[max(n - 1, 0):] if spec.startswith("+") else parts[-n:] if n else parts[:0]
        return as_text(kept) if isinstance(kept, bytes) else "".join(kept)
    return _ends(sh, argv, stdin, pick)


def _words(text: str) -> int:
    return sum(any(c.isprintable() for c in chunk) for chunk in re.split(r"[ \t\n\r\f\v]+", text))


@command("wc")
def wc(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("wc", argv[1:], "lwcmL", "", {"lines": "l", "words": "w", "bytes": "c", "chars": "m", "max-line-length": "L"})
    chosen = [k for k in "lwmcL" if has(opts, k)] or ["l", "w", "c"]
    rows, errors, sizes, width = [], [], [], 1
    for name in files or ["-"]:
        path = sh.world.norm(name, sh.cwd)
        text = ""
        if name == "-":
            text = stdin
            width = 7
        elif sh.world.is_dir(path):
            errors.append(f"wc: {name}: Is a directory\n")
            width = 7
        else:
            try:
                text = sh.world.read(path)
            except ToolError:
                errors.append(f"wc: {name}: No such file or directory\n")
                continue
            sizes.append(len(as_bytes(text)))
        rows.append(({"l": text.count("\n"), "w": _words(text), "c": len(as_bytes(text)), "m": sum(not 0xDC80 <= ord(c) <= 0xDCFF for c in text),
                      "L": max(map(len, text.split("\n")))}, name if files else ""))
    if len(files) > 1:
        rows.append(({k: (max if k == "L" else sum)((r[k] for r, _ in rows), **({"default": 0} if k == "L" else {})) for k in "lwcmL"}, "total"))
    if len(files) < 2 and len(chosen) == 1:
        width = 1
    else:
        width = max(width, len(str(sum(sizes))))
    out = "".join(f"{' '.join(f'{r[k]:>{width}}' for k in chosen)} {name}".rstrip(" ") + "\n" for r, name in rows)
    return Output(out, "".join(errors), 1 if errors else 0)


# ------------------------------------------------------------------------------------ grep


GREP_LONGS = {"ignore-case": "i", "invert-match": "v", "count": "c", "line-number": "n", "only-matching": "o",
              "files-with-matches": "l", "files-without-match": "L", "recursive": "r", "word-regexp": "w",
              "line-regexp": "x", "quiet": "q", "silent": "q", "no-filename": "h", "with-filename": "H",
              "extended-regexp": "E", "fixed-strings": "F", "perl-regexp": "P", "basic-regexp": "G", "regexp=": "e",
              "include=": "include", "exclude=": "exclude", "exclude-dir=": "exclude-dir", "color=": "color",
              "colour=": "color", "color": "color", "max-count=": "m", "after-context=": "A",
              "before-context=": "B", "context=": "C", "dereference-recursive": "r", "binary-files=": "binary",
              "text": "a", "null": "Z", "no-messages": "s", "line-buffered": "buffered"}


def binary(text: str) -> bool:
    return "\0" in text or any(0xDC80 <= ord(c) <= 0xDCFF for c in text) if not text.isascii() else "\0" in text


@command("grep", "egrep", "fgrep", "rg")
def grep(sh: Shell, argv: list[str], stdin: str) -> Output:
    cmd = argv[0]
    opts, args = options(cmd, argv[1:], "#ivcnolLrRwxqhHEFPGsaIZ", "emABC", GREP_LONGS)
    patterns = [v for k, v in opts if k == "e"]
    if not patterns:
        if not args:
            return Output("", f"Usage: {cmd} [OPTION]... PATTERNS [FILE]...\nTry '{cmd} --help' for more information.\n", 2)
        patterns, args = [args[0]], args[1:]
    syntax = next((k for k, _ in reversed(opts) if k in "EFPG"), {"egrep": "E", "fgrep": "F", "rg": "P"}.get(cmd, "G"))
    regexes = [compile_regex(p, extended=syntax == "E", fixed=syntax == "F", perl=syntax == "P", ignore_case=has(opts, "i"),
                             word=has(opts, "w"), line=has(opts, "x")) for spec in patterns for p in spec.split("\n")]
    if patterns == [""] and has(opts, "v") and not has(opts, "L", "x", "w"):  # every line matches: GNU grep reads nothing
        return Output(status=1)
    recursive = has(opts, "r", "R") or cmd == "rg"
    includes, excludes, no_dirs = ([v for k, v in opts if k == key] for key in ("include", "exclude", "exclude-dir"))
    sources: list[tuple[str, str]] = []
    errors: list[str] = []
    failed = False

    def wanted(name: str) -> bool:
        return (not includes or any(fnmatch.fnmatchcase(name, g) for g in includes)) and \
            not any(fnmatch.fnmatchcase(name, g) for g in excludes)

    def descend(path: str, shown: str) -> None:
        for name in sh.world.listdir(path):
            child, label = sh.world.norm(name, path), f"{shown}{'/' if shown and not shown.endswith('/') else ''}{name}"
            if sh.world.is_dir(child):
                if not any(fnmatch.fnmatchcase(name, g) for g in no_dirs) and not (cmd == "rg" and name.startswith(".")):
                    descend(child, label)
            elif wanted(name) and not (cmd == "rg" and name.startswith(".")):
                sources.append((label, sh.world.read(child)))

    if recursive and not args:
        descend(sh.cwd, "")
    for f in args or ([] if recursive else ["-"]):
        path = sh.world.norm(f, sh.cwd)
        if f == "-":
            sources.append(("(standard input)", stdin))
        elif sh.world.is_dir(path):
            if recursive:
                descend(path, f)
            else:
                errors.append(f"{cmd}: {f}: Is a directory\n")
                failed = True
        elif not sh.world.exists(path):
            failed = True
            if not has(opts, "s"):
                errors.append(f"{cmd}: {f}: No such file or directory\n")
        elif wanted(posixpath.basename(path)):
            sources.append((f, sh.world.read(path)))
    naming = next((k for k, _ in reversed(opts) if k in "hH"), "")
    show_name = naming != "h" and (naming == "H" or len(args) > 1 or recursive and not (len(args) == 1 and sh.world.is_file(sh.world.norm(args[0], sh.cwd))))
    invert, limit = has(opts, "v"), int(value(opts, "m") or 10 ** 9)
    around = int(value(opts, "C") or value(opts, "#") or 0)
    after, before = int(value(opts, "A") or around), int(value(opts, "B") or around)
    out, any_match, groups = [], False, 0
    for name, text in sources:
        is_binary = binary(text) and not has(opts, "a")
        lines = lines_of(text.replace("\0", "\n") if is_binary else text)
        if is_binary and has(opts, "I"):
            continue
        hits = [i for i, line in enumerate(lines) if any(r.search(line) for r in regexes) != invert][:limit]
        any_match = any_match or bool(hits)
        prefix = f"{name}:" if show_name else ""
        if has(opts, "q"):
            continue
        if has(opts, "l", "L"):
            if bool(hits) == (next(k for k, _ in reversed(opts) if k in "lL") == "l"):
                out.append(f"{name}\n")
            continue
        if has(opts, "c"):
            out.append(f"{prefix}{len(hits)}\n")
            continue
        if is_binary:
            if hits and not (has(opts, "o") and invert):
                out.append(f"Binary file {name} matches\n")
                groups += 1
            continue
        if has(opts, "o"):
            for i in [] if invert else hits:
                at = 0
                while at <= len(lines[i]):  # at each place, the longest match of all the patterns
                    found = [m for r in regexes if (m := r.search(lines[i], at)) and m.group(0)]
                    if not found:
                        break
                    best = min(found, key=lambda m: (m.start(), -m.end()))
                    out.append(f"{prefix}{f'{i + 1}:' if has(opts, 'n') else ''}{best.group(0)}\n")
                    at = best.end()
            continue
        chosen, last = set(hits), None
        for j in sorted({j for i in hits for j in range(max(0, i - before), min(len(lines), i + after + 1))}):
            if (after or before) and (last is None and groups or last is not None and j > last + 1):
                out.append("--\n")
            sep = ":" if j in chosen else "-"
            out.append((f"{name}{sep}" if show_name else "") + (f"{j + 1}{sep}" if has(opts, "n") else "") + lines[j] + "\n")
            last = j
            groups += 1
    if has(opts, "q") and any_match:  # it ends at the first match
        return Output()
    status = 0 if any_match and not failed else 2 if failed else 1
    return Output("".join(out), "".join(errors), status)


# ------------------------------------------------------------------------------------ sort, uniq, cut, tr


BLANKS = " \t"


def _blanks(line: str, i: int) -> int:
    while i < len(line) and line[i] in BLANKS:
        i += 1
    return i


def _field_start(line: str, n: int, sep: str | None) -> int:
    """Where field `n` (from 1) starts. Without a separator, the blanks before a field belong to it."""
    i = 0
    for _ in range(n - 1):
        if sep is not None:
            at = line.find(sep, i)
            if at < 0:
                return len(line)
            i = at + 1
        else:
            i = _blanks(line, i)
            while i < len(line) and line[i] not in BLANKS:
                i += 1
    return i


def _field_end(line: str, n: int, sep: str | None) -> int:
    i = _field_start(line, n, sep)
    if sep is not None:
        at = line.find(sep, i)
        return len(line) if at < 0 else at
    i = _blanks(line, i)
    while i < len(line) and line[i] not in BLANKS:
        i += 1
    return i


def _numeric(text: str) -> float:
    m = re.match(r"[ \t]*(-?(?:\d+(?:\.\d*)?|\.\d+))", text)
    return float(m[1]) if m else 0.0


def _human(text: str) -> tuple[int, float]:
    m = re.match(r"[ \t]*(-?\d+(?:\.\d*)?)([KMGTPEkmgt]?)", text)
    if not m:
        return 0, 0.0
    rank, n = " KMGTPE".index(m[2].upper() or " "), float(m[1])
    return (-rank if n < 0 else rank if n else 0), n


def _compare_versions(a: str, b: str) -> int:
    """Runs of digits by their number; other characters with `~` first, then the end, letters and the rest."""
    def rank(text: str, i: int) -> int:
        c = text[i:i + 1]
        return 0 if not c or c.isdigit() else ord(c) if c.isalpha() else -1 if c == "~" else ord(c) + 0x110000
    i = j = 0
    while i < len(a) or j < len(b):
        while i < len(a) and not a[i].isdigit() or j < len(b) and not b[j].isdigit():
            if rank(a, i) != rank(b, j):
                return rank(a, i) - rank(b, j)
            i, j = i + 1, j + 1
        x, y = (re.match(r"\d*", t)[0] for t in (a[i:], b[j:]))
        if int(x or 0) != int(y or 0):
            return int(x or 0) - int(y or 0)
        i, j = i + len(x), j + len(y)
    return 0


MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def _sort_value(text: str, how: str):
    if "b" in how:
        text = text.lstrip(BLANKS)
    if "h" in how:
        return _human(text)
    if "n" in how or "g" in how:
        return _numeric(text)
    if "M" in how:
        word = text.lstrip(BLANKS)[:3].upper()
        return MONTHS.index(word) + 1 if word in MONTHS else 0
    if "d" in how:
        text = re.sub(r"[^A-Za-z0-9 \t]", "", text)
    if "f" in how:
        text = text.upper()
    return functools.cmp_to_key(_compare_versions)(text) if "V" in how else text


@command("sort")
def sort(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("sort", argv[1:], "rnuVfhbMgdscCz", "ktoST", {
        "reverse": "r", "numeric-sort": "n", "unique": "u", "key=": "k", "field-separator=": "t", "version-sort": "V",
        "ignore-case": "f", "human-numeric-sort": "h", "output=": "o", "general-numeric-sort": "g", "month-sort": "M",
        "dictionary-order": "d", "ignore-leading-blanks": "b", "stable": "s", "check": "c", "buffer-size=": "S"})
    if has(opts, "z"):
        raise Unsupported("sort -z")
    found, errors = inputs(sh, files, stdin, "sort")
    if errors:
        return Output("", errors.replace("sort: ", "sort: cannot read: "), 2)
    lines = [line for _, t in found for line in lines_of(t)]
    sep = value(opts, "t")
    sep = {"\\t": "\t", "\\0": "\0"}.get(sep, sep)
    if sep is not None and len(sep) != 1:
        return Output("", f"sort: {'empty tab' if not sep else f'multi-character tab ‘{sep}’'}\n", 2)
    overall = "".join(k for k, _ in opts if k in "rnVfhbMgd")
    if len(set(overall) & set("nVhMg")) > 1:
        return Output("", f"sort: options '-{''.join(c for c in 'ghMnV' if c in overall)}' are incompatible\n", 2)
    keys: list[tuple[Callable[[str], str], str]] = []
    for spec in [v for k, v in opts if k == "k"]:
        m = re.fullmatch(r"(\d+)(?:\.(\d+))?([bdfgiMhnRrV]*)(?:,(\d+)(?:\.(\d+))?([bdfgiMhnRrV]*))?", spec)
        if not m or m[1] == "0":
            return Output("", f"sort: {'field number is zero' if m else 'invalid number at field start'}: invalid field specification ‘{spec}’\n", 2)
        if "i" in spec or "R" in spec:
            raise Unsupported("sort -i or -R")
        own = m[3] + (m[6] or "")
        how = own or overall
        skip_start, skip_end = "b" in (m[3] or ("" if own else overall)), "b" in (m[6] or ("" if own else overall))

        def extract(line: str, m=m, skip_start=skip_start, skip_end=skip_end) -> str:
            start = _field_start(line, int(m[1]), sep)
            start = _blanks(line, start) if skip_start else start
            start = min(start + int(m[2] or 1) - 1, len(line))
            if not m[4]:
                return line[start:]
            if not int(m[5] or 0):
                end = _field_end(line, int(m[4]), sep)
            else:
                end = _field_start(line, int(m[4]), sep)
                end = min((_blanks(line, end) if skip_end else end) + int(m[5]), len(line))
            return line[start:max(end, start)]
        keys.append((extract, how))
    keys = keys or [(lambda line: line, overall)]

    def compare_keys(a: str, b: str) -> int:
        for extract, how in keys:
            x, y = _sort_value(extract(a), how), _sort_value(extract(b), how)
            if x != y:
                return (-1 if x < y else 1) * (-1 if "r" in how else 1)
        return 0

    def compare(a: str, b: str) -> int:
        c = compare_keys(a, b)
        if c or has(opts, "s", "u"):
            return c
        return ((a > b) - (a < b)) * (-1 if has(opts, "r") else 1)

    if has(opts, "c", "C"):
        for k in range(1, len(lines)):
            if compare(lines[k - 1], lines[k]) > 0 or has(opts, "u") and not compare_keys(lines[k - 1], lines[k]):
                name = files[0] if files else "-"
                return Output("", f"sort: {name}:{k + 1}: disorder: {lines[k]}\n" if has(opts, "c") else "", 1)
        return Output()
    lines.sort(key=functools.cmp_to_key(compare))
    if has(opts, "u"):
        lines = [line for k, line in enumerate(lines) if not k or compare_keys(lines[k - 1], line)]
    text = join_lines(lines)
    if value(opts, "o") is not None:
        sh.world.write(sh.world.norm(value(opts, "o"), sh.cwd), text)
        return Output()
    return Output(text)


@command("uniq")
def uniq(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("uniq", argv[1:], "cdui", "fsw", {"count": "c", "repeated": "d", "unique": "u", "ignore-case": "i",
                                                           "skip-fields=": "f", "skip-chars=": "s", "check-chars=": "w"})
    if len(files) > 1:
        raise Unsupported("uniq with an output file")
    found, errors = inputs(sh, files, stdin, "uniq")

    def key(line: str) -> str:
        line = line[_field_start(line, int(value(opts, "f", "0")) + 1, None):][int(value(opts, "s", "0")):]
        line = line[:int(value(opts, "w"))] if value(opts, "w") else line
        return line.lower() if has(opts, "i") else line

    groups: list[list[str]] = []
    for line in lines_of(found[0][1] if found else ""):
        if groups and key(groups[-1][0]) == key(line):
            groups[-1].append(line)
        else:
            groups.append([line])
    out = [f"{len(g):7d} {g[0]}\n" if has(opts, "c") else f"{g[0]}\n" for g in groups
           if not (has(opts, "d") and len(g) < 2 or has(opts, "u") and len(g) > 1)]
    return Output("".join(out), errors, 1 if errors else 0)


def _ranges(spec: str) -> Callable[[int], bool]:
    parts = []
    for p in spec.split(","):
        m = re.fullmatch(r"(\d*)(-?)(\d*)", p)
        if not m or not p or p == "-" or "0" in (m[1], m[3]):
            raise ToolError("fields and positions are numbered from 1" if m and "0" in (m[1], m[3]) else "invalid field value")
        parts.append((int(m[1] or 1), int(m[3] or 10 ** 9) if m[2] else int(m[1])))
    return lambda i: any(a <= i <= b for a, b in parts)


@command("cut")
def cut(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("cut", argv[1:], "sn", "dfcb", {"delimiter=": "d", "fields=": "f", "characters=": "c", "bytes=": "b",
                                                         "only-delimited": "s", "complement": "not", "output-delimiter=": "out"})
    by_field, by_byte = value(opts, "f"), value(opts, "c") or value(opts, "b")
    if not by_field and not by_byte:
        return Output("", "cut: you must specify a list of bytes, characters, or fields\nTry 'cut --help' for more information.\n", 1)
    sep = value(opts, "d", "\t")
    if len(sep) != 1:
        return Output("", "cut: the delimiter must be a single character\nTry 'cut --help' for more information.\n", 1)
    listed = _ranges(by_field or by_byte)
    found, errors = inputs(sh, files, stdin, "cut")
    out = []
    for _, text in found:
        for line in lines_of(text):
            if by_field:
                if sep not in line:
                    out += [] if has(opts, "s") else [line + "\n"]
                    continue
                fields = line.split(sep)
                out.append(value(opts, "out", sep).join(f for i, f in enumerate(fields, 1) if listed(i) != has(opts, "not")) + "\n")
            else:
                if value(opts, "out") is not None:
                    raise Unsupported("cut -c with --output-delimiter")
                out.append(as_text(bytes(b for i, b in enumerate(as_bytes(line), 1) if listed(i) != has(opts, "not"))) + "\n")
    return Output("".join(out), errors, 1 if errors else 0)


TR_CLASSES = {"upper": "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "lower": "abcdefghijklmnopqrstuvwxyz", "digit": "0123456789",
              "space": "\t\n\v\f\r ", "blank": "\t ", "punct": "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"}
TR_CLASSES |= {"alpha": TR_CLASSES["upper"] + TR_CLASSES["lower"], "print": "".join(map(chr, range(32, 127))),
               "graph": "".join(map(chr, range(33, 127))), "cntrl": "".join(map(chr, (*range(32), 127))), "xdigit": "0123456789ABCDEFabcdef"}
TR_CLASSES["alnum"] = TR_CLASSES["digit"] + TR_CLASSES["alpha"]


def _tr_set(spec: str) -> str:
    """A set's characters (each a byte), in order."""
    spec = as_bytes(spec).decode("latin-1")
    out: list[str] = []
    marks = []  # characters a "-" may join into a range
    for m in re.finditer(r"\[:(\w+):\]|\\([0-7]{1,3})|\\(.)|(\[.\*\d*\])|(.)", spec, re.S):
        if m[1]:
            if m[1] not in TR_CLASSES:
                raise ToolError(f"invalid character class ‘{m[1]}’")
            out += TR_CLASSES[m[1]]
            marks.append(None)
        elif m[4]:
            raise Unsupported("tr [x*n]")
        else:
            c = chr(int(m[2], 8)) if m[2] else {"n": "\n", "t": "\t", "r": "\r", "f": "\f", "v": "\v", "a": "\a", "b": "\b"}.get(m[3], m[3]) if m[3] else m[5]
            if len(marks) > 1 and marks[-1] == "-" and marks[-2] is not None and len(marks[-2]) == 1:
                first = marks[-2]
                if first > c:
                    raise ToolError(f"range-endpoints of '{first}-{c}' are in reverse collating sequence order")
                out[-2:] = map(chr, range(ord(first), ord(c) + 1))
                marks[-2:] = [None]
                continue
            out.append(c)
            marks.append("-" if c == "-" and not m[3] else c)
    return "".join(out)


@command("tr")
def tr(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("tr", argv[1:], "dscCt", "", {"delete": "d", "squeeze-repeats": "s", "complement": "c", "truncate-set1": "t"},
                         stop_at_first_arg=True)
    need = 2 if not has(opts, "d", "s") or has(opts, "d") and has(opts, "s") else 1
    if len(args) < need:
        after = f" after ‘{args[0]}’" if args else ""
        return Output("", f"tr: missing operand{after}\nTry 'tr --help' for more information.\n", 1)
    if len(args) > 2 or has(opts, "d") and not has(opts, "s") and len(args) > 1:
        return Output("", f"tr: extra operand ‘{args[-1]}’\nTry 'tr --help' for more information.\n", 1)
    set1, set2 = _tr_set(args[0]), _tr_set(args[1]) if len(args) > 1 else None
    if has(opts, "c", "C"):
        set1 = "".join(chr(b) for b in range(256) if chr(b) not in set1)
    text = as_bytes(stdin).decode("latin-1")
    squeeze = set1
    if has(opts, "d"):
        text = "".join(c for c in text if c not in set1)
        squeeze = set2 or ""
    elif set2 is not None:
        if not set2:
            return Output("", "tr: when not truncating set1, string2 must be non-empty\n", 1)
        if has(opts, "t"):
            set1 = set1[:len(set2)]
        table = dict(zip(map(ord, set1), set2 + set2[-1] * (len(set1) - len(set2))))
        text = text.translate(table)
        squeeze = set2
    if has(opts, "s") and squeeze:
        text = re.sub("([" + re.escape(squeeze) + "])\\1+", r"\1", text)
    return Output(as_text(text.encode("latin-1")))


# ------------------------------------------------------------------------------------ tac, rev, nl, paste, comm, seq, tee


@command("tac")
def tac(sh: Shell, argv: list[str], stdin: str) -> Output:
    _, files = options("tac", argv[1:])
    found, errors = inputs(sh, files, stdin, "tac")
    return Output("".join(line for _, t in found for line in reversed(as_lines(t))), errors, 1 if errors else 0)


@command("rev")
def rev(sh: Shell, argv: list[str], stdin: str) -> Output:
    _, files = options("rev", argv[1:])
    found, errors = inputs(sh, files, stdin, "rev")
    return Output("".join(line[::-1] + "\n" for _, t in found for line in lines_of(t)), errors, 1 if errors else 0)


@command("nl")
def nl(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("nl", argv[1:], "", "bwsv", {"body-numbering=": "b", "number-width=": "w", "number-separator=": "s",
                                                      "starting-line-number=": "v"})
    which, width, sep, k = value(opts, "b", "t"), int(value(opts, "w", "6")), value(opts, "s", "\t"), int(value(opts, "v", "1"))
    if which not in "atn":
        raise Unsupported(f"nl -b {which}")
    found, errors = inputs(sh, files, stdin, "nl")
    out = []
    for line in lines_of("".join(t if t.endswith("\n") or not t else t + "\n" for _, t in found)):
        if which == "a" or which == "t" and line:
            out.append(f"{k:{width}d}{sep}{line}\n")
            k += 1
        else:
            out.append(" " * (width + len(sep)) + line + "\n")
    return Output("".join(out), errors, 1 if errors else 0)


@command("paste")
def paste(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("paste", argv[1:], "s", "d", {"serial": "s", "delimiters=": "d"})
    seps = [{"\\n": "\n", "\\t": "\t", "\\0": "", "\\\\": "\\"}.get(s, s) for s in re.findall(r"\\?.", value(opts, "d", "\t"), re.S)] or [""]
    found, errors = inputs(sh, files or ["-"], stdin, "paste")
    if errors:
        return Output("", errors, 1)
    columns = [lines_of(t) for _, t in found]
    rows = columns if has(opts, "s") else [[c[i] if i < len(c) else "" for c in columns] for i in range(max(map(len, columns)))]
    out = []
    for row in rows:
        text = "".join(cell + (seps[i % len(seps)] if i < len(row) - 1 else "") for i, cell in enumerate(row))
        out.append(text + "\n")
    return Output("".join(out))


@command("comm")
def comm(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("comm", argv[1:], "123")
    if len(files) != 2:
        return Output("", "comm: missing operand\nTry 'comm --help' for more information.\n", 1)
    found, errors = inputs(sh, files, stdin, "comm")
    if errors:
        return Output("", errors, 1)
    a, b = (lines_of(t) for _, t in found)
    if a != sorted(a) or b != sorted(b):
        raise Unsupported("comm on files that are not sorted")
    tabs = {"1": "", "2": "" if has(opts, "1") else "\t", "3": "" if has(opts, "1") and has(opts, "2") else "\t" if has(opts, "1") or has(opts, "2") else "\t\t"}
    out, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        column = "1" if j >= len(b) or i < len(a) and a[i] < b[j] else "2" if i >= len(a) or b[j] < a[i] else "3"
        if not has(opts, column):
            out.append(tabs[column] + (b[j] if column == "2" else a[i]) + "\n")
        i, j = i + (column != "2"), j + (column != "1")
    return Output("".join(out))


@command("seq")
def seq(sh: Shell, argv: list[str], stdin: str) -> Output:
    args, sep, pad = argv[1:], "\n", False
    while args and not re.fullmatch(r"-?[\d.]+", args[0]):
        if args[0] in ("-w", "--equal-width"):
            pad = True
        elif args[0] in ("-s", "--separator") and len(args) > 1:
            sep = args.pop(0) and args[0]
        elif m := re.fullmatch(r"(?:-s|--separator=)(.+)", args[0], re.S):
            sep = m[1]
        elif args[0].startswith("-"):
            raise Unsupported(f"seq {args[0]}")
        else:
            return Output("", f"seq: invalid floating point argument: ‘{args[0]}’\nTry 'seq --help' for more information.\n", 1)
        args = args[1:]
    if not 1 <= len(args) <= 3:
        return Output("", f"seq: {'missing operand' if not args else f'extra operand ‘{args[3]}’'}\nTry 'seq --help' for more information.\n", 1)
    if not all(re.fullmatch(r"-?\d+", a) for a in args):
        raise Unsupported("seq with fractions")
    first, step, last = {1: (1, 1, *map(int, args)), 2: (int(args[0]), 1, int(args[-1])), 3: tuple(map(int, args))}[len(args)]
    if not step:
        return Output("", "seq: invalid Zero increment value: ‘0’\nTry 'seq --help' for more information.\n", 1)
    numbers = [str(v) for v in range(first, last + (1 if step > 0 else -1), step)[:100_000]]
    if pad:
        width = max(map(len, (str(first), str(last))))
        numbers = [n.zfill(width) for n in numbers]
    return Output(sep.join(numbers) + "\n" if numbers else "")


@command("tee")
def tee(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, args = options("tee", argv[1:], "aip", "", {"append": "a"})
    errors = []
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        try:
            if a.endswith("/") and not sh.world.is_dir(path):
                sh.world.wrote(path)
                raise ToolError("Not a directory")
            sh.world.write(path, stdin, append=has(opts, "a"))
        except ToolError as error:
            errors.append(f"tee: {a}: {str(error).rsplit(': ', 1)[-1]}\n")
    return Output(stdin, "".join(errors), 1 if errors else 0)
