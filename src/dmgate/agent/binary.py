"""Commands that look at a file's bytes or compare files: file, xxd, od, hexdump, strings, cmp, diff and
the checksums. They work on the real bytes of the world's files, so a database is one to all of them."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re

from dmgate.agent.commands import command, has, inputs, lines_of, options, value
from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output, ToolError, as_bytes

# ------------------------------------------------------------------------------------ file


def _text_kind(data: bytes) -> str:
    """The end of `file`'s answer for a text: its encoding and line ends."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "data"
    if re.search(r"[\x00-\x06\x0e-\x1a\x1c-\x1f\x7f]", text):
        return "data"
    kind = "ASCII text" if text.isascii() else "Unicode text, UTF-8 text"
    longest = max(len(line) for line in text.split("\n"))
    if longest > 300:
        kind += f", with very long lines ({longest})"
    if "\n" not in text:
        kind += ", with no line terminators"
    elif "\r\n" in text:
        kind += ", with CRLF line terminators" if text.count("\r\n") == text.count("\n") else ", with CRLF, LF line terminators"
    return kind


def describe(data: bytes) -> tuple[str, str]:
    """(what `file` says, the MIME type) for a file's content."""
    if not data:
        return "empty", "inode/x-empty"
    if data.startswith(b"\x7fELF"):
        return ("ELF 64-bit LSB pie executable, x86-64, version 1 (SYSV), dynamically linked, interpreter "
                "/lib64/ld-linux-x86-64.so.2, for GNU/Linux 3.2.0, stripped"), "application/x-pie-executable"
    if data.startswith(b"SQLite format 3\0"):
        def number(at: int) -> int:
            return int.from_bytes(data[at:at + 4], "big")
        encoding = {1: "UTF-8", 2: "UTF-16 little-endian", 3: "UTF-16 big-endian"}.get(number(56), "unknown 0 encoding")
        return (f"SQLite 3.x database, last written using SQLite version {number(96)}, file counter {number(24)}, "
                f"database pages {number(28)}, cookie {number(40):#x}, schema {number(44)}, {encoding}, "
                f"version-valid-for {number(92)}"), "application/vnd.sqlite3"
    if m := re.match(rb"%PDF-(\d\.\d)", data):
        return f"PDF document, version {m[1].decode()}", "application/pdf"
    kind = _text_kind(data)
    if kind == "data":
        return kind, "application/octet-stream"
    text = data.decode("utf-8")
    if m := re.match(r"#! *(\S+)(?: +(\S+))?", text):
        name = posixpath.basename(m[2] if m[1].endswith("/env") and m[2] else m[1])
        shown = {"sh": "POSIX shell", "bash": "Bourne-Again shell", "dash": "POSIX shell"}.get(
            name, "Python" if name.startswith("python") else f"a {m[1]}")
        mime = "text/x-shellscript" if "shell" in shown else "text/x-script.python" if shown == "Python" else "text/plain"
        return f"{shown} script, {kind} executable", mime
    if text.lstrip()[:1] in ("{", "["):
        try:
            json.loads(text)
            return "JSON text data", "application/json"
        except ValueError:
            pass
    if re.search(r"^(import \w|from [\w.]+ import |def \w+\(.*:$|class \w+.*:$)", text, re.M):
        return f"Python script, {kind} executable", "text/x-script.python"
    rows = [len(row.split(",")) for row in text.splitlines()]
    if len(rows) > 1 and rows[0] > 1 and len(set(rows)) == 1:
        return "CSV text", "text/csv"
    return kind, "text/plain"


@command("file")
def file(sh: Shell, argv: list[str], stdin: str) -> Output:
    """It reads a file's first bytes to name its kind: that is not counted as reading the file."""
    opts, args = options("file", argv[1:], "bLksNi", "", {"brief": "b", "mime-type": "mime", "mime": "i", "dereference": "L"})
    if not args:
        return Output("", "Usage: file [-bLks] [--mime-type] file ...\n", 1)
    width = 0 if has(opts, "b", "N") else max(len(a) for a in args) + 1
    out = []
    for a in args:
        path = sh.world.norm(a, sh.cwd)
        if a == "-":
            kind, mime = describe(as_bytes(stdin))
        elif sh.world.is_dir(path):
            kind, mime = ("sticky, directory" if path == "/tmp" else "directory"), "inode/directory"
        elif sh.world.is_file(path):
            kind, mime = describe(as_bytes(sh.world.files[path]))
        elif sh.world.exists(path):
            kind, mime = "character special (1/3)", "inode/chardevice"
        else:
            kind = mime = f"cannot open `{a}' (No such file or directory)"
        if has(opts, "mime") or has(opts, "i") and kind.startswith("cannot"):
            kind = mime
        elif has(opts, "i"):
            charset = "binary" if not mime.startswith(("text/", "application/json")) else "us-ascii" if kind.isascii() else "utf-8"
            kind = f"{mime}; charset={charset}"
        name = "" if has(opts, "b") else f"{'/dev/stdin' if a == '-' else a}:".ljust(width) + " "
        out.append(f"{name}{kind}\n")
    return Output("".join(out))


# ------------------------------------------------------------------------------------ dumps


def _number(text: str) -> int:
    try:
        return int(text, 8 if re.fullmatch(r"0[0-7]+", text) else 0)
    except ValueError:
        raise ToolError(f"invalid number '{text}'") from None


def _printable(data: bytes) -> str:
    return "".join(chr(b) if 32 <= b < 127 else "." for b in data)


def _one_input(sh: Shell, files: list[str], stdin: str, cmd: str) -> tuple[bytes, str]:
    found, errors = inputs(sh, files, stdin, cmd)
    return as_bytes("".join(t for _, t in found)), errors


@command("xxd")
def xxd(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = [a if not re.fullmatch(r"-(len|seek|cols|plain|ps|postscript|upper|groupsize)", a) else
            {"-len": "-l", "-seek": "-s", "-cols": "-c", "-upper": "-u", "-groupsize": "-g"}.get(a, "-p") for a in argv[1:]]
    opts, files = options("xxd", args, "pua", "lscg")
    if len(files) > 1:
        raise Unsupported("xxd with an output file")
    data, errors = _one_input(sh, files, stdin, "xxd")
    if errors:
        return Output("", f"xxd: {files[0]}: {errors.rsplit(': ', 1)[-1]}", 2)
    skip = _number(value(opts, "s", "0"))
    skip = max(len(data) + skip, 0) if skip < 0 else skip
    data = data[skip:]
    if value(opts, "l") is not None:
        data = data[:_number(value(opts, "l"))]
    if has(opts, "a"):
        raise Unsupported("xxd -a")
    pair = "{:02X}" if has(opts, "u") else "{:02x}"
    cols = _number(value(opts, "c", "30" if has(opts, "p") else "16"))
    if has(opts, "p"):
        text = "".join(pair.format(b) for b in data)
        return Output("".join(text[i:i + 2 * cols] + "\n" for i in range(0, len(text), 2 * cols)))
    group = _number(value(opts, "g", "2")) or cols
    width = cols * 2 + (cols - 1) // group
    rows = []
    for i in range(0, len(data), cols):
        row = data[i:i + cols]
        shown = " ".join("".join(pair.format(b) for b in row[j:j + group]) for j in range(0, len(row), group))
        rows.append(f"{skip + i:08x}: {shown.ljust(width)}  {_printable(row)}\n")
    return Output("".join(rows))


OD_NAMES = {0: "\\0", 7: "\\a", 8: "\\b", 9: "\\t", 10: "\\n", 11: "\\v", 12: "\\f", 13: "\\r"}
OD_A = ("nul soh stx etx eot enq ack bel bs ht nl vt ff cr so si dle dc1 dc2 dc3 dc4 nak syn etb can em sub esc fs gs rs us sp"
        .split())


def _od_cells(data: bytes, kind: str, size: int) -> tuple[list[str], int]:
    """The cells of one line, and their width (the space before each included)."""
    if kind == "c":
        return [OD_NAMES.get(b) or (chr(b) if 32 <= b < 127 else f"{b:03o}") for b in data], 4
    if kind == "a":
        return [OD_A[b & 127] if b & 127 < 33 else "del" if b & 127 == 127 else chr(b & 127) for b in data], 4
    numbers = [int.from_bytes(data[i:i + size].ljust(size, b"\0"), "little") for i in range(0, len(data), size)]
    digits = {"x": size * 2, "o": {1: 3, 2: 6, 4: 11, 8: 22}[size]}[kind]
    return [f"{n:0{digits}{kind}}" for n in numbers], digits + 1


@command("od")
def od(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("od", argv[1:], "bcdoxsiav", "AtNjw", {"address-radix=": "A", "format=": "t", "read-bytes=": "N",
                                                               "skip-bytes=": "j", "output-duplicates": "v", "width=": "w"})
    kinds: list[tuple[str, int, bool]] = []
    old = {"b": ("o", 1), "c": ("c", 1), "d": ("u", 2), "o": ("o", 2), "x": ("x", 2), "s": ("d", 2), "i": ("d", 4), "a": ("a", 1)}
    for k, v in opts:
        if k in old:
            kinds.append((*old[k], False))
        elif k == "t":
            for m in re.finditer(r"([acduox])([1248CSIL]?)(z?)|(.)", v):
                if m[4]:
                    raise Unsupported(f"od -t {v}")
                size = {"C": 1, "S": 2, "I": 4, "L": 8, "": 1 if m[1] in "ac" else 4}.get(m[2]) or int(m[2])
                kinds.append((m[1], size, bool(m[3])))
    kinds = kinds or [("o", 2, False)]
    if len(kinds) > 1 or any(k in "ud" for k, _, _ in kinds):
        raise Unsupported("od with several formats, or a decimal one")
    data, errors = _one_input(sh, files, stdin, "od")
    skip = _number(value(opts, "j", "0"))
    if skip > len(data):
        return Output("", errors + "od: cannot skip past end of combined input\n", 1)
    data = data[skip:]
    if value(opts, "N") is not None:
        data = data[:_number(value(opts, "N"))]
    radix = value(opts, "A", "o")
    address = {"o": "{:07o}", "d": "{:07d}", "x": "{:06x}", "n": ""}.get(radix[:1])
    if address is None:
        return Output("", f"od: invalid output address radix '{radix}'; it must be one character from [doxn]\n", 1)
    per_line = int(value(opts, "w", "16"))
    kind, size, text = kinds[0]
    out, last, skipping = [], None, False
    for i in range(0, len(data), per_line):
        row = data[i:i + per_line]
        if row == last and len(row) == per_line and not has(opts, "v"):
            out.append("" if skipping else "*\n")
            skipping = True
            continue
        last, skipping = row, False
        cells, width = _od_cells(row, kind, size)
        line = address.format(skip + i) + "".join(c.rjust(width) for c in cells)
        if text:
            line = line.ljust(len(address.format(skip)) + width * (per_line // size)) + f"  >{_printable(row)}<"
        out.append(line + "\n")
    if radix[:1] != "n" and (data or not errors):
        out.append(address.format(skip + len(data)) + "\n")
    return Output("".join(out), errors, 1 if errors else 0)


@command("hexdump", "hd")
def hexdump(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("hexdump", argv[1:], "Cv", "ns", {"canonical": "C", "length=": "n", "skip=": "s"})
    if argv[0] == "hexdump" and not has(opts, "C"):
        raise Unsupported("hexdump without -C")
    data, errors = _one_input(sh, files, stdin, "hexdump")
    skip = _number(value(opts, "s", "0"))
    data = data[skip:]
    if value(opts, "n") is not None:
        data = data[:_number(value(opts, "n"))]
    out, last, skipping = [], None, False
    for i in range(0, len(data), 16):
        row = data[i:i + 16]
        if row == last and len(row) == 16 and not has(opts, "v"):
            out.append("" if skipping else "*\n")
            skipping = True
            continue
        last, skipping = row, False
        left, right = (" ".join(f"{b:02x}" for b in part) for part in (row[:8], row[8:]))
        out.append(f"{skip + i:08x}  {left:<23}  {right:<23}  |{_printable(row)}|\n")
    if data:
        out.append(f"{skip + len(data):08x}\n")
    return Output("".join(out), errors, 1 if errors else 0)


@command("strings")
def strings(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("strings", argv[1:], "#af", "nt", {"all": "a", "bytes=": "n"})
    if has(opts, "f", "t"):
        raise Unsupported("strings -f or -t")
    n = int(value(opts, "n") or value(opts, "#") or 4)
    data, errors = _one_input(sh, files, stdin, "strings")
    found = re.findall(rb"[\t\x20-\x7e]{%d,}" % n, data)
    return Output("".join(f.decode() + "\n" for f in found), errors, 1 if errors else 0)


# ------------------------------------------------------------------------------------ cmp, diff


@command("cmp")
def cmp(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("cmp", argv[1:], "slb", "n", {"silent": "s", "quiet": "s", "verbose": "l", "bytes=": "n", "print-bytes": "b"})
    if has(opts, "b") or len(files) > 2:
        raise Unsupported("cmp -b, or with offsets")
    if not files:
        return Output("", "cmp: missing operand after 'cmp'\ncmp: Try 'cmp --help' for more information.\n", 2)
    names = [*files, "-"][:2]
    found, errors = inputs(sh, names, stdin, "cmp")
    if errors:
        return Output("", "" if has(opts, "s") else errors, 2)
    a, b = (as_bytes(t) for _, t in found)
    if value(opts, "n") is not None:
        a, b = a[:int(value(opts, "n"))], b[:int(value(opts, "n"))]
    if a == b:
        return Output()
    if has(opts, "s"):
        return Output(status=1)
    shorter = min(len(a), len(b))
    differing = [i for i in range(shorter) if a[i] != b[i]]
    end = ""
    if len(a) != len(b):
        name = names[0] if len(a) < len(b) else names[1]
        if not shorter:
            end = f"cmp: EOF on ‘{name}’ which is empty\n"
        else:
            lines = a[:shorter].count(b"\n")
            whole = a[shorter - 1:shorter] == b"\n"
            where = f", line {lines}" if whole else f", in line {lines + 1}"
            end = f"cmp: EOF on ‘{name}’ after byte {shorter}{'' if has(opts, 'l') else where}\n"
    if has(opts, "l"):
        width = len(str(shorter))
        return Output("".join(f"{i + 1:{width}d} {a[i]:3o} {b[i]:3o}\n" for i in differing), end, 1)
    if not differing:
        return Output("", end, 1)
    at = differing[0]
    line = a[:at].count(b"\n") + 1
    return Output(f"{names[0]} {names[1]} differ: byte {at + 1}, line {line}\n", "", 1)


def edits(a: list[str], b: list[str]) -> list[tuple[int, int, int, int]]:
    """The changes that turn `a` into `b`, as few lines as can be: (from, to) in `a`, (from, to) in `b`."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    x, y = a[start:len(a) - end], b[start:len(b) - end]
    if len(x) * len(y) > 4_000_000:
        return [(start, len(a) - end, start, len(b) - end)]
    common = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    for i in range(len(x) - 1, -1, -1):
        for j in range(len(y) - 1, -1, -1):
            common[i][j] = common[i + 1][j + 1] + 1 if x[i] == y[j] else max(common[i + 1][j], common[i][j + 1])
    out, i, j = [], 0, 0
    while i < len(x) or j < len(y):
        i0, j0 = i, j
        while (i < len(x) or j < len(y)) and not (i < len(x) and j < len(y) and x[i] == y[j]):
            if i < len(x) and (j == len(y) or common[i + 1][j] >= common[i][j + 1]):
                i += 1
            else:
                j += 1
        if (i, j) != (i0, j0):
            out.append((start + i0, start + i, start + j0, start + j))
        while i < len(x) and j < len(y) and x[i] == y[j]:
            i, j = i + 1, j + 1
    return out


def _name(text: str) -> str:
    return text if re.fullmatch(r"[\w@%+=:,./~-]+", text, re.ASCII) else f"'{text}'"


DIFF_LONGS = {"unified": "u", "unified=": "U", "brief": "q", "recursive": "r", "report-identical-files": "s", "new-file": "N",
              "ignore-case": "i", "ignore-all-space": "w", "ignore-space-change": "b", "ignore-blank-lines": "B",
              "color": "color", "color=": "color", "text": "a", "strip-trailing-cr": "cr", "minimal": "d"}


@command("diff")
def diff(sh: Shell, argv: list[str], stdin: str) -> Output:
    opts, files = options("diff", argv[1:], "uqrsNiwbad", "U", DIFF_LONGS)
    if len(files) != 2:
        what = "missing operand after" if len(files) < 2 else "extra operand"
        return Output("", f"diff: {what} '{(files or ['diff'])[-1]}'\ndiff: Try 'diff --help' for more information.\n", 2)
    world = sh.world
    context = int(value(opts, "U", "3")) if has(opts, "u", "U") else None
    flags = " ".join(argv[1:-2])
    out, errors = [], []
    stamp = world.start_time.strftime("%Y-%m-%d %H:%M:%S.000000000 +0000")

    def same(line: str) -> str:
        line = line.lower() if has(opts, "i") else line
        if has(opts, "w"):
            return re.sub(r"\s", "", line.rstrip("\n"))
        return re.sub(r"\s+", " ", line).rstrip() if has(opts, "b") else line

    def text_of(name: str, path: str) -> str:
        return stdin if name == "-" else world.read(path) if world.exists(path) else ""

    def compare(left: str, right: str, header: bool) -> int:
        texts = [text_of(n, world.norm(n, sh.cwd)) for n in (left, right)]
        if texts[0] == texts[1]:
            if has(opts, "s"):
                out.append(f"Files {_name(left)} and {_name(right)} are identical\n")
            return 0
        if any("\0" in t for t in texts) and not has(opts, "a"):
            out.append(f"{'Files' if has(opts, 'q') else 'Binary files'} {_name(left)} and {_name(right)} differ\n")
            return 1
        a, b = (re.findall(r"[^\n]*\n|[^\n]+", t) for t in texts)
        changes = edits([same(line) for line in a], [same(line) for line in b])
        if not changes:
            return 0
        if has(opts, "q"):
            out.append(f"Files {_name(left)} and {_name(right)} differ\n")
            return 1
        if header:
            out.append(" ".join(["diff", *([flags] if flags else []), _name(left), _name(right)]) + "\n")
        out.append(_unified(a, b, changes, left, right, stamp, context) if context is not None else _normal(a, b, changes))
        return 1

    def folders(left: str, right: str) -> int:
        worst = 0
        names = [set(world.listdir(world.norm(n, sh.cwd))) for n in (left, right)]
        for name in sorted(names[0] | names[1]):
            pair = [f"{d.rstrip('/')}/{name}" for d in (left, right)]
            paths = [world.norm(p, sh.cwd) for p in pair]
            kinds = ["directory" if world.is_dir(p) else "regular file" for p in paths]
            if not (name in names[0] and name in names[1]) and not has(opts, "N"):
                out.append(f"Only in {_name(left if name in names[0] else right)}: {_name(name)}\n")
                worst = max(worst, 1)
            elif all(world.is_dir(p) or not world.exists(p) for p in paths):
                if not all(world.exists(p) for p in paths):
                    raise Unsupported("diff -N with a missing directory")
                if has(opts, "r"):
                    worst = max(worst, folders(*pair))
                else:
                    out.append(f"Common subdirectories: {pair[0]} and {pair[1]}\n")
            elif any(world.is_dir(p) for p in paths):
                out.append(f"File {pair[0]} is a {kinds[0]} while file {pair[1]} is a {kinds[1]}\n")
                worst = max(worst, 1)
            else:
                worst = max(worst, compare(*pair, header=True))
        return worst

    names = list(files)
    paths = [world.norm(n, sh.cwd) for n in names]
    missing = [n for n, p in zip(names, paths) if n != "-" and not world.exists(p)]
    if missing:
        errors = [f"diff: {n}: No such file or directory\n" for n in missing]
        return Output("", "".join(errors), 2)
    directory = [n != "-" and world.is_dir(p) for n, p in zip(names, paths)]
    if all(directory):
        status = folders(*names)
    else:
        for k in (0, 1):
            if directory[k]:  # a file against a directory: the file of that name in it
                names[k] = f"{names[k].rstrip('/')}/{posixpath.basename(names[1 - k])}"
                if not world.is_file(world.norm(names[k], sh.cwd)):
                    return Output("", f"diff: {names[k]}: No such file or directory\n", 2)
        status = compare(*names, header=False)
    return Output("".join(out), "".join(errors), status)


def _whole(line: str) -> str:
    return line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"


def _normal(a: list[str], b: list[str], changes: list[tuple[int, int, int, int]]) -> str:
    def span(i: int, j: int) -> str:
        return str(i + 1) if j == i + 1 else f"{i + 1},{j}"

    out = []
    for i, i2, j, j2 in changes:
        if i == i2:
            out.append(f"{i}a{span(j, j2)}\n")
        elif j == j2:
            out.append(f"{span(i, i2)}d{j}\n")
        else:
            out.append(f"{span(i, i2)}c{span(j, j2)}\n")
        out += [f"< {_whole(line)}" for line in a[i:i2]]
        out += ["---\n"] if i < i2 and j < j2 else []
        out += [f"> {_whole(line)}" for line in b[j:j2]]
    return "".join(out)


def _unified(a: list[str], b: list[str], changes: list[tuple[int, int, int, int]], left: str, right: str, stamp: str,
             context: int) -> str:
    def span(i: int, j: int) -> str:
        return f"{i if i == j else i + 1}" + ("" if j == i + 1 else f",{j - i}")

    out = [f"--- {left}\t{stamp}\n+++ {right}\t{stamp}\n"]
    hunks: list[list[tuple[int, int, int, int]]] = []
    for c in changes:
        if hunks and c[0] - hunks[-1][-1][1] <= 2 * context:
            hunks[-1].append(c)
        else:
            hunks.append([c])
    for hunk in hunks:
        i0, j0 = max(hunk[0][0] - context, 0), max(hunk[0][2] - context, 0)
        i1, j1 = min(hunk[-1][1] + context, len(a)), min(hunk[-1][3] + context, len(b))
        out.append(f"@@ -{span(i0, i1)} +{span(j0, j1)} @@\n")
        at = i0
        for i, i2, j, j2 in hunk:
            out += [f" {_whole(line)}" for line in a[at:i]]
            out += [f"-{_whole(line)}" for line in a[i:i2]]
            out += [f"+{_whole(line)}" for line in b[j:j2]]
            at = i2
        out += [f" {_whole(line)}" for line in a[at:i1]]
    return "".join(out)


# ------------------------------------------------------------------------------------ checksums


@command("md5sum", "sha1sum", "sha256sum", "sha512sum")
def checksum(sh: Shell, argv: list[str], stdin: str) -> Output:
    cmd = argv[0]
    opts, files = options(cmd, argv[1:], "bct", "", {"binary": "b", "text": "t", "check": "c", "quiet": "quiet", "status": "status"})
    new = getattr(hashlib, cmd.removesuffix("sum"))
    found, errors = inputs(sh, files, stdin, cmd)
    if not has(opts, "c"):
        mark = "*" if has(opts, "b") else " "
        return Output("".join(f"{new(as_bytes(t)).hexdigest()} {mark}{n}\n" for n, t in found), errors, 1 if errors else 0)
    out, failed, missing = [], 0, 0
    for name, text in found:
        if not text:
            errors += f"{cmd}: {name}: no properly formatted {cmd.removesuffix('sum').upper()} checksum lines found\n"
        for line in lines_of(text):
            m = re.fullmatch(r"([0-9a-fA-F]+) [ *](.+)", line)
            if not m:
                raise Unsupported(f"{cmd} -c with such a line")
            try:
                good = new(as_bytes(sh.world.read(sh.world.norm(m[2], sh.cwd)))).hexdigest() == m[1].lower()
            except ToolError:
                errors += f"{cmd}: {m[2]}: No such file or directory\n"
                out.append(f"{m[2]}: FAILED open or read\n")
                missing += 1
                continue
            failed += not good
            if not good or not has(opts, "quiet"):
                out.append(f"{m[2]}: {'OK' if good else 'FAILED'}\n")
    if missing:
        errors += f"{cmd}: WARNING: {missing} listed file{'s' * (missing > 1)} could not be read\n"
    if failed:
        errors += f"{cmd}: WARNING: {failed} computed checksum{'s' * (failed > 1)} did NOT match\n"
    return Output("" if has(opts, "status") else "".join(out), errors, 1 if errors else 0)
