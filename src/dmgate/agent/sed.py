"""GNU sed for the simulated shell. `sed -i` writes through the world, so an edit of a state file is
tracked. Not supported, and said so: `w`, `r` and `e` (files and commands from a script), `-s`, `-z`."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from dmgate.agent.commands import as_lines, command
from dmgate.agent.regex import compile_regex
from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output, ToolError

Address = int | str | re.Pattern[str] | tuple[int, int]  # a line, "$", a pattern, or first~step


@dataclass
class Cmd:
    op: str
    first: Address | None = None
    last: Address | None = None
    plus: int | None = None  # `first,+N`
    negate: bool = False
    block: list[Cmd] = field(default_factory=list)
    text: str = ""
    regex: re.Pattern[str] | None = None
    flags: str = ""
    active: bool = False
    until: int = 0


class Script:
    def __init__(self, text: str, extended: bool):
        self.s, self.i, self.extended = text, 0, extended
        self.last_regex: re.Pattern[str] | None = None

    def fail(self, why: str) -> ToolError:
        return ToolError(f"-e expression #1, char {self.i}: {why}")

    def parse(self, inside: bool = False) -> list[Cmd]:
        cmds = []
        while True:
            while self.s[self.i:self.i + 1] and self.s[self.i] in " \t\n;":
                self.i += 1
            if self.i >= len(self.s):
                if inside:
                    raise self.fail("unmatched `{'")
                return cmds
            if self.s[self.i] == "#":
                end = self.s.find("\n", self.i)
                self.i = len(self.s) if end < 0 else end
                continue
            if self.s[self.i] == "}":
                if not inside:
                    raise self.fail("unexpected `}'")
                self.i += 1
                return cmds
            cmds.append(self.one())

    def until(self, delim: str) -> str:
        """The text up to the delimiter; `\\n` stays, and an escaped delimiter loses its backslash."""
        out = []
        while self.i < len(self.s) and self.s[self.i] != delim:
            c = self.s[self.i]
            if c == "\\" and self.i + 1 < len(self.s):
                nxt = self.s[self.i + 1]
                out.append(nxt if nxt == delim else "\\" + nxt)
                self.i += 2
                continue
            if c == "[" and delim != "[":  # a delimiter in brackets is a character
                m = re.match(r"\[\^?\]?[^\]\n]*\]", self.s[self.i:])
                if m and delim in m[0]:
                    out.append(m[0])
                    self.i += m.end()
                    continue
            out.append(c)
            self.i += 1
        if self.i >= len(self.s):
            raise self.fail("unterminated address regex")
        self.i += 1
        return "".join(out)

    def regex(self, text: str, ignore_case: bool = False) -> re.Pattern[str]:
        if text:
            self.last_regex = compile_regex(text, extended=self.extended, ignore_case=ignore_case)
        if self.last_regex is None:
            raise self.fail("no previous regular expression")
        return self.last_regex

    def address(self) -> Address | None:
        m = re.match(r"(\d+)(?:~(\d+))?", self.s[self.i:])
        if m:
            self.i += m.end()
            return (int(m[1]), int(m[2])) if m[2] else int(m[1])
        c = self.s[self.i:self.i + 1]
        if c == "$":
            self.i += 1
            return "$"
        if c in ("/", "\\") and c:
            self.i += 1
            if c == "\\":
                c = self.s[self.i]
                self.i += 1
            text = self.until(c)
            ignore = self.s[self.i:self.i + 1] == "I"
            self.i += ignore
            return self.regex(text, ignore)
        return None

    def one(self) -> Cmd:
        cmd = Cmd("", self.address())
        if cmd.first is not None and self.s[self.i:self.i + 1] == ",":
            self.i += 1
            if m := re.match(r"\+(\d+)", self.s[self.i:]):
                cmd.plus = int(m[1])
                self.i += m.end()
            else:
                cmd.last = self.address()
                if cmd.last is None:
                    raise self.fail("unexpected `,'")
                if isinstance(cmd.last, tuple):
                    raise Unsupported("sed first,~N")
        while self.s[self.i:self.i + 1] and self.s[self.i] in " \t!":
            cmd.negate = cmd.negate or self.s[self.i] == "!"
            self.i += 1
        if self.i >= len(self.s):
            raise self.fail("missing command")
        c = cmd.op = self.s[self.i]
        self.i += 1
        if cmd.first == 0 and not isinstance(cmd.last, re.Pattern):
            raise self.fail("invalid usage of line address 0")
        if c == "{":
            cmd.block = self.parse(inside=True)
        elif c == "s":
            delim = self.s[self.i]
            self.i += 1
            pattern = self.until(delim)
            cmd.text = self.until(delim)
            cmd.flags = re.match(r"[gpiImMe0-9]*", self.s[self.i:])[0]
            self.i += len(cmd.flags)
            if set(cmd.flags) & set("mMe") or self.s[self.i:self.i + 1] == "w":
                raise Unsupported("sed s///m, e or w")
            cmd.regex = self.regex(pattern, "i" in cmd.flags.lower())
            groups = [int(d) for d in re.findall(r"\\(\d)", cmd.text.replace("\\\\", ""))]
            if max(groups, default=0) > cmd.regex.groups:
                raise self.fail(f"invalid reference \\{max(groups)} on `s' command's RHS")
        elif c == "y":
            delim = self.s[self.i]
            self.i += 1
            a, b = (_plain(self.until(delim)) for _ in range(2))
            if len(a) != len(b):
                raise self.fail("strings for `y' command are different lengths")
            cmd.flags, cmd.text = a, b
        elif c in "aic":
            rest = self.s[self.i:]
            m = re.match(r"[ \t]*\\\n[ \t]*|[ \t]*\\(?=[ \t])|[ \t]*", rest)
            self.i += m.end()
            end = re.compile(r"(?<!\\)\n|\Z").search(self.s, self.i)
            cmd.text = re.sub(r"\\(.)", r"\1", self.s[self.i:end.start()], flags=re.S)
            self.i = end.end()
            if not cmd.text:
                raise self.fail("expected \\ after `a', `c' or `i'")
            return cmd
        elif c in ":bt":
            m = re.match(r"[ \t]*([^;\n}]*)", self.s[self.i:])
            cmd.text = m[1].strip()
            self.i += m.end()
        elif c in "qQ":
            m = re.match(r"[ \t]*(\d*)", self.s[self.i:])
            cmd.text = m[1]
            self.i += m.end()
        elif c not in "pdDPnNhHgGx=lz" or c in "lz":
            if c in "rRwWeFlzTv":
                raise Unsupported(f"sed command `{c}'")
            raise self.fail(f"unknown command: `{c}'")
        while self.s[self.i:self.i + 1] in (" ", "\t"):
            self.i += 1
        if self.s[self.i:self.i + 1] not in ("", "\n", ";", "}", "#") and c != "{":
            raise self.fail("extra characters after command" if c != "s" else "unknown option to `s'")
        return cmd


def _plain(text: str) -> str:
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m[1], m[1]), text)


def _replacement(text: str, m: re.Match[str]) -> str:
    out: list[str] = []
    case, once = "", ""  # \U, \L until \E; \u, \l for one character

    def add(piece: str) -> None:
        nonlocal once
        piece = piece.upper() if case == "U" else piece.lower() if case == "L" else piece
        if once and piece:
            piece = (piece[0].upper() if once == "u" else piece[0].lower()) + piece[1:]
            once = ""
        out.append(piece)

    i = 0
    while i < len(text):
        c = text[i]
        if c == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            i += 2
            if nxt.isdigit():
                add(m[int(nxt)] or "")
            elif nxt in "ULE":
                case = nxt if nxt != "E" else ""
            elif nxt in "ul":
                once = nxt
            else:
                add({"n": "\n", "t": "\t"}.get(nxt, nxt))
            continue
        i += 1
        add(m[0] if c == "&" else c)
    return "".join(out)


class Quit(Exception):
    pass


class Editor:
    """One run over a stream of lines."""

    def __init__(self, cmds: list[Cmd], quiet: bool):
        self.cmds, self.quiet = cmds, quiet
        self.hold = ""

    def run(self, text: str) -> tuple[str, int]:
        self.lines = as_lines(text)
        self.out: list[tuple[str, bool]] = []  # a text and whether a newline ends it
        self.at = 0
        self.status = 0
        self.stopped = False
        self.queue: list[str] = []
        self.space: str | None = None
        restart = False
        try:
            while restart or self.at < len(self.lines):
                if not restart:
                    self.space = self.next_line()
                self.changed = False
                restart = self.cycle()
                if not restart:
                    self.end_cycle()
                self.flush()
        except Quit:
            self.flush()
        parts = []
        for k, (line, ended) in enumerate(self.out):
            parts.append(line + ("\n" if ended or k < len(self.out) - 1 else ""))
        return "".join(parts), self.status

    def next_line(self) -> str:
        line = self.lines[self.at]
        self.at += 1
        self.ended = line.endswith("\n")
        return line.rstrip("\n") if self.ended else line

    def end_cycle(self) -> None:
        if not self.quiet and self.space is not None:
            self.out.append((self.space, self.ended))

    def flush(self) -> None:
        self.out += [(t, True) for t in self.queue]
        self.queue = []

    def cycle(self) -> bool:
        """True when the next cycle starts without reading a line (`D`)."""
        result = self.execute(self.cmds)
        while result and result.startswith(":"):
            label = result[1:]
            if not label:
                return False
            at = next((k for k, c in enumerate(self.cmds) if c.op == ":" and c.text == label), None)
            if at is None:
                raise Unsupported("sed branch to a label in a block")
            result = self.execute(self.cmds[at + 1:])
        if result == "d":
            self.space = None
        return result == "D"

    def matches(self, a: Address) -> bool:
        if a == "$":
            return self.at == len(self.lines)
        if isinstance(a, tuple):
            return self.at == a[0] if not a[1] else self.at >= a[0] and (self.at - a[0]) % a[1] == 0
        if isinstance(a, int):
            return self.at == a
        return a.search(self.space) is not None

    def selected(self, c: Cmd) -> bool:
        if c.first is None:
            return True
        if c.last is None and c.plus is None:
            return self.matches(c.first)
        if c.first == 0 and self.at == 1 and not c.active and not c.until:
            c.active, c.until = True, -1
        if c.active:
            if c.plus is not None:
                c.active = self.at < c.until
                return True
            if isinstance(c.last, int) and self.at > c.last:
                c.active = False
                return self.matches(c.first)
            c.active = not self.matches(c.last)
            return True
        if c.first != 0 and self.matches(c.first):
            if c.plus is not None:
                c.until = self.at + c.plus
                c.active = c.plus > 0
            else:
                c.active = not (isinstance(c.last, int) and c.last <= self.at) and not (c.last == "$" and self.at == len(self.lines))
            return True
        return False

    def execute(self, cmds: list[Cmd]) -> str | None:
        """What ended the list early: "d", "D" or ":label"."""
        for c in cmds:
            if self.selected(c) == c.negate:
                continue
            op = c.op
            if op == "{":
                if result := self.execute(c.block):
                    return result
            elif op == "s":
                self.substitute(c)
            elif op == "y":
                self.space = self.space.translate(str.maketrans(c.flags, c.text))
            elif op == "p":
                self.out.append((self.space, self.ended))
            elif op == "P":
                self.out.append((self.space.split("\n", 1)[0], True))
            elif op == "d":
                return "d"
            elif op == "D":
                if "\n" not in self.space:
                    return "d"
                self.space = self.space.split("\n", 1)[1]
                return "D"
            elif op == "=":
                self.out.append((str(self.at), True))
            elif op in "aic":
                if op == "a":
                    self.queue.append(c.text)
                elif op == "i":
                    self.out.append((c.text, True))
                else:
                    if c.last is None and c.plus is None or not c.active or c.negate:
                        self.out.append((c.text, True))
                    return "d"
            elif op in "nN":
                if self.at >= len(self.lines):
                    if not self.quiet:
                        self.end_cycle()
                    raise Quit
                if op == "n":
                    self.end_cycle()
                    self.flush()
                    self.space = self.next_line()
                else:
                    self.flush()
                    self.space += "\n" + self.next_line()
            elif op in "hHgGx":
                if op == "h":
                    self.hold = self.space
                elif op == "H":
                    self.hold += "\n" + self.space
                elif op == "g":
                    self.space = self.hold
                elif op == "G":
                    self.space += "\n" + self.hold
                else:
                    self.space, self.hold = self.hold, self.space
            elif op in "qQ":
                self.status, self.stopped = int(c.text or 0), True
                if op == "q":
                    self.ended = True
                    self.end_cycle()
                raise Quit
            elif op == "b" or op == "t" and self.changed:
                self.changed = self.changed and op == "b"
                return f":{c.text}"
        return None

    def substitute(self, c: Cmd) -> None:
        nth = int(re.search(r"\d+", c.flags)[0]) if re.search(r"\d", c.flags) else 1
        count, last_end, out, at = 0, -1, [], 0
        for m in c.regex.finditer(self.space):
            if m.start() == m.end() == last_end:  # no empty match right after one
                continue
            count += 1
            last_end = m.end()
            if count < nth or count > nth and "g" not in c.flags:
                continue
            out += [self.space[at:m.start()], _replacement(c.text, m)]
            at = m.end()
        if not out:
            return
        self.space = "".join(out) + self.space[at:]
        self.changed = True
        if "p" in c.flags:
            self.out.append((self.space, self.ended))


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
        elif a in ("-e", "--expression"):
            i += 1
            if i >= len(args):
                return Output("", "sed: option requires an argument -- 'e'\n", 1)
            scripts.append(args[i])
        elif a.startswith("--expression="):
            scripts.append(a.split("=", 1)[1])
        elif a.startswith("--in-place"):
            inplace = a.partition("=")[2]
        elif m := re.fullmatch(r"-([nEru]*)([ie])?(.*)", a) if len(a) > 1 and a != "--" else None:
            quiet = quiet or "n" in m[1]
            extended = extended or "E" in m[1] or "r" in m[1]
            if m[2] == "i":
                inplace = m[3]
            elif m[2] == "e":
                i += not m[3]
                scripts.append(m[3] or args[i])
            elif m[3]:
                raise Unsupported(f"sed -{m[3][0]}")
        elif a != "--":
            files.append(a)
        i += 1
    if not scripts and files:
        scripts.append(files.pop(0))
    if not scripts:
        return Output("", "Usage: sed [OPTION]... {script-only-if-no-other-script} [input-file]...\n", 1)
    source = "\n".join(scripts)
    if inplace is not None and not files:
        Script(source, extended).parse()
        return Output("", "sed: no input files\n", 1)
    errors, status, texts = [], 0, []
    for f in files if files else ["-"]:
        if f == "-" and inplace is None:
            texts.append(stdin)
            continue
        path = sh.world.norm(f, sh.cwd)
        if inplace is not None:
            sh.world.wrote(path)
        if sh.world.is_dir(path):
            status = 4
            if inplace is None:
                errors.append(f"sed: read error on {f}: Is a directory\n")
                break
            errors.append(f"sed: couldn't edit {f}: not a regular file\n")
            continue
        try:
            text = sh.world.read(path)
        except ToolError:
            errors.append(f"sed: can't read {f}: No such file or directory\n")
            status = 2
            continue
        if inplace is None:
            texts.append(text)
            continue
        editor = Editor(Script(source, extended).parse(), quiet)
        new, quit_status = editor.run(text)
        if inplace:
            backup = inplace.replace("*", f.rsplit("/", 1)[-1]) if "*" in inplace else path.rsplit("/", 1)[-1] + inplace
            sh.world.write(sh.world.norm(backup, path.rsplit("/", 1)[0] or "/"), text)
        sh.world.write(path, new)
        status = status or quit_status
        if editor.stopped:  # `q` ends the run: the files after this one stay as they are
            break
    if inplace is not None:
        return Output("", "".join(errors), status)
    texts = [t for t in texts if t]
    joined = "".join(t + ("\n" if not t.endswith("\n") and k < len(texts) - 1 else "") for k, t in enumerate(texts))
    out, quit_status = Editor(Script(source, extended).parse(), quiet).run(joined)
    return Output(out, "".join(errors), quit_status or status)
