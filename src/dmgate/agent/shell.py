"""A small POSIX shell over a simulated world: our own lexer, parser and interpreter.

It covers what agents type: lists (`;`, `&&`, `||`), pipelines, redirections (including here-docs
and `2>&1`), `for`, `while`/`until` (with `read`), `if`, groups and subshells, variables, `$(...)`
and backticks, arithmetic, brace expansion, globs over the virtual filesystem, `set -e` and `pipefail`,
and `bash -c` / `sh script` nesting. `tests/test_against_bash.py` holds it to the real bash.
Commands come from the world (the task's CLIs), the shell's builtins and `commands` (coreutils, jq).
A command it does not know answers as a minimal container would ("command not found") and is
counted as unsupported; so is a construct it does not parse (`case`, functions). It shares no code
with the gate's resolver (`dmgate.effects.shell`, which parses with tree-sitter).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dmgate.agent.world import Output, ToolError, World

MAX_STEPS = 20000  # commands run in one tool call (stops runaway loops)
MAX_DEPTH = 16  # nesting of command substitution, bash -c, xargs


class ParseError(Exception):
    pass


class Jump(Exception):
    """Unwinds the shell (`exit`, `break`, `continue`), carrying the output produced on the way."""

    stdout = ""
    stderr = ""


class ShellExit(Jump):
    def __init__(self, status: int):
        self.status = status


class LoopJump(Jump):
    def __init__(self, kind: str, levels: int):
        self.kind, self.levels = kind, levels


class Unsupported(Exception):
    """A command, option or construct the simulator does not cover."""


# ---------------------------------------------------------------------------------------- lexing

OPERATORS = sorted(["&&", "||", ";;", ">>", "<<<", "<<-", "<<", "&>>", "&>", ">&", "<&", ">|", "|&",
                    ";", "|", "&", "(", ")", "<", ">"], key=len, reverse=True)
KEYWORDS = {"if", "then", "elif", "else", "fi", "for", "in", "do", "done", "while", "until", "case", "esac",
            "function", "{", "}", "!", "[["}


@dataclass
class Tok:
    kind: str  # "word", "op", "newline", "io" (a redirection fd number), "arith" (the text of `((...))`)
    text: str
    heredoc: list[str] | None = None  # for "<<" ops: [delimiter, body]; body filled at the next newline


def _skip_quoted(src: str, i: int, close: str) -> int:
    """Index just past the closing quote of a quote opened at src[i]."""
    j = i + 1
    while j < len(src):
        c = src[j]
        if close == '"' and c == "\\":
            j += 2
            continue
        if close == '"' and c == "$" and src.startswith("$(", j):
            j = _skip_paren(src, j + 1)
            continue
        if close == '"' and c == "`":
            j = _skip_quoted(src, j, "`")
            continue
        if c == close:
            return j + 1
        if close == "`" and c == "\\":
            j += 2
            continue
        j += 1
    raise ParseError(f"unexpected end of input: unterminated {close}")


def _skip_paren(src: str, i: int) -> int:
    """src[i] is "(": index just past its matching ")" (quotes and nesting respected)."""
    depth, j = 0, i
    while j < len(src):
        c = src[j]
        if c in "'\"`":
            j = _skip_quoted(src, j, c)
            continue
        if c == "\\":
            j += 2
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    raise ParseError("unexpected end of input: unterminated $(")


def _skip_ansi_c(src: str, i: int) -> int:
    """Index just past the end of $'...', where src[i] is the opening quote."""
    j = i + 1
    while j < len(src) and src[j] != "'":
        j += 2 if src[j] == "\\" else 1
    if j >= len(src):
        raise ParseError("unexpected end of input: unterminated '")
    return j + 1


def _skip_brace(src: str, i: int) -> int:
    j = src.find("}", i)
    if j < 0:
        raise ParseError("unexpected end of input: unterminated ${")
    return j + 1


def lex(src: str) -> list[Tok]:
    toks: list[Tok] = []
    pending: list[Tok] = []  # here-doc operators waiting for their bodies
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in " \t\r":
            i += 1
            continue
        if c == "\\" and src.startswith("\\\n", i):
            i += 2
            continue
        if c == "#":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "\n":
            toks.append(Tok("newline", "\n"))
            i += 1
            for op in pending:
                delim, strip = op.heredoc[0], op.text == "<<-"
                body, i = _read_heredoc(src, i, delim, strip)
                op.heredoc[1] = body
            pending = []
            continue
        if src.startswith("((", i) and _command_may_start(toks):
            end = _skip_paren(src, i)
            if src[end - 2:end] == "))":
                toks.append(Tok("arith", src[i + 2:end - 2]))
                i = end
                continue
        op = next((o for o in OPERATORS if src.startswith(o, i)), None)
        if op:
            toks.append(Tok("op", op))
            i += len(op)
            if op in ("<<", "<<-"):
                while i < n and src[i] in " \t":
                    i += 1
                start = i
                i = _word_end(src, i)
                raw = src[start:i]
                if not raw:
                    raise ParseError("syntax error: here-document without a delimiter")
                quoted = any(q in raw for q in "'\"\\")
                delim = raw.replace("'", "").replace('"', "").replace("\\", "")
                toks[-1].heredoc = [delim, None, quoted]
                pending.append(toks[-1])
            continue
        start = i
        i = _word_end(src, i)
        word = _join_lines(src[start:i])
        if word.isdigit() and i < n and src[i] in "<>":
            toks.append(Tok("io", word))
        else:
            toks.append(Tok("word", word))
    for op in pending:  # here-doc at the end of the input with no newline after the operator
        op.heredoc[1] = ""
    return toks


def _join_lines(word: str) -> str:
    """A backslash at a line's end goes before anything else is read: `$x\\` and `y` are `$xy`."""
    if "\\\n" not in word:
        return word
    out, i = [], 0
    while i < len(word):
        j = i + 2 if word[i] == "\\" else i + 1
        if word[i] == "'" and not "".join(out).replace('\\"', "").count('"') % 2:
            j = word.index("'", i + 1) + 1
        if word[i:j] != "\\\n":
            out.append(word[i:j])
        i = j
    return "".join(out)


def _command_may_start(toks: list[Tok]) -> bool:
    if not toks or toks[-1].kind == "newline":
        return True
    last = toks[-1]
    if last.kind == "op":
        return last.text in (";", "&", "&&", "||", "|", "|&", "(", ";;")
    return last.kind == "word" and last.text in ("if", "then", "elif", "else", "while", "until", "do", "{", "!", "for")


def _word_end(src: str, i: int) -> int:
    n = len(src)
    while i < n:
        c = src[i]
        if c in " \t\r\n;&|()<>":
            break
        if c == "\\":
            i += 2
            continue
        if c == "$" and src.startswith("$'", i):
            i = _skip_ansi_c(src, i + 1)
            continue
        if c in "'\"`":
            i = _skip_quoted(src, i, c)
            continue
        if c == "$" and src.startswith("$(", i):
            i = _skip_paren(src, i + 1)
            continue
        if c == "$" and src.startswith("${", i):
            i = _skip_brace(src, i + 2)
            continue
        i += 1
    return i


def _read_heredoc(src: str, i: int, delim: str, strip: bool) -> tuple[str, int]:
    lines = []
    while i <= len(src):
        end = src.find("\n", i)
        line = src[i:] if end < 0 else src[i:end]
        check = line.lstrip("\t") if strip else line
        i = len(src) + 1 if end < 0 else end + 1
        if check == delim:
            return "".join(l + "\n" for l in lines), min(i, len(src))
        lines.append(check)
        if end < 0:
            break
    return "".join(l + "\n" for l in lines), len(src)  # unterminated: bash warns and uses what it has


# ---------------------------------------------------------------------------------------- parsing


@dataclass
class Redir:
    fd: int
    op: str
    target: str  # a raw word, or for here-docs the body
    quoted: bool = False  # here-doc with a quoted delimiter: no expansion


@dataclass
class Simple:
    assigns: list[str]
    words: list[str]
    redirs: list[Redir] = field(default_factory=list)


@dataclass
class Pipeline:
    commands: list[Any]
    negate: bool = False


@dataclass
class AndOr:
    first: Pipeline
    rest: list[tuple[str, Pipeline]]


@dataclass
class Seq:
    items: list[AndOr]


@dataclass
class For:
    var: str
    words: list[str] | None
    body: Seq
    redirs: list[Redir] = field(default_factory=list)


@dataclass
class While:
    cond: Seq
    body: Seq
    until: bool = False
    redirs: list[Redir] = field(default_factory=list)


@dataclass
class If:
    branches: list[tuple[Seq, Seq]]
    otherwise: Seq | None
    redirs: list[Redir] = field(default_factory=list)


@dataclass
class Group:
    body: Seq
    subshell: bool
    redirs: list[Redir] = field(default_factory=list)


@dataclass
class Arith:
    text: str
    redirs: list[Redir] = field(default_factory=list)


ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(\+?)=")
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class Parser:
    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0

    def peek(self) -> Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def is_word(self, text: str) -> bool:
        t = self.peek()
        return t is not None and t.kind == "word" and t.text == text

    def is_op(self, *texts: str) -> bool:
        t = self.peek()
        return t is not None and t.kind == "op" and t.text in texts

    def take(self) -> Tok:
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect_word(self, text: str) -> None:
        if not self.is_word(text):
            got = self.peek().text if self.peek() else "end of input"
            raise ParseError(f"syntax error near unexpected token `{got.strip() or 'newline'}' (expected `{text}')")
        self.i += 1

    def skip_newlines(self) -> None:
        while self.peek() is not None and (self.peek().kind == "newline" or self.is_op(";")):
            self.i += 1

    def parse(self) -> Seq:
        seq = self.parse_list(())
        if self.peek() is not None:
            raise ParseError(f"syntax error near unexpected token `{self.peek().text.strip() or 'newline'}'")
        return seq

    def parse_list(self, stops: tuple[str, ...]) -> Seq:
        items: list[AndOr] = []
        while True:
            while self.peek() is not None and (self.peek().kind == "newline" or self.is_op(";", "&")):
                self.i += 1
            t = self.peek()
            if t is None or (t.kind == "word" and t.text in stops) or self.is_op(")", ";;"):
                return Seq(items)
            items.append(self.parse_and_or())

    def parse_and_or(self) -> AndOr:
        first = self.parse_pipeline()
        rest = []
        while self.is_op("&&", "||"):
            op = self.take().text
            while self.peek() is not None and self.peek().kind == "newline":
                self.i += 1
            rest.append((op, self.parse_pipeline()))
        return AndOr(first, rest)

    def parse_pipeline(self) -> Pipeline:
        negate = False
        if self.is_word("!"):
            self.i += 1
            negate = True
        commands = [self.parse_command()]
        while self.is_op("|", "|&"):
            if self.take().text == "|&":
                commands[-1].redirs.append(Redir(2, ">&", "1"))
            while self.peek() is not None and self.peek().kind == "newline":
                self.i += 1
            commands.append(self.parse_command())
        return Pipeline(commands, negate)

    def parse_command(self) -> Any:
        t = self.peek()
        if t is None:
            raise ParseError("syntax error: unexpected end of input")
        if t.kind == "word" and t.text in ("case", "function", "select", "coproc"):
            raise Unsupported(f"shell: {t.text}")
        if t.kind == "arith":
            self.i += 1
            node = Arith(t.text)
        elif t.kind == "word" and t.text == "for":
            node = self.parse_for()
        elif t.kind == "word" and t.text in ("while", "until"):
            node = self.parse_while()
        elif t.kind == "word" and t.text == "if":
            node = self.parse_if()
        elif t.kind == "word" and t.text == "{":
            self.i += 1
            body = self.parse_list(("}",))
            self.expect_word("}")
            node = Group(body, subshell=False)
        elif self.is_op("("):
            self.i += 1
            body = self.parse_list(())
            if not self.is_op(")"):
                raise ParseError("syntax error: expected `)'")
            self.i += 1
            node = Group(body, subshell=True)
        else:
            return self.parse_simple()
        node.redirs = self.parse_redirs()
        return node

    def parse_redirs(self) -> list[Redir]:
        redirs = []
        while True:
            r = self.parse_redir()
            if r is None:
                return redirs
            redirs.append(r)

    def parse_redir(self) -> Redir | None:
        t = self.peek()
        fd = None
        if t is not None and t.kind == "io":
            fd = int(t.text)
            self.i += 1
            t = self.peek()
        if t is None or t.kind != "op" or t.text not in ("<", ">", ">>", ">|", "&>", "&>>", ">&", "<&", "<<",
                                                          "<<-", "<<<"):
            if fd is not None:
                raise ParseError("syntax error near a redirection")
            return None
        self.i += 1
        if t.text in ("<<", "<<-"):
            delim, body, quoted = t.heredoc
            return Redir(0 if fd is None else fd, "<<", body or "", quoted)
        target = self.peek()
        if target is None or target.kind != "word":
            raise ParseError("syntax error near unexpected token `newline'")
        self.i += 1
        default = 0 if t.text in ("<", "<&", "<<<") else 1
        return Redir(default if fd is None else fd, t.text, target.text)

    def parse_simple(self) -> Simple:
        assigns, words, redirs = [], [], []
        while True:
            r = self.parse_redir()
            if r is not None:
                redirs.append(r)
                continue
            t = self.peek()
            if t is None or t.kind != "word":
                break
            if not words and ASSIGN.match(t.text):
                assigns.append(t.text)
                self.i += 1
                continue
            if not words and t.text in ("}", "then", "do", "done", "fi", "elif", "else", "esac"):
                break
            if words and words[0] == "[[":
                words.append(t.text)
                self.i += 1
                if t.text == "]]":
                    break
                continue
            words.append(t.text)
            self.i += 1
        if self.is_op("(") and len(words) == 1 and not assigns:
            raise Unsupported("shell: function definitions")
        if not words and not assigns and not redirs:
            t = self.peek()
            raise ParseError(f"syntax error near unexpected token `{(t.text.strip() if t else '') or 'newline'}'")
        return Simple(assigns, words, redirs)

    def parse_for(self) -> For:
        self.i += 1
        if self.peek() is not None and self.peek().kind == "arith":
            raise Unsupported("shell: for ((...))")
        t = self.take()
        if t.kind != "word" or not NAME.match(t.text):
            raise ParseError(f"syntax error: `{t.text}' is not a valid for-loop variable")
        words = None
        while self.peek() is not None and self.peek().kind == "newline":
            self.i += 1
        if self.is_word("in"):
            self.i += 1
            words = []
            while self.peek() is not None and self.peek().kind == "word":
                words.append(self.take().text)
        self.skip_newlines()
        self.expect_word("do")
        body = self.parse_list(("done",))
        self.expect_word("done")
        return For(t.text, words, body)

    def parse_while(self) -> While:
        until = self.take().text == "until"
        cond = self.parse_list(("do",))
        self.expect_word("do")
        body = self.parse_list(("done",))
        self.expect_word("done")
        return While(cond, body, until)

    def parse_if(self) -> If:
        self.i += 1
        branches = []
        cond = self.parse_list(("then",))
        self.expect_word("then")
        body = self.parse_list(("elif", "else", "fi"))
        branches.append((cond, body))
        otherwise = None
        while True:
            if self.is_word("elif"):
                self.i += 1
                cond = self.parse_list(("then",))
                self.expect_word("then")
                branches.append((cond, self.parse_list(("elif", "else", "fi"))))
                continue
            if self.is_word("else"):
                self.i += 1
                otherwise = self.parse_list(("fi",))
            self.expect_word("fi")
            return If(branches, otherwise)


def parse(src: str) -> Seq:
    return Parser(lex(src)).parse()


# ---------------------------------------------------------------------------------------- arithmetic

_ARITH_TOKEN = re.compile(r"\s*(?:(0[xX][0-9A-Fa-f]+|[0-9]+)|([A-Za-z_][A-Za-z0-9_]*)|"
                          r"(<<=|>>=|\*\*|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|[-+*/%<>=!~&|^?:,()]))")
_BINARY: list[dict[str, Callable[[int, int], int]]] = [  # loosest first
    {"|": lambda a, b: a | b}, {"^": lambda a, b: a ^ b}, {"&": lambda a, b: a & b},
    {"==": lambda a, b: int(a == b), "!=": lambda a, b: int(a != b)},
    {"<": lambda a, b: int(a < b), ">": lambda a, b: int(a > b), "<=": lambda a, b: int(a <= b), ">=": lambda a, b: int(a >= b)},
    {"<<": lambda a, b: a << b, ">>": lambda a, b: a >> b},
    {"+": lambda a, b: a + b, "-": lambda a, b: a - b},
    {"*": lambda a, b: a * b, "/": lambda a, b: _divide(a, b), "%": lambda a, b: a - b * _divide(a, b)},
]


def _divide(a: int, b: int) -> int:
    if b == 0:
        raise ToolError("division by 0")
    return abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)


class Arithmetic:
    """Evaluates the inside of `$((...))`, `((...))` and `let`. Assignments go to `variables`."""

    def __init__(self, text: str, variables: dict[str, str], depth: int = 0):
        self.text, self.variables, self.depth = text, variables, depth
        self.toks: list[str] = []
        at = 0
        while text[at:].strip():
            m = _ARITH_TOKEN.match(text, at)
            if m is None:
                raise self.error()
            self.toks.append(m.group(0).strip())
            at = m.end()

    def error(self) -> ToolError:
        return ToolError(f"{self.text}: syntax error in expression")

    def result(self) -> int:
        if not self.toks:
            return 0
        value = self.comma(True)
        if self.toks:
            raise self.error()
        return value

    def next_is(self, *texts: str) -> bool:
        return bool(self.toks) and self.toks[0] in texts

    def comma(self, live: bool) -> int:
        value = self.assignment(live)
        while self.next_is(","):
            self.toks.pop(0)
            value = self.assignment(live)
        return value

    def assignment(self, live: bool) -> int:
        """`live` is false in the part of `&&`, `||` and `?:` that is not evaluated."""
        if len(self.toks) > 1 and NAME.match(self.toks[0]) and re.fullmatch(r"=|[-+*/%&|^]=|<<=|>>=", self.toks[1]):
            name, op = self.toks.pop(0), self.toks.pop(0)[:-1]
            value = self.assignment(live)
            if op and live:
                value = next(level[op] for level in _BINARY if op in level)(self.variable(name), value)
            return self.store(name, value, live)
        value = self.logical(live, 0)
        if self.next_is("?"):
            self.toks.pop(0)
            yes = self.assignment(live and value != 0)
            if not self.next_is(":"):
                raise self.error()
            self.toks.pop(0)
            no = self.assignment(live and value == 0)
            return yes if value else no
        return value

    def logical(self, live: bool, level: int) -> int:
        if level == 2:
            return self.binary(live, 0)
        op = ("||", "&&")[level]
        value = self.logical(live, level + 1)
        while self.next_is(op):
            self.toks.pop(0)
            decided = bool(value) == (op == "||")
            right = self.logical(live and not decided, level + 1)
            value = int(op == "||") if decided else int(right != 0)
        return value

    def binary(self, live: bool, level: int) -> int:
        if level == len(_BINARY):
            return self.power(live)
        value = self.binary(live, level + 1)
        while self.toks and self.toks[0] in _BINARY[level]:
            op = _BINARY[level][self.toks.pop(0)]
            right = self.binary(live, level + 1)
            value = op(value, right) if live else 0
        return value

    def power(self, live: bool) -> int:
        value = self.unary(live)
        if self.next_is("**"):
            self.toks.pop(0)
            value = value ** max(self.power(live), 0)
        return value

    def unary(self, live: bool) -> int:
        if not self.toks:
            raise self.error()
        tok = self.toks.pop(0)
        if tok in ("++", "--"):
            if not self.toks or not NAME.match(self.toks[0]):
                raise self.error()
            name = self.toks.pop(0)
            return self.store(name, self.variable(name) + (1 if tok == "++" else -1), live)
        if tok in ("-", "+", "!", "~"):
            value = self.unary(live)
            return {"-": -value, "+": value, "!": int(not value), "~": ~value}[tok]
        if tok == "(":
            value = self.comma(live)
            if not self.next_is(")"):
                raise self.error()
            self.toks.pop(0)
            return value
        if NAME.match(tok):
            value = self.variable(tok)
            if self.next_is("++", "--"):
                self.store(tok, value + (1 if self.toks.pop(0) == "++" else -1), live)
            return value
        try:
            return int(tok, 0 if tok[:2].lower() == "0x" else 8 if tok[0] == "0" else 10)
        except ValueError:
            raise self.error() from None

    def variable(self, name: str) -> int:
        text = self.variables.get(name, "").strip()
        if re.fullmatch(r"-?[1-9][0-9]*|0?", text):
            return int(text or 0)
        if self.depth > 8:
            raise ToolError(f"{name}: expression recursion level exceeded")
        return Arithmetic(text, self.variables, self.depth + 1).result()

    def store(self, name: str, value: int, live: bool) -> int:
        if live:
            self.variables[name] = str(value)
        return value


# ---------------------------------------------------------------------------------------- the shell

IFS_WHITESPACE = " \t\n"
MAX_RANGE = 10000  # words from one {1..n}


def braces(word: str) -> list[str]:
    """Brace expansion, which is textual and comes before everything else: a{b,c} is ab ac, {1..3} is 1 2 3.
    Quoted text, ${...} and $(...) are left as they are."""
    marks = []  # the characters that count: their place, outside quotes and substitutions
    i = 0
    while i < len(word):
        c = word[i]
        if c == "\\":
            i += 2
        elif word.startswith("$'", i):
            i = _skip_ansi_c(word, i + 1)
        elif c in "'\"`":
            i = _skip_quoted(word, i, c)
        elif word.startswith("$(", i):
            i = _skip_paren(word, i + 1)
        elif word.startswith("${", i):
            i = _skip_brace(word, i + 2)
        else:
            if c in "{},":
                marks.append(i)
            i += 1
    for k, start in enumerate(marks):
        if word[start] != "{" or word == "{}" or (start == 0 and word.startswith("{}")):
            continue
        depth, commas = 1, []
        for j in marks[k + 1:]:
            if word[j] == "{":
                depth += 1
            elif word[j] == "," and depth == 1:
                commas.append(j)
            elif word[j] == "}" and depth > 1:
                depth -= 1
            elif word[j] == "}":
                inside = word[start + 1:j]
                if commas:
                    cuts = [start, *commas, j]
                    items = [x for a, b in zip(cuts, cuts[1:]) for x in braces(word[a + 1:b])]
                elif re.search(r"\.\.(?!$)", inside):
                    items = _range(inside) or ["{" + inside + "}"]
                else:
                    continue  # `{a},b}`: this one does not close anything
                return [word[:start] + item + rest for item in items for rest in braces(word[j + 1:])]
    return [word]


def _range(text: str) -> list[str] | None:
    m = re.fullmatch(r"([+-]?\d+)\.\.([+-]?\d+)(?:\.\.([+-]?\d+))?|([A-Za-z])\.\.([A-Za-z])(?:\.\.([+-]?\d+))?", text)
    if m is None:
        return None
    step = abs(int(m[3] or m[6] or 1)) or 1
    first, last = (int(m[1]), int(m[2])) if m[1] else (ord(m[4]), ord(m[5]))
    if abs(last - first) // step >= MAX_RANGE or (m[4] and m[4].islower() != m[5].islower()):
        raise Unsupported(f"shell: {{{text}}}")
    numbers = list(range(first, last + 1, step) if first <= last else range(first, last - 1, -step))
    if not m[1]:
        return [chr(n) for n in numbers]
    padded = any(re.match(r"-?0\d", x) for x in (m[1], m[2]))
    width = max(len(m[1]), len(m[2])) if padded else 0
    return [("-" if n < 0 else "") + str(abs(n)).rjust(width - (n < 0), "0") for n in numbers]


_ANSI_C = {"a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n", "r": "\r", "t": "\t", "v": "\v",
           "\\": "\\", "'": "'", '"': '"', "?": "?"}


def ansi_c(text: str) -> str:
    """The text of $'...'."""
    def one(m: re.Match[str]) -> str:
        code = m[0][1:]
        if code[0] in "01234567":
            number = int(code, 8)
        elif code[0] in "xuU" and len(code) > 1:
            number = int(code[1:], 16)
        else:
            return _ANSI_C.get(code, m[0])
        if not 0 < number < 128 and code[0] not in "uU":
            raise Unsupported("shell: $'...' with a byte that is not ASCII")
        return chr(number)

    return re.sub(r"\\(?:[0-7]{1,3}|x[0-9A-Fa-f]{1,2}|u[0-9A-Fa-f]{1,4}|U[0-9A-Fa-f]{1,8}|.)", one, text, flags=re.S)


class Shell:
    """Runs a command line against a world. One Shell per tool call (only the cwd carries over)."""

    def __init__(self, world: World, *, cwd: str | None = None, variables: dict[str, str] | None = None,
                 depth: int = 0, budget: list[int] | None = None):
        self.world = world
        self.cwd = cwd or world.cwd
        self.vars: dict[str, str] = dict(variables) if variables is not None else dict(world.environ())
        self.status = 0
        self.depth = depth
        self.budget = budget if budget is not None else [MAX_STEPS]
        self.stderr_extra: list[str] = []  # stderr of command substitutions
        self.loops = 0  # enclosing loops, for `break` and `continue`
        self.errexit = False  # set -e
        self.pipefail = False  # set -o pipefail
        self.tested = 0  # inside a condition, where set -e does not apply
        self.substituted = 0  # the status of the last $(...)

    # -------------------------------------------------------------- entry points

    def run(self, src: str, stdin: str = "") -> Output:
        try:
            tree = parse(src)
        except ParseError as error:
            if re.search(r"\bcase\s.*\sin\b", src, re.S):  # its `)` ends a $(...) too early for this lexer
                self.world.unsupported("shell: case")
            return Output("", f"bash: {error}\n", 2)
        except Unsupported as error:
            self.world.unsupported(str(error))
            return Output("", f"bash: {error} is not supported in this environment\n", 2)
        try:
            out = self.exec_seq(tree, stdin)
        except ShellExit as done:
            out = Output(getattr(done, "stdout", ""), getattr(done, "stderr", ""), done.status)
        except Unsupported as error:  # the last net: counted, never a crash (one stopped the main run, 2026-12-09)
            self.world.unsupported(str(error))
            out = Output("", f"bash: {error} is not supported in this environment\n", 2)
        out.stderr = "".join(self.stderr_extra) + out.stderr
        self.stderr_extra = []
        return out

    def child(self, *, inherit: bool = True) -> Shell:
        """A new shell for a subshell; with `inherit` off, for `$(...)` and `bash -c`, without set -e."""
        if self.depth >= MAX_DEPTH:
            raise ToolError("maximum nesting depth exceeded")
        sub = Shell(self.world, cwd=self.cwd, variables=dict(self.vars), depth=self.depth + 1, budget=self.budget)
        if inherit:
            sub.errexit, sub.pipefail, sub.tested = self.errexit, self.pipefail, self.tested
        return sub

    def in_subshell(self, run: Callable[[Shell], Output]) -> Output:
        sub = self.child()
        try:
            out = run(sub)
        except ShellExit as done:
            out = Output(getattr(done, "stdout", ""), getattr(done, "stderr", ""), done.status)
        self.stderr_extra += sub.stderr_extra
        return out

    def test(self, seq: Seq, stdin: str) -> Output:
        """The condition of an `if` or a loop."""
        self.tested += 1
        try:
            return self.exec_seq(seq, stdin)
        finally:
            self.tested -= 1

    def run_argv(self, argv: list[str], stdin: str = "") -> Output:
        """Runs an already-expanded command (xargs, find -exec, env, timeout)."""
        return self.dispatch(argv, stdin)

    # -------------------------------------------------------------- execution

    def exec_seq(self, seq: Seq, stdin: str) -> Output:
        stdout, stderr = [], []
        status = 0
        for item in seq.items:
            try:
                out = self.exec_and_or(item, stdin)
            except Jump as done:
                done.stdout = "".join(stdout) + done.stdout
                done.stderr = "".join(stderr) + done.stderr
                raise
            stdout.append(out.stdout)
            stderr.append(out.stderr)
            status = out.status
            stdin = ""  # only the first command of a list reads the list's input
        return Output("".join(stdout), "".join(stderr), status)

    def exec_and_or(self, node: AndOr, stdin: str) -> Output:
        stdout, stderr, status = [], [], 0
        steps = [("", node.first), *node.rest]
        for i, (op, pipeline) in enumerate(steps):
            if (op == "&&" and status != 0) or (op == "||" and status == 0):
                continue
            last = i == len(steps) - 1
            self.tested += not last or pipeline.negate
            try:
                out = self.exec_pipeline(pipeline, stdin if i == 0 else "")
            except Jump as done:
                done.stdout = "".join(stdout) + done.stdout
                done.stderr = "".join(stderr) + done.stderr
                raise
            finally:
                self.tested -= not last or pipeline.negate
            stdout.append(out.stdout)
            stderr.append(out.stderr)
            status = out.status
            if status and last and not pipeline.negate and self.errexit and not self.tested:
                done = ShellExit(status)
                done.stdout, done.stderr = "".join(stdout), "".join(stderr)
                raise done
        return Output("".join(stdout), "".join(stderr), status)

    def exec_pipeline(self, node: Pipeline, stdin: str) -> Output:
        if len(node.commands) == 1:
            out = self.exec_command(node.commands[0], stdin)
            stderr, statuses = [out.stderr], [out.status]
        else:  # each command in a subshell of its own
            stderr, statuses, data = [], [], stdin
            for command in node.commands:
                out = self.in_subshell(lambda sub: sub.exec_command(command, data))
                stderr.append(out.stderr)
                statuses.append(out.status)
                data = out.stdout
        status = statuses[-1]
        if self.pipefail:
            status = next((s for s in reversed(statuses) if s), 0)
        if node.negate:
            status = int(status == 0)
        self.status = status
        self.vars["?"] = str(status)
        return Output(out.stdout, "".join(stderr), status)

    def exec_command(self, node: Any, stdin: str) -> Output:
        self.budget[0] -= 1
        if self.budget[0] < 0:
            raise ToolError("command limit exceeded (a loop that does not end?)")
        try:
            stdin, targets = self.open_redirects(node.redirs, stdin)
            if isinstance(node, Simple):
                return self.deliver(targets, self.exec_simple(node, stdin))
            if isinstance(node, Arith):
                return self.deliver(targets, Output(status=int(self.arithmetic(node.text) == 0)))
        except ToolError as error:
            return Output("", f"bash: {error}\n", 1)
        except Unsupported as error:
            self.world.unsupported(str(error))
            return Output("", f"bash: {error} is not supported in this environment\n", 2)
        try:  # a loop's own words, `for k in "${keys[@]}"`, are expanded here, not in a simple command
            if isinstance(node, For):
                out = self.exec_for(node, stdin)
            elif isinstance(node, While):
                out = self.exec_while(node, stdin)
            elif isinstance(node, If):
                out = self.exec_if(node, stdin)
            elif isinstance(node, Group) and node.subshell:
                out = self.in_subshell(lambda sub: sub.exec_seq(node.body, stdin))
            elif isinstance(node, Group):
                out = self.exec_seq(node.body, stdin)
            else:
                raise ToolError(f"internal: unknown node {node!r}")
        except Unsupported as error:
            self.world.unsupported(str(error))
            return Output("", f"bash: {error} is not supported in this environment\n", 2)
        return self.deliver(targets, out)

    def open_redirects(self, redirs: list[Redir], stdin: str) -> tuple[str, dict[int, Any]]:
        """Opens them in order before the command runs: one that fails stops the command, and `>` empties
        its file even when the command then fails. Returns the input and where fds 1 and 2 point: "out",
        "err", "null" or a file's path."""
        target: dict[int, Any] = {1: "out", 2: "err"}
        for r in redirs:
            if r.op == "<<":
                stdin = (r.target if r.quoted else self.expand_heredoc(r.target)) if r.fd == 0 else stdin
                continue
            if r.op == "<<<":
                stdin = self.expand_one(r.target) + "\n" if r.fd == 0 else stdin
                continue
            if r.op == "<&":
                continue
            if r.op == ">&" and r.target in ("1", "2"):
                target[r.fd] = target[int(r.target)]
                continue
            if r.op == ">&" and r.target == "-":
                target[r.fd] = "null"
                continue
            words = [field for word in braces(r.target) for field in self.expand(word)]
            if len(words) != 1:
                raise ToolError(f"{r.target}: ambiguous redirect")
            path = self.world.norm(words[0], self.cwd)
            if not words[0]:
                raise ToolError(": No such file or directory")
            if r.op == "<":
                text = self.world.read(path)
                stdin = text if r.fd == 0 else stdin
                continue
            dest = {"/dev/null": "null", "/dev/tty": "null", "/dev/stdout": target[1], "/dev/stderr": target[2]}.get(path)
            if dest is None:
                if words[0].endswith("/"):
                    raise ToolError(f"{words[0]}: Is a directory")
                self.world.write(path, "", append=r.op in (">>", "&>>"))
                dest = ("file", path)
            if r.op in ("&>", "&>>", ">&"):
                target[1] = target[2] = dest
            else:
                target[r.fd] = dest
        return stdin, target

    def deliver(self, target: dict[int, Any], out: Output) -> Output:
        """Sends a command's output where its redirections point."""
        if target[1] == "out" and target[2] == "err":
            return out
        result = {"out": "", "err": ""}
        errors = ""
        for fd, text in ((1, out.stdout), (2, out.stderr)):
            dest = target[fd]
            if dest in result:
                result[dest] += text
            elif dest != "null" and text:
                try:
                    self.world.write(dest[1], text, append=True)
                except ToolError as error:  # the command removed the directory under it
                    errors += f"bash: {error}\n"
        return Output(result["out"], result["err"] + errors, out.status or int(bool(errors)))

    def arithmetic(self, text: str) -> int:
        return Arithmetic(self.expand_heredoc(text), self.vars).result()

    def exec_simple(self, node: Simple, stdin: str) -> Output:
        argv = []
        self.substituted = 0
        for w in node.words:
            for word in braces(w):
                if argv and argv[0] in DECLARING and ASSIGN.match(word) and word == w:  # the value is not split
                    name, value = word.split("=", 1)
                    argv.append(f"{name}={self.expand_one(value)}")
                else:
                    argv += self.expand(word)
        saved = {m[1]: self.vars.get(m[1]) for a in node.assigns if (m := ASSIGN.match(a))}
        for a in node.assigns:
            m = ASSIGN.match(a)
            self.vars[m[1]] = (self.vars.get(m[1], "") if m[2] else "") + self.expand_one(a[m.end():])
        if not argv:  # the assignments stay, and the status is that of the last $(...) in them
            return Output(status=self.substituted)
        try:
            return self.dispatch(argv, stdin)
        finally:
            for k, v in saved.items():
                if v is None:
                    self.vars.pop(k, None)
                else:
                    self.vars[k] = v

    def exec_for(self, node: For, stdin: str) -> Output:
        items = [item for w in node.words or [] for word in braces(w) for item in self.expand(word)]
        stdout, stderr, status = [], [], 0
        self.loops += 1
        try:
            for item in items:
                self.vars[node.var] = item
                out = self.loop_body(node.body, stdout, stderr)
                if out is None:
                    status = 0
                    break
                status = out.status
        finally:
            self.loops -= 1
        return Output("".join(stdout), "".join(stderr), status)

    def loop_body(self, body: Seq, stdout: list[str], stderr: list[str]) -> Output | None:
        """Runs one iteration, collecting its output. None: a `break` ended the loop."""
        try:
            out = self.exec_seq(body, "")
        except LoopJump as jump:
            stdout.append(jump.stdout)
            stderr.append(jump.stderr)
            if jump.levels > 1:
                jump.levels -= 1
                jump.stdout, jump.stderr = "".join(stdout), "".join(stderr)
                stdout.clear()
                stderr.clear()
                raise
            return None if jump.kind == "break" else Output()
        stdout.append(out.stdout)
        stderr.append(out.stderr)
        return out

    def exec_while(self, node: While, stdin: str) -> Output:
        stdout, stderr, status = [], [], 0
        self._stdin_stack.append(stdin)
        self.loops += 1
        try:
            while True:
                cond = self.test(node.cond, "")
                stdout.append(cond.stdout)
                stderr.append(cond.stderr)
                if (cond.status == 0) == node.until:
                    break
                out = self.loop_body(node.body, stdout, stderr)
                if out is None:
                    status = 0
                    break
                status = out.status
        finally:
            self.loops -= 1
            self._stdin_stack.pop()
        return Output("".join(stdout), "".join(stderr), status)

    @property
    def _stdin_stack(self) -> list[str]:
        if not hasattr(self, "_stdin"):
            self._stdin: list[str] = []
        return self._stdin

    def read_line(self) -> str | None:
        """`read` inside a `while` loop consumes the loop's input one line at a time."""
        if not self._stdin_stack:
            return None
        data = self._stdin_stack[-1]
        if not data:
            return None
        line, sep, rest = data.partition("\n")
        self._stdin_stack[-1] = rest
        return line

    def exec_if(self, node: If, stdin: str) -> Output:
        stdout, stderr = [], []
        for cond, body in node.branches:
            c = self.test(cond, stdin)
            stdout.append(c.stdout)
            stderr.append(c.stderr)
            if c.status == 0:
                out = self.exec_seq(body, "")
                return Output("".join(stdout) + out.stdout, "".join(stderr) + out.stderr, out.status)
        if node.otherwise is not None:
            out = self.exec_seq(node.otherwise, "")
            return Output("".join(stdout) + out.stdout, "".join(stderr) + out.stderr, out.status)
        return Output("".join(stdout), "".join(stderr), 0)

    # -------------------------------------------------------------- commands

    def dispatch(self, argv: list[str], stdin: str) -> Output:
        from dmgate.agent import commands as coreutils

        name = argv[0]
        lookup = name
        if "/" in name:
            path = self.world.norm(name, self.cwd)
            if self.world.is_file(path) and posixpath.dirname(path) in map(self.world.norm, self.path_dirs()):
                lookup = posixpath.basename(path)
            elif self.world.is_file(path):
                return self.run_script(path, argv[1:], stdin)
            elif self.world.is_dir(path):
                return Output("", f"bash: {name}: Is a directory\n", 126)
            else:
                return Output("", f"bash: {name}: No such file or directory\n", 127)
        world_commands = self.world.commands()
        argv = [lookup, *argv[1:]]
        try:
            if lookup in BUILTINS:
                return BUILTINS[lookup](self, argv, stdin)
            if lookup in world_commands:
                return world_commands[lookup](self, argv, stdin)
            if argv[1:] == ["--version"] and lookup in coreutils.installed():
                return Output(f"{lookup} (GNU coreutils) 8.32\n")
            if lookup in coreutils.COMMANDS:
                return coreutils.COMMANDS[lookup](self, argv, stdin)
        except Unsupported as error:
            self.world.unsupported(str(error))
            what = str(error) if str(error).split(" ")[0] == lookup else f"{lookup}: {error}"
            return Output("", f"{what}: not supported in this environment\n", 2)
        except ToolError as error:
            return Output("", f"{lookup}: {error}\n", 1)
        self.world.unsupported(lookup)
        return Output("", f"bash: {name}: command not found\n", 127)

    def path_dirs(self) -> list[str]:
        return [d for d in self.vars.get("PATH", "").split(":") if d]

    def programs(self, name: str) -> list[str]:
        """The files a program's name finds on the PATH, in its order."""
        if "/" in name:
            return [name] if self.world.is_file(self.world.norm(name, self.cwd)) else []
        return [f"{d}/{name}" for d in self.path_dirs() if name and self.world.is_file(self.world.norm(f"{d}/{name}"))]

    def kind_of(self, name: str) -> tuple[str, str]:
        """("builtin" | "file" | "keyword" | "", where it is), as the shell would run the name."""
        from dmgate.agent import commands as coreutils

        if name in coreutils.KEYWORDS:
            return "keyword", name
        if name in (BUILTINS.keys() | BUILTIN_PROGRAMS | coreutils.SHELL_ONLY) - {"bash", "sh", "hd"}:
            return "builtin", name
        found = self.programs(name)
        return ("file", found[0]) if found else ("", "")

    def run_script(self, path: str, args: list[str], stdin: str) -> Output:
        text = self.world.read(path)
        if text.startswith("\x7fELF"):
            return Output("", f"{path}: {path}: cannot execute binary file\n", 126)
        first = text.split("\n", 1)[0]
        if first.startswith("#!") and not re.search(r"\b(ba)?sh\b", first):
            interpreter = first[2:].strip().split()[-1].rsplit("/", 1)[-1]
            self.world.unsupported(interpreter)
            return Output("", f"/usr/bin/env: '{interpreter}': No such file or directory\n", 127)
        sub = self.child(inherit=False)
        for i, a in enumerate(args, start=1):
            sub.vars[str(i)] = a
        sub.vars["#"] = str(len(args))
        sub.vars["@"] = " ".join(args)
        out = sub.run(text, stdin)
        self.stderr_extra += sub.stderr_extra
        return out

    # -------------------------------------------------------------- expansion

    def expand_one(self, raw: str, *, glob: bool = False) -> str:
        return " ".join(self.expand(raw, split=False, glob=glob)) if raw else ""

    def expand_heredoc(self, body: str) -> str:
        pieces = self._scan(body, heredoc=True)
        return "".join(text for text, _, _ in pieces)

    def expand(self, raw: str, *, split: bool = True, glob: bool = True) -> list[str]:
        """Expands one word into fields: tilde, parameters, command substitution, arithmetic, word
        splitting of unquoted expansions, pathname expansion, quote removal."""
        pieces = self._scan(raw)
        fields: list[list[tuple[str, bool]]] = [[]]
        keep = [False]  # a field with a quoted part survives even when empty
        for text, quoted, expanded in pieces:
            if expanded and not quoted and split:
                parts = re.split(r"[ \t\n]+", text)
                if text and text[0] in IFS_WHITESPACE and fields[-1]:
                    fields.append([])
                    keep.append(False)
                parts = [p for p in parts]
                for k, part in enumerate(parts):
                    if k > 0 and (fields[-1] or keep[-1]):
                        fields.append([])
                        keep.append(False)
                    if part:
                        fields[-1].append((part, False))
            else:
                fields[-1].append((text, quoted))
                if quoted:
                    keep[-1] = True
        result = []
        for parts, kept in zip(fields, keep):
            if not parts and not kept:
                continue
            word = "".join(t for t, _ in parts)
            if glob and any(not q and any(c in t for c in "*?[") for t, q in parts):
                pattern = "".join(t if not q else re.sub(r"([*?\[])", r"[\1]", t) for t, q in parts)
                matches = self.world.glob(pattern, self.cwd)
                if matches:
                    result += matches
                    continue
            result.append(word)
        if not split:
            return [" ".join(result)] if result else [""]
        return result

    def _scan(self, raw: str, *, heredoc: bool = False) -> list[tuple[str, bool, bool]]:
        """Splits a raw word into (text, quoted, from an expansion) pieces, expansions done."""
        out: list[tuple[str, bool, bool]] = []
        i, n = 0, len(raw)
        if not heredoc and raw.startswith("~") and (n == 1 or raw[1] == "/"):
            out.append((self.vars.get("HOME", "/"), False, False))
            i = 1
        quoted = False  # inside double quotes
        while i < n:
            c = raw[i]
            if raw.startswith("$'", i) and not quoted and not heredoc:
                j = _skip_ansi_c(raw, i + 1)
                out.append((ansi_c(raw[i + 2:j - 1]), True, False))
                i = j
            elif raw.startswith('$"', i) and not quoted and not heredoc:
                i += 1
            elif c == "'" and not quoted and not heredoc:
                j = raw.index("'", i + 1)
                out.append((raw[i + 1:j], True, False))
                i = j + 1
            elif c == '"' and not heredoc:
                quoted = not quoted
                out.append(("", True, False))  # an empty "" still makes a field
                i += 1
            elif c == "\\":
                nxt = raw[i + 1] if i + 1 < n else ""
                if quoted or heredoc:
                    if nxt in "$`\"\\\n":
                        out.append((nxt if nxt != "\n" else "", True, False))
                    else:
                        out.append(("\\" + nxt, True, False))
                else:
                    out.append((nxt, True, False))
                i += 2
            elif c == "`":
                j = _skip_quoted(raw, i, "`")
                inner = raw[i + 1:j - 1].replace("\\`", "`").replace("\\\\", "\\")
                out.append((self.substitute(inner), quoted or heredoc, True))
                i = j
            elif c == "$" and raw.startswith("$((", i) and raw[(j := _skip_paren(raw, i + 1)) - 2:j] == "))":
                out.append((str(self.arithmetic(raw[i + 3:j - 2])), quoted or heredoc, True))
                i = j
            elif c == "$" and raw.startswith("$(", i):
                j = _skip_paren(raw, i + 1)
                out.append((self.substitute(raw[i + 2:j - 1]), quoted or heredoc, True))
                i = j
            elif c == "$" and raw.startswith("${", i):
                j = _skip_brace(raw, i + 2)
                out.append((self.parameter(raw[i + 2:j - 1]), quoted or heredoc, True))
                i = j
            elif c == "$" and i + 1 < n and (raw[i + 1].isalnum() or raw[i + 1] in "_?$#@*!-"):
                m = re.match(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]|[?$#@*!-]", raw[i + 1:])
                name = m.group(0)
                out.append((self.variable(name), quoted or heredoc, True))
                i += 1 + len(name)
            else:
                j = i + 1
                stop = "'\"\\`$" if not heredoc else "\\`$"
                while j < n and raw[j] not in stop:
                    j += 1
                out.append((raw[i:j], quoted or heredoc, False))
                i = j
        return out

    def variable(self, name: str) -> str:
        if name == "$":
            return "4242"
        if name == "!":
            return ""
        if name == "RANDOM":
            return "17"
        return self.vars.get(name, "")

    def parameter(self, body: str) -> str:
        if body.startswith("#") and NAME.match(body[1:]):
            return str(len(self.variable(body[1:])))
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*|[0-9?$#@*])(.*)$", body, re.S)
        if not m:
            raise Unsupported(f"shell: ${{{body}}}")
        name, rest = m.groups()
        value = self.variable(name)
        if not rest:
            return value
        for op in (":-", ":=", ":+", ":?", "-", "=", "+"):
            if rest.startswith(op):
                word = self.expand_one(rest[len(op):])
                unset = name not in self.vars
                empty = unset or (":" in op and not value)
                if op in (":-", "-"):
                    return word if empty else value
                if op in (":=", "="):
                    if empty:
                        self.vars[name] = word
                        return word
                    return value
                if op in (":+", "+"):
                    return "" if empty else word
                if empty:
                    raise ToolError(f"{name}: {word or 'parameter null or not set'}")
                return value
        for op in ("##", "#", "%%", "%"):
            if rest.startswith(op):
                pattern = self.expand_one(rest[len(op):])
                return _trim(value, pattern, op)
        if rest.startswith("/"):
            all_ = rest.startswith("//")
            spec = rest[2:] if all_ else rest[1:]
            pat, _, rep = spec.partition("/")
            pat, rep = self.expand_one(pat), self.expand_one(rep)
            return value.replace(pat, rep) if all_ else value.replace(pat, rep, 1)
        if rest.startswith(":"):
            m2 = re.match(r"^:(\d+)(?::(\d+))?$", rest)
            if m2:
                start = int(m2.group(1))
                return value[start:start + int(m2.group(2))] if m2.group(2) else value[start:]
        if rest in (",,", "^^"):
            return value.lower() if rest == ",," else value.upper()
        raise Unsupported(f"shell: ${{{body}}}")

    def substitute(self, src: str) -> str:
        out = self.child(inherit=False).run(src)
        self.stderr_extra.append(out.stderr)
        self.substituted = out.status
        self.vars["?"] = str(out.status)
        return out.stdout.rstrip("\n")


def _trim(value: str, pattern: str, op: str) -> str:
    import fnmatch

    if op in ("#", "##"):
        ends = range(len(value) + 1) if op == "#" else range(len(value), -1, -1)
        for k in ends:
            if fnmatch.fnmatchcase(value[:k], pattern):
                return value[k:]
        return value
    starts = range(len(value), -1, -1) if op == "%" else range(len(value) + 1)
    for k in starts:
        if fnmatch.fnmatchcase(value[k:], pattern):
            return value[:k]
    return value


# ---------------------------------------------------------------------------------------- builtins


def _cd(sh: Shell, argv: list[str], stdin: str) -> Output:
    target = argv[1] if len(argv) > 1 else sh.vars.get("HOME", "/")
    if target == "-":
        target = sh.vars.get("OLDPWD", sh.cwd)
    path = sh.world.norm(target, sh.cwd)
    if not sh.world.is_dir(path):
        return Output("", f"bash: cd: {target}: No such file or directory\n", 1)
    sh.vars["OLDPWD"] = sh.cwd
    sh.cwd = path
    sh.vars["PWD"] = path
    return Output()


def _export(sh: Shell, argv: list[str], stdin: str) -> Output:
    for a in argv[1:]:
        if a.startswith("-"):
            continue
        if "=" in a:
            name, value = a.split("=", 1)
            sh.vars[name] = value
    return Output()


def _unset(sh: Shell, argv: list[str], stdin: str) -> Output:
    for a in argv[1:]:
        if not a.startswith("-"):
            sh.vars.pop(a, None)
    return Output()


def _set(sh: Shell, argv: list[str], stdin: str) -> Output:
    """-e and -o pipefail; -u, -x and the like are accepted and ignored."""
    args = argv[1:]
    for i, a in enumerate(args):
        if a[:1] in ("-", "+"):
            names = args[i + 1:i + 2] if a.endswith("o") else []
            if "e" in a or "errexit" in names:
                sh.errexit = a[0] == "-"
            if "pipefail" in names:
                sh.pipefail = a[0] == "-"
    return Output()


def _ignored(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output()


def _let(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output(status=int([Arithmetic(a, sh.vars).result() for a in argv[1:]][-1:] in ([], [0])))


def _exit(sh: Shell, argv: list[str], stdin: str) -> Output:
    raise ShellExit(int(argv[1]) if len(argv) > 1 and argv[1].lstrip("-").isdigit() else sh.status)


def _loop_jump(sh: Shell, argv: list[str], stdin: str) -> Output:
    if not sh.loops:
        return Output("", f"bash: {argv[0]}: only meaningful in a `for', `while', or `until' loop\n")
    levels = int(argv[1]) if len(argv) > 1 and argv[1].isdigit() and int(argv[1]) > 0 else 1
    raise LoopJump(argv[0], min(levels, sh.loops))


def _read(sh: Shell, argv: list[str], stdin: str) -> Output:
    names = [a for a in argv[1:] if not a.startswith("-")]
    line = sh.read_line()
    if line is None:
        if stdin:  # `read x <<< "..."` or a pipe into read
            line = stdin.split("\n", 1)[0]
        else:
            return Output(status=1)
    names = names or ["REPLY"]
    parts = line.split(None, len(names) - 1) if line.strip() else []
    for k, name in enumerate(names):
        sh.vars[name] = parts[k] if k < len(parts) else ""
    return Output()


def _source(sh: Shell, argv: list[str], stdin: str) -> Output:
    if len(argv) < 2:
        return Output("", "bash: source: filename argument required\n", 2)
    text = sh.world.read(sh.world.norm(argv[1], sh.cwd))
    tree = parse(text)
    return sh.exec_seq(tree, stdin)


def _true(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output()


def _false(sh: Shell, argv: list[str], stdin: str) -> Output:
    return Output(status=1)


def _shell(sh: Shell, argv: list[str], stdin: str) -> Output:
    """bash / sh: `-c 'commands'`, a script file, or commands on stdin."""
    args = argv[1:]
    commands = False
    while args and args[0][:1] in ("-", "+") and len(args[0]) > 1 and not commands:
        commands = re.fullmatch(r"-[a-z]*c[a-z]*", args[0]) is not None  # -c, -lc, -xc
        if not commands:  # -e, -x, -l and the like: accepted and ignored
            args = args[2:] if args[0] in ("-o", "+o", "-O", "+O", "--rcfile", "--init-file") else args[1:]
    if commands:
        if len(args) < 2:
            return Output("", f"{argv[0]}: -c: option requires an argument\n", 2)
        sub = sh.child(inherit=False)
        out = sub.run(args[1])
        sh.stderr_extra += sub.stderr_extra
        return out
    if args:
        path = sh.world.norm(args[0], sh.cwd)
        if not sh.world.is_file(path) and "/" not in args[0]:  # then bash looks along the PATH
            path = next((sh.world.norm(p) for p in sh.programs(args[0])), path)
        return sh.run_script(path, args[1:], stdin)
    return sh.child(inherit=False).run(stdin)


def _exec(sh: Shell, argv: list[str], stdin: str) -> Output:
    """`exec command`: the command takes the shell's place, so nothing after it runs."""
    args = argv[1:]
    while args and args[0].startswith("-"):
        args = args[2:] if args[0] == "-a" else args[1:]
    if not args:
        raise Unsupported("exec without a command")  # it would redirect the rest of the script
    if not sh.programs(args[0]):  # a builtin has no file to become
        why = f"{args[0]}: No such file or directory" if "/" in args[0] else f"exec: {args[0]}: not found"
        out = Output("", f"bash: {why}\n", 127)
    else:
        out = sh.run_argv(args, stdin)
    done = ShellExit(out.status)
    done.stdout, done.stderr = out.stdout, out.stderr
    raise done


def _compgen(sh: Shell, argv: list[str], stdin: str) -> Output:
    from dmgate.agent.commands import KEYWORDS

    kinds = [a for a in argv[1:] if a.startswith("-")]
    prefix = next((a for a in argv[1:] if not a.startswith("-")), "")
    builtins = sorted(BUILTINS.keys() | BUILTIN_PROGRAMS)
    words = {"-b": [builtins], "-k": [list(KEYWORDS)],
             "-c": [list(KEYWORDS), builtins, *(sh.world.listdir(sh.world.norm(d)) for d in sh.path_dirs())]}
    if len(kinds) != 1 or kinds[0] not in words:
        raise Unsupported(f"compgen {' '.join(kinds)}")
    found = [w for group in words[kinds[0]] for w in group if w.startswith(prefix)]
    return Output("".join(f"{w}\n" for w in found), "", 0 if found else 1)


def _eval(sh: Shell, argv: list[str], stdin: str) -> Output:
    try:
        tree = parse(" ".join(argv[1:]))
    except ParseError as error:
        return Output("", f"bash: eval: {error}\n", 2)
    return sh.exec_seq(tree, stdin)


DECLARING = ("export", "declare", "local", "typeset", "readonly")


BUILTIN_PROGRAMS = frozenset(("echo", "printf", "pwd", "test", "["))  # builtins that are programs too
BUILTINS = {"cd": _cd, "export": _export, "unset": _unset, "set": _set, "exit": _exit, "read": _read,
            "source": _source, ".": _source, "true": _true, "false": _false, ":": _true, "bash": _shell, "sh": _shell,
            "eval": _eval, "exec": _exec, "compgen": _compgen, "break": _loop_jump, "continue": _loop_jump, "let": _let, "shopt": _ignored, "alias": _ignored,
            "hash": _ignored, "ulimit": _ignored, "trap": _ignored,
            "declare": _export, "local": _export, "typeset": _export, "readonly": _export}
