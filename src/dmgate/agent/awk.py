"""A small awk for the simulated shell: the subset agents use in pipelines.

Patterns (BEGIN, END, /regex/, expressions), actions with print, printf, if/else, for, for-in,
while, next, exit, assignments and arrays; fields ($0, $1, $NF), NR, NF, FS, OFS; the functions
length, substr, index, split, sub, gsub, match, tolower, toupper, sprintf, int. `-F` and `-v` are
supported. Anything else raises Unsupported.
"""

from __future__ import annotations

import re
from typing import Any

from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output, ToolError

TOKEN = re.compile(r"""
    (?P<ws>[ \t\r]+|\\\n|\#[^\n]*)
  | (?P<nl>\n)
  | (?P<num>\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\+\+|--|\+=|-=|\*=|/=|%=|\^=|==|!=|<=|>=|&&|\|\||!~|>>|[-+*/%^!<>=~?:,;{}()\[\]$|])
""", re.X)

KEYWORDS = {"BEGIN", "END", "print", "printf", "if", "else", "for", "in", "while", "do", "next", "exit",
            "delete", "getline", "return", "function", "break", "continue", "nextfile"}
BUILTINS = {"length", "substr", "index", "split", "sub", "gsub", "match", "tolower", "toupper", "sprintf", "int",
            "system", "srand", "rand", "sqrt", "log", "exp", "sin", "cos", "atan2", "close", "fflush"}


def tokenize(src: str) -> list[tuple[str, str]]:
    toks: list[tuple[str, str]] = []
    i = 0
    while i < len(src):
        if src[i] == "/" and _regex_allowed(toks):
            j = i + 1
            while j < len(src) and src[j] != "/":
                if src[j] == "\n":
                    raise ToolError("awk: syntax error: unterminated regular expression")
                j += 2 if src[j] == "\\" else 1
            toks.append(("re", src[i + 1:j]))
            i = j + 1
            continue
        m = TOKEN.match(src, i)
        if not m:
            raise ToolError(f"awk: syntax error at source line 1 near `{src[i:i + 10]}'")
        kind = m.lastgroup
        if kind != "ws":
            toks.append((kind, m.group(0)))
        i = m.end()
    return toks


def _regex_allowed(toks: list[tuple[str, str]]) -> bool:
    if not toks:
        return True
    kind, text = toks[-1]
    if kind in ("num", "str", "name", "re"):
        return kind == "name" and text in KEYWORDS
    return text not in (")", "]", "$", "++", "--")


def _unescape(s: str) -> str:
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "/": "/"}.get(m.group(1),
                                                                                              "\\" + m.group(1)), s)


class Parser:
    def __init__(self, toks: list[tuple[str, str]]):
        self.t = toks
        self.i = 0

    def peek(self, k: int = 0) -> tuple[str, str]:
        return self.t[self.i + k] if self.i + k < len(self.t) else ("eof", "")

    def at(self, text: str) -> bool:
        kind, t = self.peek()
        return t == text and kind in ("op", "name")

    def eat(self, text: str) -> None:
        if not self.at(text):
            raise ToolError(f"awk: syntax error: expected `{text}' near `{self.peek()[1]}'")
        self.i += 1

    def newlines(self) -> None:
        while self.peek()[0] == "nl" or self.at(";"):
            self.i += 1

    def program(self) -> list[tuple[Any, Any]]:
        items = []
        self.newlines()
        while self.peek()[0] != "eof":
            if self.at("function"):
                raise Unsupported("awk function")
            if self.at("BEGIN") or self.at("END"):
                pattern = self.peek()[1]
                self.i += 1
            elif self.at("{"):
                pattern = None
            else:
                pattern = self.expr()
                if self.at(","):
                    raise Unsupported("awk range patterns")
            action = self.block() if self.at("{") else None
            items.append((pattern, action))
            self.newlines()
        return items

    def block(self) -> list[Any]:
        self.eat("{")
        stmts = []
        self.newlines()
        while not self.at("}"):
            stmts.append(self.statement())
            self.newlines()
        self.eat("}")
        return stmts

    def simple_or_block(self) -> list[Any]:
        self.newlines()
        if self.at("{"):
            return self.block()
        return [self.statement()]

    def statement(self) -> Any:
        kind, text = self.peek()
        if self.at("{"):
            return ("block", self.block())
        if text in ("print", "printf") and kind == "name":
            self.i += 1
            args = []
            paren = self.at("(") and self._paren_list()
            if paren:
                self.eat("(")
                args = self.expr_list()
                self.eat(")")
            elif not (self.peek()[0] in ("nl", "eof") or self.at(";") or self.at("}")):
                args = self.expr_list(no_gt=True)
            if self.at(">") or self.at(">>") or self.at("|"):
                raise Unsupported("awk output redirection")
            return (text, args)
        if text == "if" and kind == "name":
            self.i += 1
            self.eat("(")
            cond = self.expr()
            self.eat(")")
            then = self.simple_or_block()
            save = self.i
            self.newlines()
            if self.at("else"):
                self.i += 1
                return ("if", cond, then, self.simple_or_block())
            self.i = save
            return ("if", cond, then, None)
        if text == "while" and kind == "name":
            self.i += 1
            self.eat("(")
            cond = self.expr()
            self.eat(")")
            return ("while", cond, self.simple_or_block())
        if text == "for" and kind == "name":
            self.i += 1
            self.eat("(")
            if self.peek()[0] == "name" and self.peek(1)[1] == "in":
                var = self.peek()[1]
                self.i += 2
                arr = self.peek()[1]
                self.i += 1
                self.eat(")")
                return ("forin", var, arr, self.simple_or_block())
            init = None if self.at(";") else self.expr()
            self.eat(";")
            cond = None if self.at(";") else self.expr()
            self.eat(";")
            step = None if self.at(")") else self.expr()
            self.eat(")")
            return ("for", init, cond, step, self.simple_or_block())
        if text in ("next", "exit", "break", "continue") and kind == "name":
            self.i += 1
            arg = None
            if text == "exit" and not (self.peek()[0] in ("nl", "eof") or self.at(";") or self.at("}")):
                arg = self.expr()
            return (text, arg)
        if text == "delete" and kind == "name":
            self.i += 1
            name = self.peek()[1]
            self.i += 1
            key = None
            if self.at("["):
                self.i += 1
                key = self.expr_list()
                self.eat("]")
            return ("delete", name, key)
        if text in ("getline", "return", "do", "nextfile") and kind == "name":
            raise Unsupported(f"awk {text}")
        return ("expr", self.expr())

    def _paren_list(self) -> bool:
        depth, k = 0, 0
        while True:
            kind, t = self.peek(k)
            if kind == "eof":
                return False
            if t == "(":
                depth += 1
            elif t == ")":
                depth -= 1
                if depth == 0:
                    nxt = self.peek(k + 1)
                    return nxt[0] in ("nl", "eof") or nxt[1] in (";", "}", ">", ">>", "|")
            k += 1

    def expr_list(self, no_gt: bool = False) -> list[Any]:
        items = [self.expr(no_gt)]
        while self.at(","):
            self.i += 1
            self.newlines()
            items.append(self.expr(no_gt))
        return items

    def expr(self, no_gt: bool = False) -> Any:
        return self.ternary(no_gt)

    def ternary(self, no_gt: bool) -> Any:
        cond = self.assignment(no_gt)
        if self.at("?"):
            self.i += 1
            a = self.ternary(no_gt)
            self.eat(":")
            b = self.ternary(no_gt)
            return ("?", cond, a, b)
        return cond

    def assignment(self, no_gt: bool) -> Any:
        left = self.or_(no_gt)
        if self.peek()[1] in ("=", "+=", "-=", "*=", "/=", "%=", "^=") and self.peek()[0] == "op":
            if left[0] not in ("var", "field", "index"):
                raise ToolError("awk: syntax error: assignment to a non-variable")
            op = self.peek()[1]
            self.i += 1
            return ("assign", op, left, self.assignment(no_gt))
        return left

    def or_(self, no_gt: bool) -> Any:
        left = self.and_(no_gt)
        while self.at("||"):
            self.i += 1
            self.newlines()
            left = ("||", left, self.and_(no_gt))
        return left

    def and_(self, no_gt: bool) -> Any:
        left = self.in_(no_gt)
        while self.at("&&"):
            self.i += 1
            self.newlines()
            left = ("&&", left, self.in_(no_gt))
        return left

    def in_(self, no_gt: bool) -> Any:
        left = self.match(no_gt)
        while self.at("in"):
            self.i += 1
            left = ("in", left, self.peek()[1])
            self.i += 1
        return left

    def match(self, no_gt: bool) -> Any:
        left = self.compare(no_gt)
        while self.at("~") or self.at("!~"):
            op = self.peek()[1]
            self.i += 1
            left = (op, left, self.compare(no_gt))
        return left

    def compare(self, no_gt: bool) -> Any:
        left = self.concat(no_gt)
        ops = ("<", "<=", "==", "!=", ">=") + (() if no_gt else (">",))
        if self.peek()[0] == "op" and self.peek()[1] in ops:
            op = self.peek()[1]
            self.i += 1
            return ("cmp", op, left, self.concat(no_gt))
        return left

    def concat(self, no_gt: bool) -> Any:
        left = self.additive()
        while self._starts_operand():
            left = ("concat", left, self.additive())
        return left

    def _starts_operand(self) -> bool:
        """Can the next token start an operand of a concatenation? (`-`, `+` and `++` are read as
        binary or postfix operators instead.)"""
        kind, text = self.peek()
        if kind in ("num", "str"):
            return True
        if kind == "name":
            return text not in KEYWORDS
        return kind == "op" and text in ("$", "(")

    def additive(self) -> Any:
        left = self.term()
        while self.peek()[0] == "op" and self.peek()[1] in ("+", "-"):
            op = self.peek()[1]
            self.i += 1
            left = ("bin", op, left, self.term())
        return left

    def term(self) -> Any:
        left = self.unary()
        while self.peek()[0] == "op" and self.peek()[1] in ("*", "/", "%"):
            op = self.peek()[1]
            self.i += 1
            left = ("bin", op, left, self.unary())
        return left

    def unary(self) -> Any:
        if self.at("!"):
            self.i += 1
            return ("not", self.unary())
        if self.at("-"):
            self.i += 1
            return ("neg", self.unary())
        if self.at("+"):
            self.i += 1
            return ("num", self.unary())
        return self.power()

    def power(self) -> Any:
        left = self.postfix()
        if self.at("^"):
            self.i += 1
            return ("bin", "^", left, self.unary())
        return left

    def postfix(self) -> Any:
        if self.at("++") or self.at("--"):
            op = self.peek()[1]
            self.i += 1
            target = self.primary()
            return ("pre", op, target)
        node = self.primary()
        if (self.at("++") or self.at("--")) and node[0] in ("var", "field", "index"):
            op = self.peek()[1]
            self.i += 1
            return ("post", op, node)
        return node

    def primary(self) -> Any:
        kind, text = self.peek()
        self.i += 1
        if kind == "num":
            return ("const", float(text))
        if kind == "str":
            return ("const", _unescape(text[1:-1]))
        if kind == "re":
            return ("regex", text)
        if text == "$":
            return ("field", self.postfix_operand())
        if text == "(":
            e = self.expr()
            self.eat(")")
            return e
        if kind == "name":
            if text in BUILTINS:
                if text == "length" and not self.at("("):
                    return ("call", "length", [])
                self.eat("(")
                args = [] if self.at(")") else self.expr_list()
                self.eat(")")
                return ("call", text, args)
            if self.at("["):
                self.i += 1
                key = self.expr_list()
                self.eat("]")
                return ("index", text, key)
            if self.at("(") and text not in KEYWORDS:
                raise Unsupported("awk user functions")
            return ("var", text)
        raise ToolError(f"awk: syntax error near `{text}'")

    def postfix_operand(self) -> Any:
        if self.at("("):
            self.i += 1
            e = self.expr()
            self.eat(")")
            return e
        kind, text = self.peek()
        if kind == "num":
            self.i += 1
            return ("const", float(text))
        if kind == "name":
            self.i += 1
            return ("var", text)
        if self.at("$"):
            self.i += 1
            return ("field", self.postfix_operand())
        raise ToolError(f"awk: syntax error near `${text}'")


class Next(Exception):
    pass


class Exit(Exception):
    def __init__(self, status: int):
        self.status = status


class Break(Exception):
    pass


class Continue(Exception):
    pass


def num(v: Any) -> float:
    if isinstance(v, float):
        return v
    m = re.match(r"\s*[-+]?(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)", str(v))
    return float(m.group(0)) if m else 0.0


def text(v: Any) -> str:
    if isinstance(v, float):
        return str(int(v)) if v == int(v) and abs(v) < 1e16 else f"{v:.6g}"
    return str(v)


def looks_numeric(v: Any) -> bool:
    return isinstance(v, float) or bool(re.fullmatch(r"\s*[-+]?(\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+)\s*", str(v)))


class Interp:
    def __init__(self, fs: str | None, assigns: dict[str, str]):
        self.vars: dict[str, Any] = {"OFS": " ", "ORS": "\n", "SUBSEP": "\x1c", "NR": 0.0, "NF": 0.0, "FNR": 0.0,
                                     "FS": fs if fs is not None else " ", "FILENAME": ""}
        self.vars.update(assigns)
        self.arrays: dict[str, dict[str, Any]] = {}
        self.fields: list[str] = [""]
        self.out: list[str] = []
        self.steps = 0

    def set_record(self, line: str) -> None:
        fs = text(self.vars.get("FS", " "))
        if fs == " ":
            parts = line.split()
        elif len(fs) == 1 and fs != "\\":
            parts = line.split(fs) if line else []
        else:
            parts = re.split(fs, line) if line else []
        self.fields = [line] + parts
        self.vars["NF"] = float(len(parts))

    def rebuild(self) -> None:
        self.fields[0] = text(self.vars["OFS"]).join(self.fields[1:])

    def get_field(self, k: int) -> str:
        if k < 0:
            raise ToolError("awk: trying to access out of range field")
        return self.fields[k] if k < len(self.fields) else ""

    def set_field(self, k: int, value: str) -> None:
        if k == 0:
            self.set_record(value)
            return
        while len(self.fields) <= k:
            self.fields.append("")
        self.fields[k] = value
        self.vars["NF"] = float(len(self.fields) - 1)
        self.rebuild()

    def lvalue_get(self, node: Any) -> Any:
        if node[0] == "var":
            return self.vars.get(node[1], "")
        if node[0] == "field":
            return self.get_field(int(num(self.ev(node[1]))))
        key = self.key(node[2])
        return self.arrays.setdefault(node[1], {}).get(key, "")

    def lvalue_set(self, node: Any, value: Any) -> Any:
        if node[0] == "var":
            self.vars[node[1]] = value
            if node[1] == "NF":
                n = int(num(value))
                self.fields = self.fields[:n + 1] + [""] * max(0, n + 1 - len(self.fields))
                self.rebuild()
        elif node[0] == "field":
            self.set_field(int(num(self.ev(node[1]))), text(value))
        else:
            self.arrays.setdefault(node[1], {})[self.key(node[2])] = value
        return value

    def key(self, exprs: list[Any]) -> str:
        return text(self.vars["SUBSEP"]).join(text(self.ev(e)) for e in exprs)

    def truth(self, v: Any) -> bool:
        if isinstance(v, float):
            return v != 0
        if looks_numeric(v):  # input that looks like a number counts as one
            return num(v) != 0
        return v != ""

    def regex(self, node: Any) -> re.Pattern[str]:
        from dmgate.agent.regex import compile_regex

        pattern = node[1] if node[0] == "regex" else text(self.ev(node))
        return compile_regex(pattern, extended=True, awk=True)

    def ev(self, node: Any) -> Any:
        self.steps += 1
        if self.steps > 2_000_000:
            raise ToolError("awk: program ran too long")
        op = node[0]
        if op == "const":
            return node[1]
        if op == "regex":
            return 1.0 if self.regex(node).search(self.fields[0]) else 0.0
        if op == "var":
            name = node[1]
            if name in ("NR", "NF", "FNR"):
                return self.vars[name]
            return self.vars.get(name, "")
        if op == "field":
            v = self.get_field(int(num(self.ev(node[1]))))
            return v
        if op == "index":
            return self.arrays.setdefault(node[1], {}).get(self.key(node[2]), "")
        if op == "assign":
            _, kind, target, value_node = node
            v = self.ev(value_node)
            if kind != "=":
                cur = num(self.lvalue_get(target))
                rhs = num(v)
                v = {"+=": cur + rhs, "-=": cur - rhs, "*=": cur * rhs, "/=": cur / rhs if rhs else _div0(),
                     "%=": cur % rhs if rhs else _div0(), "^=": cur ** rhs}[kind]
            return self.lvalue_set(target, v)
        if op in ("pre", "post"):
            cur = num(self.lvalue_get(node[2]))
            new = cur + (1 if node[1] == "++" else -1)
            self.lvalue_set(node[2], new)
            return new if op == "pre" else cur
        if op == "||":
            return 1.0 if self.truth(self.ev(node[1])) or self.truth(self.ev(node[2])) else 0.0
        if op == "&&":
            return 1.0 if self.truth(self.ev(node[1])) and self.truth(self.ev(node[2])) else 0.0
        if op == "not":
            return 0.0 if self.truth(self.ev(node[1])) else 1.0
        if op == "neg":
            return -num(self.ev(node[1]))
        if op == "num":
            return num(self.ev(node[1]))
        if op in ("~", "!~"):
            hit = bool(self.regex(node[2]).search(text(self.ev(node[1]))))
            return 1.0 if hit == (op == "~") else 0.0
        if op == "in":
            return 1.0 if text(self.ev(node[1])) in self.arrays.get(node[2], {}) else 0.0
        if op == "cmp":
            a, b = self.ev(node[2]), self.ev(node[3])

            def numeric(n: Any, v: Any) -> bool:  # a string constant always compares as a string
                return isinstance(v, float) or (n[0] != "const" and looks_numeric(v))

            if numeric(node[2], a) and numeric(node[3], b):
                x, y = num(a), num(b)
            else:
                x, y = text(a), text(b)
            return 1.0 if {"<": x < y, "<=": x <= y, "==": x == y, "!=": x != y, ">=": x >= y, ">": x > y}[node[1]] else 0.0
        if op == "concat":
            return text(self.ev(node[1])) + text(self.ev(node[2]))
        if op == "bin":
            a, b = num(self.ev(node[2])), num(self.ev(node[3]))
            if node[1] in "/%" and b == 0:
                _div0()
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / (b or 1), "%": a % (b or 1), "^": a ** b}[node[1]]
        if op == "?":
            return self.ev(node[2]) if self.truth(self.ev(node[1])) else self.ev(node[3])
        if op == "call":
            return self.call(node[1], node[2])
        raise ToolError(f"awk: internal error at {op}")

    def call(self, name: str, args: list[Any]) -> Any:
        vals = lambda: [self.ev(a) for a in args]  # noqa: E731
        if name == "length":
            if not args:
                return float(len(self.fields[0]))
            if args[0][0] == "var" and args[0][1] in self.arrays:
                return float(len(self.arrays[args[0][1]]))
            return float(len(text(self.ev(args[0]))))
        if name == "substr":
            v = vals()
            s = text(v[0])
            start = int(round(num(v[1])))
            if len(v) > 2:
                length = int(round(num(v[2])))
                end = start + length
                return s[max(start, 1) - 1:max(end - 1, 0)]
            return s[max(start, 1) - 1:]
        if name == "index":
            v = vals()
            return float(text(v[0]).find(text(v[1])) + 1)
        if name == "split":
            s = text(self.ev(args[0]))
            sep = text(self.ev(args[2])) if len(args) > 2 else text(self.vars["FS"])
            parts = s.split() if sep == " " else (s.split(sep) if len(sep) == 1 else re.split(sep, s))
            self.arrays[args[1][1]] = {str(i): p for i, p in enumerate(parts, 1)}
            return float(len(parts))
        if name in ("sub", "gsub"):
            pattern = self.regex(args[0])
            repl = text(self.ev(args[1]))
            target = args[2] if len(args) > 2 else ("field", ("const", 0.0))
            cur = text(self.lvalue_get(target))
            r = repl.replace("\\&", "\x00").replace("&", "\\g<0>").replace("\x00", "&")
            new, count = pattern.subn(r, cur, count=0 if name == "gsub" else 1)
            self.lvalue_set(target, new)
            return float(count)
        if name == "match":
            v = vals()
            m = self.regex(args[1]).search(text(v[0]))
            self.vars["RSTART"] = float(m.start() + 1) if m else 0.0
            self.vars["RLENGTH"] = float(len(m.group(0))) if m else -1.0
            return self.vars["RSTART"]
        if name == "tolower":
            return text(vals()[0]).lower()
        if name == "toupper":
            return text(vals()[0]).upper()
        if name == "sprintf":
            v = vals()
            return awk_printf(text(v[0]), v[1:])
        if name == "int":
            return float(int(num(vals()[0])))
        if name in ("close", "fflush", "srand"):
            return 0.0
        raise Unsupported(f"awk {name}()")

    def run_stmts(self, stmts: list[Any]) -> None:
        for s in stmts:
            self.run_stmt(s)

    def run_stmt(self, s: Any) -> None:
        kind = s[0]
        if kind == "print":
            values = [text(self.ev(a)) for a in s[1]] if s[1] else [self.fields[0]]
            self.out.append(text(self.vars["OFS"]).join(values) + text(self.vars["ORS"]))
        elif kind == "printf":
            if not s[1]:
                raise ToolError("awk: printf: no format")
            v = [self.ev(a) for a in s[1]]
            self.out.append(awk_printf(text(v[0]), v[1:]))
        elif kind == "expr":
            self.ev(s[1])
        elif kind == "block":
            self.run_stmts(s[1])
        elif kind == "if":
            if self.truth(self.ev(s[1])):
                self.run_stmts(s[2])
            elif s[3] is not None:
                self.run_stmts(s[3])
        elif kind == "while":
            while self.truth(self.ev(s[1])):
                try:
                    self.run_stmts(s[2])
                except Break:
                    break
                except Continue:
                    continue
        elif kind == "for":
            if s[1] is not None:
                self.ev(s[1])
            while s[2] is None or self.truth(self.ev(s[2])):
                try:
                    self.run_stmts(s[4])
                except Break:
                    break
                except Continue:
                    pass
                if s[3] is not None:
                    self.ev(s[3])
        elif kind == "forin":
            for k in list(self.arrays.get(s[2], {})):
                self.vars[s[1]] = k
                try:
                    self.run_stmts(s[3])
                except Break:
                    break
                except Continue:
                    continue
        elif kind == "next":
            raise Next()
        elif kind == "exit":
            raise Exit(int(num(self.ev(s[1]))) if s[1] is not None else 0)
        elif kind == "break":
            raise Break()
        elif kind == "continue":
            raise Continue()
        elif kind == "delete":
            if s[2] is None:
                self.arrays.pop(s[1], None)
            else:
                self.arrays.setdefault(s[1], {}).pop(self.key(s[2]), None)


def _div0() -> float:
    raise ToolError("awk: division by zero")


def awk_printf(fmt: str, args: list[Any]) -> str:
    spec = re.compile(r"%([-+ 0#]*)(\*|\d*)(?:\.(\d+))?([sdifcxXoeEgGu%])")
    used = [0]

    def sub(m: re.Match) -> str:
        flags, width, prec, conv = m.groups()
        if conv == "%":
            return "%"
        arg = args[used[0]] if used[0] < len(args) else ""
        used[0] += 1
        if conv in "diu":
            return ("%" + flags + width + "d") % int(num(arg))
        if conv in "feEgG":
            return ("%" + flags + width + (f".{prec}" if prec else "") + conv) % num(arg)
        if conv in "xXo":
            return ("%" + flags + width + conv) % int(num(arg))
        if conv == "c":
            return text(arg)[:1] if not isinstance(arg, float) else chr(int(arg))
        return ("%" + flags + width + (f".{prec}" if prec else "") + "s") % text(arg)

    return spec.sub(sub, fmt).replace("\\n", "\n").replace("\\t", "\t")


def run(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    fs, assigns, program, files = None, {}, None, []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("-F"):
            fs = a[2:] if len(a) > 2 else args[i + 1]
            if len(a) == 2:
                i += 1
            fs = "\t" if fs in ("\\t", "\t") else fs
        elif a == "-v":
            k, _, v = args[i + 1].partition("=")
            assigns[k] = v
            i += 1
        elif a.startswith("-v") and "=" in a:
            k, _, v = a[2:].partition("=")
            assigns[k] = v
        elif a == "-f":
            raise Unsupported("awk -f")
        elif a == "--":
            pass
        elif program is None:
            program = a
        else:
            files.append(a)
        i += 1
    if program is None:
        return Output("", "usage: awk [-F fs][-v var=value][prog | -f progfile][file ...]\n", 2)
    try:
        items = Parser(tokenize(program)).program()
    except ToolError as error:
        return Output("", f"{error}\n", 2)
    interp = Interp(fs, assigns)
    texts: list[tuple[str, str]] = []
    errors = []
    for f in files:
        if "=" in f and not f.startswith("/"):
            k, _, v = f.partition("=")
            interp.vars[k] = v
            continue
        try:
            texts.append((f, sh.world.read(sh.world.norm(f, sh.cwd))))
        except ToolError:
            errors.append(f"awk: cannot open \"{f}\" (No such file or directory)\n")
    if not files:
        texts = [("", stdin)]
    status = 0
    try:
        try:
            for pattern, action in items:
                if pattern == "BEGIN":
                    interp.run_stmts(action or [])
            if any(p not in ("BEGIN",) for p, _ in items):
                for name, data in texts:
                    interp.vars["FILENAME"] = name
                    interp.vars["FNR"] = 0.0
                    for line in data.split("\n")[:-1] if data.endswith("\n") else (data.split("\n") if data else []):
                        interp.vars["NR"] = num(interp.vars["NR"]) + 1
                        interp.vars["FNR"] = num(interp.vars["FNR"]) + 1
                        interp.set_record(line)
                        try:
                            for pattern, action in items:
                                if pattern in ("BEGIN", "END"):
                                    continue
                                if pattern is None or interp.truth(interp.ev(pattern)):
                                    if action is None:
                                        interp.out.append(interp.fields[0] + text(interp.vars["ORS"]))
                                    else:
                                        interp.run_stmts(action)
                        except Next:
                            continue
        except Exit as done:
            status = done.status
        for pattern, action in items:
            if pattern == "END":
                interp.run_stmts(action or [])
    except Exit as done:
        status = done.status
    except ToolError as error:
        return Output("".join(interp.out), f"{error}\n", 2)
    return Output("".join(interp.out), "".join(errors), status or (2 if errors else 0))
