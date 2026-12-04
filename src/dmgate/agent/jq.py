"""A jq subset for the simulated shell, with paths, so state-file rewrites work as in jq.

Filters: `.`, `..`, `.a`, `.[k]`, `.[]`, slices, `?`, pipes, commas, `//`, comparisons, `and`,
`or`, arithmetic, `as $x`, `if`, `reduce`, array and object construction, string interpolation,
the assignment operators (`=`, `|=`, `+=`, `-=`, `*=`, `/=`, `//=`) and `del`, and the common
builtins (select, map, keys, length, has, to_entries, sort_by, group_by, test, split, join, ...).
Options: -r, -c, -n, -s, -e, -j, -S, --arg, --argjson, --tab, --indent. Anything else raises
Unsupported.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from typing import Any

from dmgate.agent.shell import Shell, Unsupported
from dmgate.agent.world import Output, ToolError


class JqError(Exception):
    pass


TOKEN = re.compile(r"""
    (?P<ws>\s+|\#[^\n]*)
  | (?P<num>\d+\.?\d*(?:[eE][-+]?\d+)?)
  | (?P<format>@[A-Za-z0-9]+)
  | (?P<var>\$[A-Za-z_][A-Za-z0-9_]*)
  | (?P<field>\.[A-Za-z_][A-Za-z0-9_]*)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)
  | (?P<op>\.\.|\?//|//=|\|=|\+=|-=|\*=|/=|%=|==|!=|<=|>=|//|[.\[\]{}(),|:;=<>+\-*/%?])
""", re.X)


def tokenize(src: str) -> list[tuple[str, str]]:
    toks = []
    i = 0
    while i < len(src):
        if src[i] == '"':
            end = _string_end(src, i)
            toks.append(("str", src[i:end]))
            i = end
            continue
        m = TOKEN.match(src, i)
        if not m:
            raise JqError(f"syntax error, unexpected INVALID_CHARACTER at `{src[i:i + 10]}'")
        if m.lastgroup != "ws":
            toks.append((m.lastgroup, m.group(0)))
        i = m.end()
    toks.append(("eof", ""))
    return toks


def _string_end(src: str, i: int) -> int:
    r"""Where the string that opens at `i` ends. A `\( ... )` in it is a program of its own, strings included."""
    i += 1
    while i < len(src) and src[i] != '"':
        if src[i] == "\\":
            i = _paren_end(src, i + 2) if src[i + 1:i + 2] == "(" else i + 2
        else:
            i += 1
    if i >= len(src):
        raise JqError("syntax error, unexpected end of file, expecting QQSTRING_END")
    return i + 1


def _paren_end(src: str, i: int) -> int:
    """Just past the `)` that closes the parenthesis opened before `i`."""
    depth = 1
    while i < len(src) and depth:
        if src[i] == '"':
            i = _string_end(src, i)
            continue
        depth += {"(": 1, ")": -1}.get(src[i], 0)
        i += 1
    if depth:
        raise JqError("syntax error, unexpected end of file")
    return i


class Parser:
    def __init__(self, toks: list[tuple[str, str]]):
        self.t = toks
        self.i = 0

    def peek(self, k: int = 0) -> tuple[str, str]:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def at(self, text: str, kind: str | None = None) -> bool:
        k, t = self.peek()
        return t == text and (kind is None or k == kind) and k in ("op", "name") + ((kind,) if kind else ())

    def eat(self, text: str) -> None:
        if not self.at(text):
            raise JqError(f"syntax error, unexpected `{self.peek()[1] or 'end of file'}', expecting `{text}'")
        self.i += 1

    def parse(self) -> Any:
        node = self.pipe()
        if self.peek()[0] != "eof":
            raise JqError(f"syntax error, unexpected `{self.peek()[1]}'")
        return node

    def pipe(self) -> Any:
        if self.at("def"):
            raise Unsupported("jq def")
        left = self.comma()
        if self.at("as"):
            self.i += 1
            kind, name = self.peek()
            if kind != "var":
                raise Unsupported("jq destructuring")
            self.i += 1
            self.eat("|")
            return ("as", left, name, self.pipe())
        if self.at("|"):
            self.i += 1
            return ("pipe", left, self.pipe())
        return left

    def comma(self) -> Any:
        left = self.alternative()
        while self.at(","):
            self.i += 1
            left = ("comma", left, self.alternative())
        return left

    def alternative(self) -> Any:
        left = self.assignment()
        if self.at("//"):
            self.i += 1
            return ("alt", left, self.alternative())
        return left

    def assignment(self) -> Any:
        left = self.or_()
        if self.peek()[0] == "op" and self.peek()[1] in ("=", "|=", "+=", "-=", "*=", "/=", "%=", "//="):
            op = self.peek()[1]
            self.i += 1
            return ("assign", op, left, self.alternative())
        return left

    def or_(self) -> Any:
        left = self.and_()
        while self.at("or"):
            self.i += 1
            left = ("or", left, self.and_())
        return left

    def and_(self) -> Any:
        left = self.compare()
        while self.at("and"):
            self.i += 1
            left = ("and", left, self.compare())
        return left

    def compare(self) -> Any:
        left = self.additive()
        if self.peek()[0] == "op" and self.peek()[1] in ("==", "!=", "<", "<=", ">", ">="):
            op = self.peek()[1]
            self.i += 1
            return ("cmp", op, left, self.additive())
        return left

    def additive(self) -> Any:
        left = self.multiplicative()
        while self.peek()[0] == "op" and self.peek()[1] in ("+", "-"):
            op = self.peek()[1]
            self.i += 1
            left = ("arith", op, left, self.multiplicative())
        return left

    def multiplicative(self) -> Any:
        left = self.unary()
        while self.peek()[0] == "op" and self.peek()[1] in ("*", "/", "%"):
            op = self.peek()[1]
            self.i += 1
            left = ("arith", op, left, self.unary())
        return left

    def unary(self) -> Any:
        if self.at("-"):
            self.i += 1
            return ("neg", self.postfix())
        return self.postfix()

    def postfix(self) -> Any:
        node = self.primary()
        while True:
            kind, text = self.peek()
            if kind == "field":
                self.i += 1
                node = ("index", node, ("literal", text[1:]))
            elif text == "." and self.peek(1)[0] == "str":
                self.i += 1
                node = ("index", node, self.string())
            elif text == "." and self.peek(1)[1] == "[":
                self.i += 1
            elif text == "[":
                node = self.bracket(node)
            elif text == "?":
                self.i += 1
                node = ("try", node)
            else:
                return node

    def bracket(self, target: Any) -> Any:
        self.eat("[")
        if self.at("]"):
            self.i += 1
            return ("iter", target)
        if self.at(":"):
            self.i += 1
            end = self.pipe()
            self.eat("]")
            return ("slice", target, None, end)
        key = self.pipe()
        if self.at(":"):
            self.i += 1
            end = None if self.at("]") else self.pipe()
            self.eat("]")
            return ("slice", target, key, end)
        self.eat("]")
        return ("index", target, key)

    def string(self) -> Any:
        kind, raw = self.peek()
        self.i += 1
        body = raw[1:-1]
        parts: list[Any] = []
        buf, i = [], 0
        while i < len(body):
            c = body[i]
            if c == "\\" and i + 1 < len(body):
                nxt = body[i + 1]
                if nxt == "(":
                    j = _paren_end(body, i + 2)
                    if buf:
                        parts.append("".join(buf))
                        buf = []
                    parts.append(Parser(tokenize(body[i + 2:j - 1])).parse())
                    i = j
                    continue
                buf.append(json.loads(f'"\\{nxt}"') if nxt in 'nrtbf"\\/' else (
                    chr(int(body[i + 2:i + 6], 16)) if nxt == "u" else nxt))
                i += 6 if nxt == "u" else 2
                continue
            buf.append(c)
            i += 1
        if buf:
            parts.append("".join(buf))
        if all(isinstance(p, str) for p in parts):
            return ("literal", "".join(parts))
        return ("interp", parts)

    def primary(self) -> Any:
        kind, text = self.peek()
        if kind == "num":
            self.i += 1
            return ("literal", float(text) if "." in text or "e" in text.lower() else int(text))
        if kind == "str":
            return self.string()
        if kind == "format":
            self.i += 1
            if self.peek()[0] == "str":
                raise Unsupported("jq format strings with interpolation")
            return ("format", text)
        if kind == "var":
            self.i += 1
            return ("var", text)
        if kind == "field":
            self.i += 1
            return ("index", ("identity",), ("literal", text[1:]))
        if text == ".." and kind == "op":
            self.i += 1
            return ("call", "recurse", [])
        if text == "." and kind == "op":
            self.i += 1
            if self.peek()[0] == "str":
                return ("index", ("identity",), self.string())
            if self.at("["):
                return self.bracket(("identity",))
            return ("identity",)
        if text == "(" and kind == "op":
            self.i += 1
            node = self.pipe()
            self.eat(")")
            return node
        if text == "[" and kind == "op":
            self.i += 1
            if self.at("]"):
                self.i += 1
                return ("array", None)
            node = self.pipe()
            self.eat("]")
            return ("array", node)
        if text == "{" and kind == "op":
            return self.obj()
        if kind == "name":
            if text == "if":
                return self.if_()
            if text == "reduce":
                return self.reduce()
            if text in ("try", "label", "foreach", "def", "import", "include"):
                raise Unsupported(f"jq {text}")
            self.i += 1
            if text in ("true", "false", "null"):
                return ("literal", {"true": True, "false": False, "null": None}[text])
            args = []
            if self.at("("):
                self.i += 1
                args.append(self.pipe())
                while self.at(";"):
                    self.i += 1
                    args.append(self.pipe())
                self.eat(")")
            return ("call", text, args)
        raise JqError(f"syntax error, unexpected `{text or 'end of file'}'")

    def obj(self) -> Any:
        self.eat("{")
        entries = []
        while not self.at("}"):
            kind, text = self.peek()
            if kind == "var":
                self.i += 1
                entries.append((("literal", text[1:]), ("var", text)))
            else:
                if kind == "name":
                    self.i += 1
                    key: Any = ("literal", text)
                elif kind == "str":
                    key = self.string()
                elif text == "(":
                    self.i += 1
                    key = self.pipe()
                    self.eat(")")
                else:
                    raise JqError("syntax error in object construction")
                if self.at(":"):
                    self.i += 1
                    value = self.objval()
                else:
                    value = ("index", ("identity",), key)
                entries.append((key, value))
            if self.at(","):
                self.i += 1
            elif not self.at("}"):
                raise JqError(f"syntax error, unexpected `{self.peek()[1]}' in object")
        self.eat("}")
        return ("object", entries)

    def objval(self) -> Any:
        node = self.alternative()
        while self.at("|"):
            self.i += 1
            node = ("pipe", node, self.alternative())
        return node

    def if_(self) -> Any:
        self.i += 1
        branches = []
        cond = self.pipe()
        self.eat("then")
        branches.append((cond, self.pipe()))
        otherwise = None
        while True:
            if self.at("elif"):
                self.i += 1
                cond = self.pipe()
                self.eat("then")
                branches.append((cond, self.pipe()))
                continue
            if self.at("else"):
                self.i += 1
                otherwise = self.pipe()
            self.eat("end")
            return ("if", branches, otherwise)

    def reduce(self) -> Any:
        self.i += 1
        source = self.postfix()
        self.eat("as")
        kind, name = self.peek()
        self.i += 1
        self.eat("(")
        init = self.pipe()
        self.eat(";")
        update = self.pipe()
        self.eat(")")
        return ("reduce", source, name, init, update)


# ------------------------------------------------------------------------------------ evaluation

Path = tuple | None


def jtype(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    return "object"


def truthy(v: Any) -> bool:
    return v is not None and v is not False


ORDER = {"null": 0, "boolean": 1, "number": 2, "string": 3, "array": 4, "object": 5}


def sort_key(v: Any) -> Any:
    t = jtype(v)
    if t == "array":
        return (ORDER[t], [sort_key(x) for x in v])
    if t == "object":
        return (ORDER[t], sorted(v), [sort_key(v[k]) for k in sorted(v)])
    if t == "boolean":
        return (ORDER[t], int(v))
    return (ORDER[t], v if v is not None else 0)


def getpath(v: Any, path: tuple) -> Any:
    for k in path:
        if v is None:
            return None
        if isinstance(k, str):
            if not isinstance(v, dict):
                raise JqError(f"Cannot index {jtype(v)} with \"{k}\"")
            v = v.get(k)
        else:
            if not isinstance(v, list):
                raise JqError(f"Cannot index {jtype(v)} with number")
            v = v[k] if -len(v) <= k < len(v) else None
    return v


def setpath(v: Any, path: tuple, new: Any) -> Any:
    if not path:
        return new
    k, rest = path[0], path[1:]
    if isinstance(k, str):
        if v is None:
            v = {}
        if not isinstance(v, dict):
            raise JqError(f"Cannot index {jtype(v)} with \"{k}\"")
        out = dict(v)
        out[k] = setpath(v.get(k), rest, new)
        return out
    if v is None:
        v = []
    if not isinstance(v, list):
        raise JqError(f"Cannot index {jtype(v)} with number")
    out = list(v)
    if k < 0:
        k += len(out)
    while len(out) <= k:
        out.append(None)
    out[k] = setpath(out[k], rest, new)
    return out


def delpaths(v: Any, paths: list[tuple]) -> Any:
    for path in sorted(paths, key=lambda p: [sort_key(x) for x in p], reverse=True):
        v = _delpath(v, path)
    return v


def _delpath(v: Any, path: tuple) -> Any:
    if not path:
        return None
    k, rest = path[0], path[1:]
    if v is None:
        return None
    if rest:
        child = v.get(k) if isinstance(v, dict) else (v[k] if isinstance(v, list) and -len(v) <= k < len(v) else None)
        if child is None:
            return v
        out = dict(v) if isinstance(v, dict) else list(v)
        out[k] = _delpath(child, rest)
        return out
    if isinstance(v, dict):
        return {kk: vv for kk, vv in v.items() if kk != k}
    if isinstance(v, list):
        return [x for i, x in enumerate(v) if i != (k if k >= 0 else k + len(v))]
    raise JqError(f"Cannot delete field at index of {jtype(v)}")


class Interp:
    def __init__(self, variables: dict[str, Any]):
        self.vars = dict(variables)
        self.steps = 0

    def ev(self, node: Any, value: Any, path: Path) -> Iterator[tuple[Any, Path]]:
        self.steps += 1
        if self.steps > 1_000_000:
            raise JqError("program ran too long")
        op = node[0]
        if op == "identity":
            yield value, path
        elif op == "literal":
            yield node[1], None
        elif op == "var":
            if node[1] == "$__loc__":
                yield {"file": "<stdin>", "line": 1}, None
                return
            if node[1] not in self.vars:
                raise JqError(f"{node[1]} is not defined")
            yield self.vars[node[1]], None
        elif op == "index":
            for target, tpath in self.ev(node[1], value, path):
                for key, _ in self.ev(node[2], value, None):
                    yield self.index(target, key), (tpath + (key,) if tpath is not None else None)
        elif op == "slice":
            for target, tpath in self.ev(node[1], value, path):
                starts = [s for s, _ in self.ev(node[2], value, None)] if node[2] else [None]
                ends = [e for e, _ in self.ev(node[3], value, None)] if node[3] else [None]
                for s in starts:
                    for e in ends:
                        if target is None:
                            yield None, None
                        elif isinstance(target, (list, str)):
                            yield target[None if s is None else int(s):None if e is None else int(e)], None
                        else:
                            raise JqError(f"Cannot index {jtype(target)} with object")
        elif op == "iter":
            for target, tpath in self.ev(node[1], value, path):
                if isinstance(target, list):
                    for i, x in enumerate(target):
                        yield x, (tpath + (i,) if tpath is not None else None)
                elif isinstance(target, dict):
                    for k, x in target.items():
                        yield x, (tpath + (k,) if tpath is not None else None)
                else:
                    raise JqError(f"Cannot iterate over {jtype(target)}" + (f" ({json.dumps(target)})" if target is not None else ""))
        elif op == "try":
            try:
                yield from list(self.ev(node[1], value, path))
            except JqError:
                return
        elif op == "pipe":
            for v1, p1 in self.ev(node[1], value, path):
                yield from self.ev(node[2], v1, p1)
        elif op == "comma":
            yield from self.ev(node[1], value, path)
            yield from self.ev(node[2], value, path)
        elif op == "alt":
            found = False
            try:
                for v, p in self.ev(node[1], value, path):
                    if truthy(v):
                        found = True
                        yield v, p
            except JqError:
                pass
            if not found:
                yield from self.ev(node[2], value, path)
        elif op == "as":
            for v, _ in self.ev(node[1], value, None):
                saved = self.vars.get(node[2])
                self.vars[node[2]] = v
                try:
                    yield from list(self.ev(node[3], value, path))
                finally:
                    if saved is None:
                        self.vars.pop(node[2], None)
                    else:
                        self.vars[node[2]] = saved
        elif op == "assign":
            yield from self.assign(node, value)
        elif op in ("or", "and"):
            for a, _ in self.ev(node[1], value, None):
                if op == "or" and truthy(a):
                    yield True, None
                    continue
                if op == "and" and not truthy(a):
                    yield False, None
                    continue
                for b, _ in self.ev(node[2], value, None):
                    yield truthy(b), None
        elif op == "cmp":
            for b, _ in self.ev(node[3], value, None):
                for a, _ in self.ev(node[2], value, None):
                    yield self.compare(node[1], a, b), None
        elif op == "arith":
            for b, _ in self.ev(node[3], value, None):
                for a, _ in self.ev(node[2], value, None):
                    yield self.arith(node[1], a, b), None
        elif op == "neg":
            for a, _ in self.ev(node[1], value, None):
                if not isinstance(a, (int, float)) or isinstance(a, bool):
                    raise JqError(f"{jtype(a)} cannot be negated")
                yield -a, None
        elif op == "array":
            yield ([v for v, _ in self.ev(node[1], value, None)] if node[1] else []), None
        elif op == "object":
            yield from self.build_object(node[1], value)
        elif op == "interp":
            results = [""]
            for part in node[1]:
                if isinstance(part, str):
                    results = [r + part for r in results]
                else:
                    results = [r + (v if isinstance(v, str) else dumps(v)) for r in results
                               for v, _ in self.ev(part, value, None)]
            for r in results:
                yield r, None
        elif op == "if":
            yield from self.if_(node[1], node[2], value, path)
        elif op == "reduce":
            accs = [a for a, _ in self.ev(node[3], value, None)]
            for acc in accs:
                for item, _ in self.ev(node[1], value, None):
                    self.vars[node[2]] = item
                    results = [r for r, _ in self.ev(node[4], acc, None)]
                    acc = results[-1] if results else None
                yield acc, None
        elif op == "format":
            yield self.format(node[1], value), None
        elif op == "call":
            yield from self.call(node[1], node[2], value, path)
        else:
            raise JqError(f"internal: {op}")

    def if_(self, branches: list, otherwise: Any, value: Any, path: Path) -> Iterator[tuple[Any, Path]]:
        if not branches:
            if otherwise is None:
                yield value, path
            else:
                yield from self.ev(otherwise, value, path)
            return
        cond, then = branches[0]
        for c, _ in self.ev(cond, value, None):
            if truthy(c):
                yield from self.ev(then, value, path)
            else:
                yield from self.if_(branches[1:], otherwise, value, path)

    def build_object(self, entries: list, value: Any) -> Iterator[tuple[Any, Path]]:
        results: list[dict] = [{}]
        for key_node, val_node in entries:
            keys = [k for k, _ in self.ev(key_node, value, None)]
            vals = [v for v, _ in self.ev(val_node, value, None)]
            new = []
            for r in results:
                for k in keys:
                    if not isinstance(k, str):
                        raise JqError(f"Object keys must be strings")
                    for v in vals:
                        new.append({**r, k: v})
            results = new
        for r in results:
            yield r, None

    def index(self, target: Any, key: Any) -> Any:
        if target is None:
            return None
        if isinstance(key, str):
            if not isinstance(target, dict):
                raise JqError(f"Cannot index {jtype(target)} with \"{key}\"")
            return target.get(key)
        if isinstance(key, (int, float)) and not isinstance(key, bool):
            if not isinstance(target, list):
                raise JqError(f"Cannot index {jtype(target)} with number")
            k = int(key)
            return target[k] if -len(target) <= k < len(target) else None
        raise JqError(f"Cannot index {jtype(target)} with {jtype(key)}")

    def compare(self, op: str, a: Any, b: Any) -> bool:
        if op == "==":
            return sort_key(a) == sort_key(b)
        if op == "!=":
            return sort_key(a) != sort_key(b)
        ka, kb = sort_key(a), sort_key(b)
        return {"<": ka < kb, "<=": ka <= kb, ">": ka > kb, ">=": ka >= kb}[op]

    def arith(self, op: str, a: Any, b: Any) -> Any:
        if op == "+":
            if a is None:
                return b
            if b is None:
                return a
            if isinstance(a, dict) and isinstance(b, dict):
                return {**a, **b}
            if type(a) is type(b) or (jtype(a) == jtype(b) == "number"):
                return a + b
        elif op == "-":
            if isinstance(a, list) and isinstance(b, list):
                return [x for x in a if all(sort_key(x) != sort_key(y) for y in b)]
            if jtype(a) == jtype(b) == "number":
                return a - b
        elif op == "*":
            if jtype(a) == jtype(b) == "number":
                return a * b
        elif op == "/":
            if jtype(a) == jtype(b) == "number":
                if b == 0:
                    raise JqError(f"{dumps(a)} and {dumps(b)} cannot be divided because the divisor is zero")
                r = a / b
                return int(r) if r == int(r) else r
            if isinstance(a, str) and isinstance(b, str):
                return a.split(b)
        elif op == "%":
            if jtype(a) == jtype(b) == "number":
                if int(b) == 0:
                    raise JqError("cannot be divided because the divisor is zero")
                return int(a) % int(b)
        raise JqError(f"{jtype(a)} ({dumps(a)}) and {jtype(b)} ({dumps(b)}) cannot be {_verb(op)}")

    def paths(self, node: Any, value: Any) -> list[tuple]:
        out = []
        for _, p in self.ev(node, value, ()):
            if p is None:
                raise JqError("Invalid path expression")
            out.append(p)
        return out

    def assign(self, node: Any, value: Any) -> Iterator[tuple[Any, Path]]:
        _, op, lhs, rhs = node
        if op == "|=":
            result = value
            for p in self.paths(lhs, value):
                current = getpath(result, p)
                outs = [v for v, _ in self.ev(rhs, current, None)]
                result = setpath(result, p, outs[0]) if outs else delpaths(result, [p])
            yield result, None
            return
        for r, _ in self.ev(rhs, value, None):
            result = value
            for p in self.paths(lhs, value):
                if op == "=":
                    new = r
                elif op == "//=":
                    cur = getpath(result, p)
                    new = cur if truthy(cur) else r
                else:
                    new = self.arith(op[0], getpath(result, p), r)
                result = setpath(result, p, new)
            yield result, None

    def format(self, name: str, v: Any) -> str:
        if name == "@json":
            return dumps(v)
        if name == "@text":
            return v if isinstance(v, str) else dumps(v)
        if name in ("@csv", "@tsv"):
            if not isinstance(v, list):
                raise JqError(f"{jtype(v)} cannot be {name[1:]}-formatted, only an array can be")
            cells = []
            for x in v:
                if isinstance(x, str):
                    cells.append('"' + x.replace('"', '""') + '"' if name == "@csv" else
                                 x.replace("\\", "\\\\").replace("\t", "\\t"))
                else:
                    cells.append(dumps(x) if x is not None else "")
            return ("," if name == "@csv" else "\t").join(cells)
        if name == "@sh":
            items = v if isinstance(v, list) else [v]
            return " ".join("'" + x.replace("'", "'\\''") + "'" if isinstance(x, str) else dumps(x) for x in items)
        if name == "@base64":
            import base64

            return base64.b64encode((v if isinstance(v, str) else dumps(v)).encode()).decode()
        if name == "@uri":
            import urllib.parse

            return urllib.parse.quote(v if isinstance(v, str) else dumps(v), safe="-_.~")
        if name == "@html":
            import html

            return html.escape(v if isinstance(v, str) else dumps(v))
        raise Unsupported(f"jq {name}")

    def one(self, node: Any, value: Any) -> Any:
        vals = [v for v, _ in self.ev(node, value, None)]
        if not vals:
            raise JqError("argument produced no value")
        return vals[0]

    def call(self, name: str, args: list[Any], value: Any, path: Path) -> Iterator[tuple[Any, Path]]:
        n = len(args)
        if name == "empty":
            return
        if name == "not":
            yield not truthy(value), None
        elif name == "select" and n == 1:
            for c, _ in self.ev(args[0], value, None):
                if truthy(c):
                    yield value, path
        elif name == "recurse" and n == 0:
            yield from self.recurse(value, path)
        elif name == "error":
            raise JqError(self.one(args[0], value) if n else value)
        elif name in ("first", "last") and n == 1:
            results = list(self.ev(args[0], value, path))
            if results:
                yield results[0] if name == "first" else results[-1]
        elif name == "first" and n == 0:
            yield self.index(value, 0), (path + (0,) if path is not None else None)
        elif name == "last" and n == 0:
            yield self.index(value, -1), (path + (-1,) if path is not None else None)
        elif name == "limit" and n == 2:
            k = int(self.one(args[0], value))
            for i, item in enumerate(self.ev(args[1], value, path)):
                if i >= k:
                    break
                yield item
        elif name == "getpath" and n == 1:
            for p, _ in self.ev(args[0], value, None):
                yield getpath(value, tuple(p)), (path + tuple(p) if path is not None else None)
        elif name == "range":
            bounds = [self.one(a, value) for a in args]
            start, end = (0, bounds[0]) if n == 1 else (bounds[0], bounds[1])
            step = bounds[2] if n == 3 else 1
            k = start
            while (k < end if step > 0 else k > end):
                yield k, None
                k += step
        elif name == "path" and n == 1:
            for p in self.paths(args[0], value):
                yield list(p), None
        elif name == "paths" and n == 0:
            for _, p in self.recurse(value, ()):
                if p:
                    yield list(p), None
        elif name == "del" and n == 1:
            yield delpaths(value, self.paths(args[0], value)), None
        elif name == "to_entries":
            yield [{"key": k, "value": v} for k, v in self._items(value)], None
        elif name == "from_entries":
            out = {}
            for e in value:
                k = e.get("key", e.get("k", e.get("name", e.get("Name", e.get("Key")))))
                out[k if isinstance(k, str) else dumps(k)] = e.get("value", e.get("v", e.get("Value")))
            yield out, None
        elif name == "with_entries" and n == 1:
            entries = [{"key": k, "value": v} for k, v in self._items(value)]
            mapped = [r for e in entries for r, _ in self.ev(args[0], e, None)]
            yield {e["key"]: e.get("value") for e in mapped}, None
        elif name == "map" and n == 1:
            yield [r for x in self._values(value) for r, _ in self.ev(args[0], x, None)], None
        elif name == "map_values" and n == 1:
            if isinstance(value, dict):
                out = {}
                for k, v in value.items():
                    rs = [r for r, _ in self.ev(args[0], v, None)]
                    if rs:
                        out[k] = rs[0]
                yield out, None
            else:
                yield [rs[0] for x in self._values(value) for rs in [[r for r, _ in self.ev(args[0], x, None)]] if rs], None
        else:
            yield from self.builtin(name, args, value)

    def builtin(self, name: str, args: list[Any], value: Any) -> Iterator[tuple[Any, Path]]:
        n = len(args)
        arg = (lambda i: self.one(args[i], value))  # noqa: E731
        if name == "length":
            if value is None:
                yield 0, None
            elif isinstance(value, bool):
                raise JqError("boolean has no length")
            elif isinstance(value, (int, float)):
                yield abs(value), None
            else:
                yield len(value), None
        elif name in ("keys", "keys_unsorted"):
            if isinstance(value, dict):
                yield (sorted(value) if name == "keys" else list(value)), None
            elif isinstance(value, list):
                yield list(range(len(value))), None
            else:
                raise JqError(f"{jtype(value)} has no keys")
        elif name == "values":
            if truthy(value):
                yield value, None
        elif name == "has":
            k = arg(0)
            yield (k in value if isinstance(value, dict) else 0 <= int(k) < len(value)), None
        elif name == "in":
            obj = arg(0)
            yield (value in obj if isinstance(obj, dict) else 0 <= int(value) < len(obj)), None
        elif name == "type":
            yield jtype(value), None
        elif name in ("arrays", "objects", "strings", "numbers", "booleans", "nulls", "iterables", "scalars"):
            t = jtype(value)
            ok = {"arrays": t == "array", "objects": t == "object", "strings": t == "string",
                  "numbers": t == "number", "booleans": t == "boolean", "nulls": t == "null",
                  "iterables": t in ("array", "object"), "scalars": t not in ("array", "object")}[name]
            if ok:
                yield value, None
        elif name == "tostring":
            yield (value if isinstance(value, str) else dumps(value)), None
        elif name == "tonumber":
            if isinstance(value, (int, float)):
                yield value, None
            else:
                try:
                    f = float(value)
                except (TypeError, ValueError) as error:
                    raise JqError(f"Cannot parse '{value}' as JSON") from error
                yield (int(f) if f == int(f) else f), None
        elif name == "tojson":
            yield dumps(value), None
        elif name == "fromjson":
            yield json.loads(value), None
        elif name in ("ascii_downcase", "ascii_upcase"):
            yield (value.lower() if name == "ascii_downcase" else value.upper()), None
        elif name in ("ltrimstr", "rtrimstr"):
            s = arg(0)
            if isinstance(value, str) and isinstance(s, str):
                if name == "ltrimstr" and value.startswith(s):
                    value = value[len(s):]
                elif name == "rtrimstr" and value.endswith(s) and s:
                    value = value[:-len(s)]
            yield value, None
        elif name in ("startswith", "endswith"):
            s = arg(0)
            if not isinstance(value, str) or not isinstance(s, str):
                raise JqError(f"{name}() requires string inputs")
            yield (value.startswith(s) if name == "startswith" else value.endswith(s)), None
        elif name in ("test", "match", "capture"):
            pattern = arg(0)
            flags = arg(1) if n > 1 else ""
            regex = re.compile(pattern, (re.I if "i" in (flags or "") else 0) | (re.X if "x" in (flags or "") else 0))
            if not isinstance(value, str):
                raise JqError(f"{jtype(value)} ({dumps(value)}) cannot be matched, as it is not a string")
            m = regex.search(value)
            if name == "test":
                yield bool(m), None
            elif m and name == "capture":
                yield m.groupdict(), None
            elif m:
                yield {"offset": m.start(), "length": len(m.group(0)), "string": m.group(0),
                       "captures": [{"offset": m.start(i + 1), "length": len(g or ""), "string": g, "name": None}
                                    for i, g in enumerate(m.groups())]}, None
        elif name == "contains":
            yield _contains(value, arg(0)), None
        elif name == "inside":
            yield _contains(arg(0), value), None
        elif name == "split" and n == 1:
            yield value.split(arg(0)), None
        elif name == "join":
            sep = arg(0)
            yield sep.join("" if x is None else (x if isinstance(x, str) else dumps(x)) for x in value), None
        elif name in ("sort", "unique", "reverse", "min", "max", "add", "any", "all", "flatten") and n == 0:
            vals = self._values(value) if name != "reverse" or not isinstance(value, str) else value
            if name == "sort":
                yield sorted(vals, key=sort_key), None
            elif name == "unique":
                seen, out = set(), []
                for x in sorted(vals, key=sort_key):
                    k = json.dumps(sort_key(x))
                    if k not in seen:
                        seen.add(k)
                        out.append(x)
                yield out, None
            elif name == "reverse":
                yield (value[::-1] if value is not None else []), None
            elif name in ("min", "max"):
                yield ((min if name == "min" else max)(vals, key=sort_key) if vals else None), None
            elif name == "add":
                acc = None
                for x in vals:
                    acc = self.arith("+", acc, x)
                yield acc, None
            elif name == "any":
                yield any(truthy(x) for x in vals), None
            elif name == "all":
                yield all(truthy(x) for x in vals), None
            else:
                yield _flatten(vals, 10 ** 6), None
        elif name in ("sort_by", "group_by", "unique_by", "min_by", "max_by") and n == 1:
            vals = self._values(value)
            keyed = [(sort_key([r for r, _ in self.ev(args[0], x, None)]), x) for x in vals]
            if name == "sort_by":
                yield [x for _, x in sorted(keyed, key=lambda kv: kv[0])], None
            elif name in ("group_by", "unique_by"):
                groups: dict[str, list] = {}
                order = []
                for k, x in sorted(keyed, key=lambda kv: kv[0]):
                    key = json.dumps(k)
                    if key not in groups:
                        groups[key] = []
                        order.append(key)
                    groups[key].append(x)
                yield ([groups[k] for k in order] if name == "group_by" else [groups[k][0] for k in order]), None
            else:
                if not keyed:
                    yield None, None
                else:
                    pick = min if name == "min_by" else max
                    yield pick(keyed, key=lambda kv: kv[0])[1], None
        elif name in ("any", "all") and n == 1:
            results = [truthy(r) for x in self._values(value) for r, _ in self.ev(args[0], x, None)]
            yield (any(results) if name == "any" else all(results)), None
        elif name == "flatten" and n == 1:
            yield _flatten(value, int(arg(0))), None
        elif name in ("floor", "ceil", "sqrt", "round", "fabs"):
            f = {"floor": math.floor, "ceil": math.ceil, "sqrt": math.sqrt, "round": round, "fabs": abs}[name]
            yield f(value), None
        elif name == "tostream":
            raise Unsupported("jq tostream")
        elif name in ("env", "$ENV"):
            yield {}, None
        elif name in ("now",):
            yield 1774882800, None
        elif name == "input" or name == "inputs":
            raise Unsupported(f"jq {name}")
        elif name == "splits" and n >= 1:
            for part in re.split(arg(0), value):
                yield part, None
        elif name == "sub" or name == "gsub":
            pattern, repl = arg(0), args[1]
            flags = arg(2) if n > 2 else ""
            count = 0 if name == "gsub" or "g" in (flags or "") else 1

            def replace(m: re.Match) -> str:
                return self.one(repl, m.groupdict() or {})

            yield re.sub(pattern, replace, value, count=count, flags=re.I if "i" in (flags or "") else 0), None
        elif name == "indices" or name == "index" or name == "rindex":
            s = arg(0)
            if isinstance(value, str):
                found = [m.start() for m in re.finditer(re.escape(s), value)] if s else []
            else:
                found = [i for i in range(len(value)) if value[i:i + (len(s) if isinstance(s, list) else 1)] == (s if isinstance(s, list) else [s])]
            if name == "indices":
                yield found, None
            else:
                yield (found[0] if name == "index" else found[-1]) if found else None, None
        elif name == "ascii":
            yield chr(value), None
        elif name == "isempty" and n == 1:
            yield not any(True for _ in self.ev(args[0], value, None)), None
        elif name == "debug":
            yield value, None
        elif name == "halt":
            raise JqError("halt")
        else:
            raise Unsupported(f"jq {name}/{n}")

    def _values(self, value: Any) -> list:
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return list(value.values())
        raise JqError(f"Cannot iterate over {jtype(value)}")

    def _items(self, value: Any) -> list[tuple[Any, Any]]:
        if isinstance(value, dict):
            return list(value.items())
        if isinstance(value, list):
            return list(enumerate(value))
        raise JqError(f"{jtype(value)} has no keys")

    def recurse(self, value: Any, path: Path) -> Iterator[tuple[Any, Path]]:
        yield value, path
        if isinstance(value, list):
            for i, x in enumerate(value):
                yield from self.recurse(x, path + (i,) if path is not None else None)
        elif isinstance(value, dict):
            for k, x in value.items():
                yield from self.recurse(x, path + (k,) if path is not None else None)


def _verb(op: str) -> str:
    return {"+": "added", "-": "subtracted", "*": "multiplied", "/": "divided", "%": "divided"}[op]


def _contains(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return all(k in a and _contains(a[k], v) for k, v in b.items())
    if isinstance(a, list) and isinstance(b, list):
        return all(any(_contains(x, y) for x in a) for y in b)
    if isinstance(a, str) and isinstance(b, str):
        return b in a
    if jtype(a) != jtype(b):
        raise JqError(f"{jtype(a)} ({dumps(a)}) and {jtype(b)} ({dumps(b)}) cannot have their containment checked")
    return a == b


def _flatten(v: list, depth: int) -> list:
    out = []
    for x in v:
        if isinstance(x, list) and depth > 0:
            out += _flatten(x, depth - 1)
        else:
            out.append(x)
    return out


def dumps(v: Any, *, indent: int | str | None = None, sort_keys: bool = False) -> str:
    def norm(x: Any) -> Any:
        if isinstance(x, float) and x == int(x) and abs(x) < 1e17:
            return int(x)
        if isinstance(x, list):
            return [norm(y) for y in x]
        if isinstance(x, dict):
            return {k: norm(y) for k, y in x.items()}
        return x
    if indent is None:
        return json.dumps(norm(v), ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)
    return json.dumps(norm(v), ensure_ascii=False, indent=indent, sort_keys=sort_keys)


def _parse_stream(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    values, i = [], 0
    while True:
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        if i >= len(text):
            return values
        try:
            v, i = decoder.raw_decode(text, i)
        except json.JSONDecodeError as error:
            raise JqError(f"Invalid JSON text: {error.msg} at line {error.lineno}, column {error.colno}") from error
        values.append(v)


def run(sh: Shell, argv: list[str], stdin: str) -> Output:
    args = argv[1:]
    raw = compact = null_input = slurp = exit_status = join = sort_keys = tab = False
    indent = 2
    variables: dict[str, Any] = {"$ENV": {}, "$__prog_args": []}
    program = None
    files = []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            if a in ("--raw-output",):
                raw = True
            elif a == "--compact-output":
                compact = True
            elif a == "--null-input":
                null_input = True
            elif a == "--slurp":
                slurp = True
            elif a == "--exit-status":
                exit_status = True
            elif a == "--join-output":
                raw = join = True
            elif a == "--sort-keys":
                sort_keys = True
            elif a == "--tab":
                tab = True
            elif a == "--indent":
                indent = int(args[i + 1])
                i += 1
            elif a in ("--arg", "--argjson"):
                name, val = args[i + 1], args[i + 2]
                variables["$" + name] = val if a == "--arg" else json.loads(val)
                i += 2
            elif a == "--raw-input":
                raise Unsupported("jq --raw-input")
            else:
                raise Unsupported(f"jq {a}")
        elif a.startswith("-") and len(a) > 1 and program is None or (a.startswith("-") and len(a) > 1 and a[1:].isalpha()):
            for c in a[1:]:
                if c == "r":
                    raw = True
                elif c == "c":
                    compact = True
                elif c == "n":
                    null_input = True
                elif c == "s":
                    slurp = True
                elif c == "e":
                    exit_status = True
                elif c == "j":
                    raw = join = True
                elif c == "S":
                    sort_keys = True
                elif c == "M" or c == "C":
                    pass
                else:
                    raise Unsupported(f"jq -{c}")
        elif program is None:
            program = a
        else:
            files.append(a)
        i += 1
    if program is None:
        program = "."
    try:
        tree = Parser(tokenize(program)).parse()
    except JqError as error:
        return Output("", f"jq: error: {error}\njq: 1 compile error\n", 3)
    texts = []
    errors = []
    for f in files:
        try:
            texts.append(sh.world.read(sh.world.norm(f, sh.cwd)))
        except ToolError:
            errors.append(f"jq: error: Could not open {f}: No such file or directory\n")
    if errors and not texts:
        return Output("", "".join(errors), 2)
    if not files:
        texts = [stdin]
    try:
        inputs = [v for t in texts for v in _parse_stream(t)]
    except JqError as error:
        return Output("", f"jq: error (at <stdin>:0): {error}\n", 2)
    if slurp:
        inputs = [inputs]
    if null_input:
        inputs = [None]
    interp = Interp(variables)
    out = []
    last = None
    status = 0
    try:
        for value in inputs:
            for result, _ in interp.ev(tree, value, ()):
                last = result
                if raw and isinstance(result, str):
                    text = result
                else:
                    text = dumps(result, indent=None if compact else ("\t" if tab else indent), sort_keys=sort_keys)
                out.append(text + ("" if join else "\n"))
    except JqError as error:
        message = error.args[0] if error.args else "error"
        shown = message if isinstance(message, str) else dumps(message)
        return Output("".join(out), "".join(errors) + f"jq: error (at <stdin>:0): {shown}\n", 5)
    if exit_status:
        status = 0 if truthy(last) else (1 if out else 4)
    return Output("".join(out), "".join(errors), status or (2 if errors else 0))
