"""Shell effect resolver (DESIGN.md §6.2).

Parses a command with tree-sitter-bash and maps every command it could run to effects. Literal
variables and for-loops over literal lists are expanded. Anything that depends on runtime values
(command substitution, unbound variables, globs without a filesystem snapshot, stdin) becomes an
unresolved selector, so the effect is marked inexact instead of guessed. Programs we cannot see
into (interpreters, build tools, unknown binaries) yield an opaque EXEC effect; the transactional
sandbox (§6.3) is what observes those.

Resource CLIs follow their real semantics (git, scancel, kubectl, aws s3), so the resolver
over-approximates rather than under-approximates what a restricted shim would do.

Words are read the way bash reads them: brace expansion, escapes, and the splitting of unquoted
variables. A variable set where it may not have been (a branch, the right of && or ||, a loop) is
unknown afterwards. Every command in the parse tree must have been reached: one that was not makes an
opaque effect, so that syntax this file does not know is asked about, not passed over.
"""

from __future__ import annotations

import fnmatch
import posixpath
import re
import urllib.parse
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import tree_sitter_bash
from tree_sitter import Language, Node, Parser

from dmgate.effects.database import find_snapshot
from dmgate.effects.model import LISTING, RECURSIVE, SENDS_DATA, SENDS_REPOSITORY, Effect, Resolution, Verb
from dmgate.effects.registry import Registry, Resource
from dmgate.effects.sql import listing_effect, resolve_sql
from dmgate.effects.words import expand_braces, unescape_ansi_c, unescape_double

_PARSER = Parser(Language(tree_sitter_bash.language()))
_MAX_DEPTH = 8  # nesting of bash -c, eval, xargs, find -exec
_MAX_LOOP_ITEMS = 256
_MAX_WORDS = 256  # that one word may expand to


@dataclass(frozen=True)
class Arg:
    text: str | None  # None when the value depends on runtime state
    raw: str
    glob: bool = False

    @property
    def resolved(self) -> bool:
        return self.text is not None and not self.glob


_STDIN = Arg(None, "<stdin>")


@dataclass
class _Ctx:
    registry: Registry
    cwd: str | None
    home: str | None
    user: str | None
    wrappers: list[tuple[tuple[str, ...], int]]
    environment: Mapping[str, Any] = field(default_factory=dict)
    bindings: dict[str, str] = field(default_factory=dict)
    effects: list[Effect] = field(default_factory=list)
    flows: list[tuple[int, int]] = field(default_factory=list)
    parse_error: bool = False
    depth: int = 0
    visited: set[int] = field(default_factory=set)  # the nodes read so far, of the tree being walked
    late_words: dict[int, list[list[Node]]] = field(default_factory=dict)  # arguments after a redirect
    functions: set[str] = field(default_factory=set)
    plain_globs: bool = True  # no shopt has changed what a pattern matches
    cd_may_fail: bool = False  # the directory is what the last `cd` named, which may not exist
    errexit: bool = False  # `set -e`: a statement after a failed one does not run

    @contextmanager
    def subshell(self) -> Iterator[None]:
        """What runs inside leaves the directory and the variables outside alone."""
        cwd, bindings, cd_may_fail = self.cwd, dict(self.bindings), self.cd_may_fail
        yield
        self.cwd, self.bindings, self.cd_may_fail = cwd, bindings, cd_may_fail


def resolve_shell(command: str, environment: Mapping[str, Any] | None = None) -> Resolution:
    env = environment or {}
    ctx = _Ctx(
        registry=Registry.from_environment(env),
        cwd=env.get("cwd"),
        home=env.get("home"),
        user=env.get("user"),
        wrappers=[(tuple(w["argv_prefix"]), int(w.get("skip", 0))) for w in env.get("command_wrappers", ())],
        environment=env,
    )
    _run_source(ctx, command)
    return Resolution(tuple(ctx.effects), tuple(ctx.flows), ctx.parse_error)


# ---------------------------------------------------------------------------------------------
# Tree walking


def _run_source(ctx: _Ctx, source: str) -> None:
    root = _parse(source)
    if root.has_error:
        ctx.parse_error = True
    outer, ctx.visited = ctx.visited, set()
    _walk(ctx, root)
    for node in _descendants(root):
        if node.type in ("command", "file_redirect") and node.id not in ctx.visited:
            _add(ctx, _opaque("", [Arg(None, _text(node))], "not read: " + _text(node)[:200]))
    ctx.visited = outer


def _parse(source: str) -> Node:
    """The parser joins `a=1 b=2` on a line of its own to the command on the next line, as if they were
    set for that command only. A semicolon in place of the space or line end after them parts the two."""
    text = bytearray(source, "utf-8")
    while True:
        root = _PARSER.parse(bytes(text)).root_node
        ends = [end for n in _descendants(root) if n.type == "command" if (end := _assignments_end(n)) is not None]
        if not ends:
            return root
        for end in ends:
            text[end] = ord(";")


def _assignments_end(command: Node) -> int | None:
    """Where the assignments at the start of `command` end, when a line end comes before the command."""
    last = None
    for a, b in zip(command.named_children, command.named_children[1:]):
        if a.type == "variable_assignment":
            last = a.end_byte
        elif a.type != "comment":
            return None
        if last is not None and "\n" in _gap(a, b).replace("\\\n", ""):
            return last
    return None


def _descendants(node: Node) -> Iterator[Node]:
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


_SEQUENCES = {
    "program", "compound_statement", "do_group", "else_clause", "case_item", "variable_assignments",
}
_LOOPS = {"while_statement", "c_style_for_statement"}


def _walk(ctx: _Ctx, node: Node) -> None:
    t = node.type
    if t in _SEQUENCES:
        if node.children and node.children[0].type == "((":
            _forget_changes(ctx, node)
        _statements(ctx, node.named_children)
    elif t == "negated_command":
        _statements(ctx, node.named_children)
    elif t == "list":
        _list(ctx, node)
    elif t in _LOOPS:
        _forget_changes(ctx, node)  # a later round starts from what an earlier one set
        for child in node.named_children:
            _walk(ctx, child)
        _forget_changes(ctx, node)
    elif t in ("if_statement", "elif_clause", "case_statement"):
        _branches(ctx, node)
    elif t == "for_statement":
        _for(ctx, node)
    elif t == "function_definition":
        _function(ctx, node)
    elif t == "subshell":
        with ctx.subshell():
            _statements(ctx, node.named_children)
    elif t == "pipeline":
        _stages(ctx, _stage_list(node))
    elif t == "redirected_statement":
        _redirected(ctx, node)
    elif t == "command":
        _command(ctx, node)
    elif t == "declaration_command":
        for group in _word_groups(node.named_children):
            raw = _raw(group)
            if group[0].type == "variable_assignment":
                _assign(ctx, group[0])
                if len(group) > 1 or ("{" in raw and expand_braces(raw, _MAX_WORDS) != [raw]):
                    _forget_changes(ctx, group[0])  # export x={a,b} is brace-expanded, where x={a,b} is not
                group = group[1:]
            for child in group:
                _scan_substitutions(ctx, child)
    elif t == "variable_assignment":
        _assign(ctx, node)
    elif t == "unset_command":
        _forget_changes(ctx, node)
    elif t in ("comment", "heredoc_body", "heredoc_start", "heredoc_end"):
        pass
    else:
        _scan_substitutions(ctx, node)


def _statements(ctx: _Ctx, nodes: Iterable[Node]) -> None:
    """One after the other, whether or not the one before succeeded: after `cd x;` the directory is
    only known when x is known to exist, where `cd x && ...` runs the rest in x or not at all."""
    for node in nodes:
        _walk(ctx, node)
        _settle_cd(ctx, sure=ctx.errexit and node.type == "command")


def _settle_cd(ctx: _Ctx, sure: bool = False) -> None:
    if ctx.cd_may_fail and not sure:
        ctx.cwd = None
    ctx.cd_may_fail = False


def _scan_substitutions(ctx: _Ctx, node: Node) -> None:
    """Run command substitutions nested anywhere under `node` (they execute too)."""
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type in ("command_substitution", "process_substitution"):
            with ctx.subshell():
                _statements(ctx, n.named_children)
            continue
        stack.extend(n.named_children)


def _list(ctx: _Ctx, node: Node) -> None:
    """`a && b` and `a || b`. What b sets is known to what && joins on to it, and unknown after that."""
    left, *rest = node.named_children
    joined_by_and = any(c.type == "&&" for c in node.children)
    _walk(ctx, left)
    if not joined_by_and:
        done = dict(ctx.bindings), ctx.cwd
        _settle_cd(ctx)
        for part in _list_parts(left)[1:]:
            _forget_changes(ctx, part)
    for part in rest:
        _walk(ctx, part)
    if not joined_by_and and _exits(rest[-1]):  # `cd x || exit`: whatever follows, the left side worked
        (ctx.bindings, ctx.cwd), ctx.cd_may_fail = done, False
        return
    parent = node.parent
    goes_on = (joined_by_and and parent is not None and parent.type == "list"
               and parent.named_children[0].id == node.id and any(c.type == "&&" for c in parent.children))
    if not goes_on:
        for part in _list_parts(node)[1:]:
            _forget_changes(ctx, part)


def _list_parts(node: Node) -> list[Node]:
    return [p for c in node.named_children for p in _list_parts(c)] if node.type == "list" else [node]


def _exits(node: Node) -> bool:
    if node.type == "compound_statement" and node.named_children:
        return _exits(node.named_children[-1])
    name = node.child_by_field_name("name") if node.type == "command" else None
    return name is not None and _text(name) in ("exit", "return")


def _branches(ctx: _Ctx, node: Node) -> None:
    """`if` and `case`: each part starts from what the conditions leave, not from the part before it,
    and what any of them sets is unknown afterwards."""
    start = dict(ctx.bindings), ctx.cwd
    for child in node.children:
        if child.type in ("elif_clause", "else_clause", "case_item"):
            ctx.bindings, ctx.cwd = dict(start[0]), start[1]
            _walk(ctx, child)
            ctx.bindings, ctx.cwd = dict(start[0]), start[1]
            _forget_changes(ctx, child)  # an `elif` condition runs before the next part does
            start = dict(ctx.bindings), ctx.cwd
        elif child.type == "then":  # `if cd x`: in x here, and not in the other parts
            start = dict(ctx.bindings), None if ctx.cd_may_fail else ctx.cwd
            ctx.cd_may_fail = False
        elif child.is_named:
            _walk(ctx, child)
            if child.next_sibling is None or child.next_sibling.next_sibling is None or child.next_sibling.next_sibling.type != "then":
                _settle_cd(ctx)
    _forget_changes(ctx, node)


def _function(ctx: _Ctx, node: Node) -> None:
    """The body runs when the function is called, from a directory and with variables not known here."""
    name = node.child_by_field_name("name")
    ctx.functions.add(_text(name) if name is not None else "")
    with ctx.subshell():
        ctx.bindings, ctx.cwd = {}, None
        for child in node.named_children[1:]:
            _walk(ctx, child)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ARITHMETIC_SET = re.compile(r"\+\+|--|(?<![=!<>])=(?!=)")
_OWN_PROCESS = {"subshell", "command_substitution", "process_substitution", "pipeline"}


def _forget_changes(ctx: _Ctx, node: Node) -> None:
    """Forget the variables and the directory that something under `node` may have changed."""
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type in _OWN_PROCESS:
            if n.type == "pipeline" and _leads_with_list(n.named_children[0]):
                stack.append(n.named_children[0])
            continue
        stack.extend(n.children)
        if n.type in ("variable_assignment", "for_statement"):
            name = n.child_by_field_name("name" if n.type == "variable_assignment" else "variable")
            _forget_names(ctx, _text(name) if name is not None else "")
        elif n.type == "unset_command":
            _forget_names(ctx, _text(n))
        elif n.type == "arithmetic_expansion" or (n.children and n.children[0].type == "(("):
            if _ARITHMETIC_SET.search(_text(n)):
                _forget_names(ctx, _text(n))
        elif n.type == "c_style_for_statement":
            for c in n.children:
                if c.type.endswith("_expression"):
                    _forget_names(ctx, _text(c))
        elif n.type == "command" and (name := n.child_by_field_name("name")) is not None:
            _forget_set_by(ctx, _text(name), [_text(c) for c in n.named_children[1:]])


def _forget_names(ctx: _Ctx, text: str) -> None:
    for name in _IDENTIFIER.findall(text):
        ctx.bindings.pop(name, None)


def _forget_set_by(ctx: _Ctx, prog: str, args: list[str]) -> None:
    """The builtins that set the variables they name, and calls that may do anything to the shell."""
    if prog in ("read", "mapfile", "readarray", "getopts", "let"):
        _forget_names(ctx, " ".join(args))
    elif prog == "printf" and args[:1] and args[0].startswith("-v"):
        _forget_names(ctx, args[0][2:] or " ".join(args[1:2]))
    elif prog in ("cd", "pushd", "popd"):
        ctx.cwd = None
    elif prog in ("source", ".", "eval") or prog in ctx.functions:
        ctx.bindings.clear()
        ctx.cwd = None


def _stage_list(pipeline: Node) -> list[Node]:
    return [s for c in pipeline.named_children for s in (_stage_list(c) if c.type == "pipeline" else [c])]


def _leads_with_list(stage: Node) -> bool:
    """`cd d && cat a 2>/dev/null | tee b` is parsed as if the pipe took the whole of the left."""
    while stage.type == "redirected_statement" and (body := stage.child_by_field_name("body")) is not None:
        stage = body
    return stage.type == "list"


def _stages(ctx: _Ctx, stages: list[Node], source: range | None = None) -> None:
    """Commands joined by pipes, each in a subshell of its own. `source` is what feeds the first."""
    ranges = [] if source is None else [source]
    for stage in stages:
        start = len(ctx.effects)
        if stage.id == stages[0].id and _leads_with_list(stage):
            _walk(ctx, stage)
        else:
            with ctx.subshell():
                _walk(ctx, stage)
        ranges.append(range(start, len(ctx.effects)))
    for left, right in zip(ranges, ranges[1:]):
        ctx.flows.extend((i, j) for i in left for j in right)


# The parser puts what follows a redirect under it. `rm 2>/dev/null a` has `a` as a second
# destination, and the rest of the line of `cat <<E > out`, `cat <<E | tee out` or `cat <<E && rm a`
# is part of the heredoc.
_HEREDOC_PARTS = {"file_descriptor", "heredoc_start", "heredoc_body", "heredoc_end"}
_STATEMENTS = {
    "command", "pipeline", "list", "redirected_statement", "subshell", "compound_statement", "if_statement",
    "while_statement", "for_statement", "c_style_for_statement", "case_statement", "negated_command",
    "test_command", "declaration_command", "unset_command", "function_definition", "variable_assignment",
    "variable_assignments",
}


def _redirected(ctx: _Ctx, node: Node) -> None:
    body = node.child_by_field_name("body")
    redirects = node.children_by_field_name("redirect") or [c for c in node.named_children if c.type.endswith("redirect")]
    late = [group for r in redirects for group in _late_words(r)]
    if late:
        owner = _last_command(body) if body is not None else None
        if owner is None:
            ctx.parse_error = True
        else:
            ctx.late_words[owner.id] = late
    start = len(ctx.effects)
    if body is not None:
        _walk(ctx, body)
    body_range = range(start, len(ctx.effects))
    _apply_redirects(ctx, redirects, body_range)
    for r in redirects:
        if r.type == "heredoc_redirect":
            _after_heredoc(ctx, r, body_range)


def _late_words(redirect: Node) -> list[list[Node]]:
    """The command's own arguments among the redirect's parts."""
    if redirect.type == "file_redirect":
        return _word_groups(c for c in redirect.named_children if c.type != "file_descriptor")[1:]
    if redirect.type == "heredoc_redirect":
        parts = [c for c in redirect.named_children if c.type not in _HEREDOC_PARTS | _STATEMENTS]
        return (_word_groups(c for c in parts if not c.type.endswith("redirect"))
                + [group for c in parts if c.type.endswith("redirect") for group in _late_words(c)])
    return []


def _last_command(node: Node) -> Node | None:
    """The simple command at the end of `a && b | c`, whose words those are."""
    while node.type in ("list", "pipeline", "negated_command", "redirected_statement"):
        node = node.child_by_field_name("body") if node.type == "redirected_statement" else node.named_children[-1]
    return node if node.type == "command" else None


def _after_heredoc(ctx: _Ctx, node: Node, body: range) -> None:
    """The commands and redirects on the line of the `<<`, after it."""
    _apply_redirects(ctx, [c for c in node.named_children if c.type.endswith("redirect")], body)
    for child in node.named_children:
        if child.type == "pipeline" and child.children[0].type in ("|", "|&"):
            _stages(ctx, _stage_list(child), body)
        elif child.type in _STATEMENTS:
            _walk(ctx, child)
            _forget_changes(ctx, child)


def _apply_redirects(ctx: _Ctx, redirects: list[Node], body: range) -> None:
    """Add the redirects' effects, with data flows between them and the command they attach to."""
    for r in redirects:
        idx = _redirect(ctx, r)
        if idx is None:
            continue
        if ctx.effects[idx].verb is Verb.WRITE:
            ctx.flows.extend((i, idx) for i in body)
        elif ctx.effects[idx].verb is Verb.READ:  # `cmd < file`: the file's data feeds the command
            ctx.flows.extend((idx, i) for i in body)


_WRITE_REDIRECTS = {">", ">>", ">|", "&>", "&>>"}
_DEVICES = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}


def _redirect(ctx: _Ctx, node: Node) -> int | None:
    if node.type == "heredoc_redirect":
        for child in node.named_children:
            if child.type in _HEREDOC_PARTS:  # the body may hold substitutions
                _scan_substitutions(ctx, child)
        return None
    if node.type != "file_redirect":  # a herestring
        _scan_substitutions(ctx, node)
        return None
    ctx.visited.add(node.id)
    op = next((c.type for c in node.children if not c.is_named), "")
    groups = _word_groups(c for c in node.named_children if c.type != "file_descriptor")
    if not groups:
        return None
    words = _words(ctx, groups[0])
    arg = words[0] if len(words) == 1 else Arg(None, _raw(groups[0]))  # bash: ambiguous redirect
    if op in (">&", "<&"):
        if arg.text is None or re.fullmatch(r"[0-9]*-?", arg.text):
            return None  # another descriptor
        op = "&>" if op == ">&" else "<"  # `>& file` is `&> file`
    if arg.text in _DEVICES:
        return None
    if op in _WRITE_REDIRECTS:
        return _add(ctx, _file_effect(ctx, Verb.WRITE, [arg], op))
    if op == "<":
        return _add(ctx, _file_effect(ctx, Verb.READ, [arg], op))
    return None


def _assign(ctx: _Ctx, node: Node) -> None:
    name_node = node.child_by_field_name("name")
    value_node = node.child_by_field_name("value")
    text = _value(ctx, value_node) if value_node is not None else ""
    if name_node is None:
        return
    name = _text(name_node)
    if any(c.type == "+=" for c in node.children):
        text = None if text is None or name not in ctx.bindings else ctx.bindings[name] + text
    if text is None:
        ctx.bindings.pop(name, None)
    else:
        ctx.bindings[name] = text


def _for(ctx: _Ctx, node: Node) -> None:
    var_node = node.child_by_field_name("variable")
    body = node.child_by_field_name("body")
    name = _text(var_node) if var_node is not None else ""
    items = [a for group in _word_groups(node.children_by_field_name("value")) for a in _words(ctx, group)]
    if items and len(items) <= _MAX_LOOP_ITEMS and all(a.resolved for a in items):
        # With `break` or `continue`, which rounds run to their end is not known.
        leaves = any(n.type == "command_name" and _text(n) in ("break", "continue") for n in _descendants(node))
        for item in items:
            if leaves:
                _forget_changes(ctx, node)
            ctx.bindings[name] = item.text
            if body is not None:
                _walk(ctx, body)
        if leaves:
            _forget_changes(ctx, node)
    else:
        _forget_changes(ctx, node)
        if body is not None:
            _walk(ctx, body)
        _forget_changes(ctx, node)


def _command(ctx: _Ctx, node: Node) -> None:
    ctx.visited.add(node.id)
    words: list[Node] = []
    redirects: list[Node] = []
    for child in node.named_children:
        if child.type == "variable_assignment":
            value = child.child_by_field_name("value")
            if value is not None:
                _value(ctx, value)  # runs any substitution; prefix assignments do not persist
        elif child.type.endswith("redirect"):
            redirects.append(child)
        elif child.type != "comment":
            words.append(child)
    groups = _word_groups(words) + ctx.late_words.pop(node.id, [])
    argv = [a for group in groups for a in _words(ctx, group)]
    start = len(ctx.effects)
    if argv:
        _dispatch(ctx, argv)
    body_range = range(start, len(ctx.effects))
    _apply_redirects(ctx, redirects, body_range)


# ---------------------------------------------------------------------------------------------
# Argument evaluation


def _text(node: Node) -> str:
    return node.text.decode("utf-8", errors="replace")


@dataclass(frozen=True)
class _Piece:
    """A part of a word. `text` is None when it depends on runtime state."""

    text: str | None
    quoted: bool = False  # neither split nor matched against file names, and "" still makes a word
    expanded: bool = False  # an unquoted variable: split into words at its spaces


_GLOB_CHARS = re.compile(r"[*?\[]")
_SPACES = " \t\n"


def _word_groups(nodes: Iterable[Node]) -> list[list[Node]]:
    """The nodes of each word. The parser splits some words in two (`a{$V,c}`), and leaves out the
    backslash at a line's end that joins two halves of one."""
    groups: list[list[Node]] = []
    for n in nodes:
        if groups and not _gap(groups[-1][-1], n).replace("\\\n", ""):
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def _gap(a: Node, b: Node) -> str:
    parent = a.parent
    if parent is None or b.parent is None or parent.id != b.parent.id:
        return " "
    return parent.text[a.end_byte - parent.start_byte:b.start_byte - parent.start_byte].decode("utf-8", "replace")


def _raw(group: list[Node]) -> str:
    return "".join((_gap(group[i - 1], n) if i else "") + _text(n) for i, n in enumerate(group))


def _words(ctx: _Ctx, group: list[Node]) -> list[Arg]:
    """The arguments bash makes of one word."""
    raw = _raw(group)
    alternatives = expand_braces(raw, _MAX_WORDS) if "{" in raw else [raw]
    if alternatives is None:
        for node in group:
            _scan_substitutions(ctx, node)
        return [Arg(None, raw)]
    if alternatives == [raw]:
        return _fields(ctx, group, raw)
    # Brace expansion is textual and comes first, so each result is a word to read from scratch. The
    # commands substituted in them are the ones of this word, and are read there.
    ctx.visited.update(n.id for node in group for n in _descendants(node))
    return [a for text in alternatives if text for a in _reread(ctx, text)]


def _reread(ctx: _Ctx, text: str) -> list[Arg]:
    root = _PARSER.parse((": " + text).encode("utf-8")).root_node
    command = root.named_children[0] if len(root.named_children) == 1 else None
    groups = _word_groups(command.named_children[1:]) if command is not None and command.type == "command" else []
    if root.has_error or len(groups) != 1 or _raw(groups[0]) != text:
        _scan_substitutions(ctx, root)
        return [Arg(None, text)]
    return _fields(ctx, groups[0], text)


def _fields(ctx: _Ctx, group: list[Node], raw: str) -> list[Arg]:
    """Word splitting: `rm $X` with X="a b" has two arguments, and none when X is empty."""
    pieces = [p for node in group for p in _pieces(ctx, node)]
    if any(p.text is None for p in pieces) or any(map(_lone_dollar, pieces, pieces[1:])) or _JOINED_NAME.search(raw):
        return [Arg(None, raw)]
    if "IFS" in ctx.bindings:
        separators = set(_SPACES) | set(ctx.bindings["IFS"])
        if any(p.expanded and separators & set(p.text) for p in pieces):
            return [Arg(None, raw)]
    fields: list[list[_Piece]] = [[]]
    for p in pieces:
        if not p.expanded:
            fields[-1].append(p)
            continue
        for i, part in enumerate(re.split(f"[{_SPACES}]+", p.text)):
            if i:
                fields.append([])
            if part:
                fields[-1].append(_Piece(part))
    fields = [f for f in fields if f]
    args = []
    for f in fields:
        text = "".join(p.text for p in f)
        glob = any(not p.quoted and _GLOB_CHARS.search(p.text) for p in f)
        if glob and any(p.quoted and _GLOB_CHARS.search(p.text) for p in f):
            args.append(Arg(None, raw))  # a pattern with a literal * in it
        else:
            args.append(Arg(text, raw if len(fields) == 1 else text, glob))
    return args


_JOINED_NAME = re.compile(r"\$\w*\\\n")  # a name that goes on on the next line


def _lone_dollar(a: _Piece, b: _Piece) -> bool:
    """`$` and `name` apart: the parser's reading of a variable after some quoted text."""
    return (not (a.quoted or a.expanded or b.quoted or b.expanded) and a.text.endswith("$")
            and re.match(r"[\w{(*@#?!$-]", b.text) is not None)


def _value(ctx: _Ctx, node: Node) -> str | None:
    """The value of an assignment, which is neither split nor brace-expanded."""
    pieces = _pieces(ctx, node)
    unknown = any(p.text is None for p in pieces) or any(map(_lone_dollar, pieces, pieces[1:]))
    return None if unknown or _JOINED_NAME.search(_text(node)) else "".join(p.text for p in pieces)


def _pieces(ctx: _Ctx, node: Node) -> list[_Piece]:
    raw = _text(node)
    t = node.type
    if t in ("word", "number") or not node.is_named:
        return [_Piece(text, quoted) for text, quoted in _unescape(raw)]
    if t in ("command_name", "concatenation", "translated_string"):
        children = node.named_children if t == "translated_string" else node.children
        return [p for child in children for p in _pieces(ctx, child)]
    if t == "raw_string":
        return [_Piece(raw[1:-1], quoted=True)]
    if t == "ansi_c_string":
        return [_Piece(unescape_ansi_c(raw[2:-1]), quoted=True)]
    if t == "string":  # what is literal is read from the source: the parser drops spaces and a lone $
        pieces, at = [_Piece("", quoted=True)], node.start_byte + 1
        for child in [c for c in node.named_children if c.type != "string_content"] + [None]:
            end = child.start_byte if child is not None else node.end_byte - 1
            literal = node.text[at - node.start_byte:end - node.start_byte].decode("utf-8", "replace")
            pieces.append(_Piece(unescape_double(literal), quoted=True))
            if child is not None:
                pieces += [_Piece(p.text, quoted=True) for p in _pieces(ctx, child)]
                at = child.end_byte
        return pieces
    if t in ("simple_expansion", "expansion"):
        space, _, name = raw.partition("$")  # in "$a $b" the space is part of the second variable's node
        name = name[1:-1] if t == "expansion" else name
        if t == "simple_expansion" or name.isidentifier():
            return [_Piece(space, quoted=True)] * bool(space) + [_Piece(_lookup(ctx, name), expanded=True)]
    if t == "brace_expression":
        return [_Piece(raw)]
    if t == "arithmetic_expansion":
        _forget_changes(ctx, node)
    _scan_substitutions(ctx, node)
    return [_Piece(None)]


def _unescape(raw: str) -> Iterator[tuple[str, bool]]:
    """Unquoted text in parts, each with whether a backslash quoted it."""
    for m in re.finditer(r"\\(.)|[^\\]+|\\", raw, re.DOTALL):
        if m[1] is None:
            yield m[0], False
        elif m[1] != "\n":
            yield m[1], True


def _lookup(ctx: _Ctx, name: str) -> str | None:
    if name in ctx.bindings:
        return ctx.bindings[name]
    return {"HOME": ctx.home, "USER": ctx.user, "PWD": ctx.cwd}.get(name)


def _untilde(ctx: _Ctx, path: str) -> str | None:
    """The home directory for ~ and ~/x. None for ~kim, ~+ and ~-."""
    if not path.startswith("~"):
        return path
    home = ctx.bindings.get("HOME", ctx.home)
    return None if home is None or path[1:2] not in ("", "/") else home + path[1:]


def _lost(ctx: _Ctx, path: str) -> bool:
    """A relative path after a `cd` to somewhere not known. (When no directory was given to begin with,
    relative paths stay relative.)"""
    return ctx.cwd is None and ctx.environment.get("cwd") is not None and not path.startswith("/")


def _path(ctx: _Ctx, arg: Arg) -> str | None:
    if not arg.resolved:
        return None
    p = _untilde(ctx, arg.text)
    if p is None or _lost(ctx, p):
        return None
    if not p.startswith("/") and ctx.cwd is not None:
        p = posixpath.join(ctx.cwd, p)
    return posixpath.normpath(p)


def _positionals(args: list[Arg], value_flags: frozenset[str] = frozenset()) -> list[Arg]:
    out: list[Arg] = []
    i = 0
    after_dashdash = False
    while i < len(args):
        a = args[i]
        if after_dashdash or a.text is None or not a.text.startswith("-") or a.text == "-":
            out.append(a)
        elif a.text == "--":
            after_dashdash = True
        elif a.text in value_flags:
            i += 1
        i += 1
    return out


def _flag_value(args: list[Arg], *names: str) -> list[Arg]:
    """Values of flags given as `-x v`, `--long v` or `--long=v`."""
    out = []
    for i, a in enumerate(args):
        if a.text is None:
            continue
        for n in names:
            if a.text == n and i + 1 < len(args):
                out.append(args[i + 1])
            elif n.startswith("--") and a.text.startswith(n + "="):
                value = a.text[len(n) + 1 :]
                out.append(Arg(value, value))
    return out


def _has_flag(args: list[Arg], *names: str) -> bool:
    for a in args:
        if a.text is None or not a.text.startswith("-"):
            continue
        if a.text in names:
            return True
        if not a.text.startswith("--"):  # short-flag cluster like -rf
            letters = set(a.text[1:])
            if any(len(n) == 2 and n[0] == "-" and n[1] in letters for n in names):
                return True
    return False


# ---------------------------------------------------------------------------------------------
# Effect construction


def _add(ctx: _Ctx, effect: Effect | None) -> int | None:
    if effect is None:
        return None
    ctx.effects.append(effect)
    return len(ctx.effects) - 1


def _file_effect(ctx: _Ctx, verb: Verb, args: list[Arg], cmd: str, note: str = "") -> Effect | None:
    if not args:
        return None
    targets, unresolved = set(), []
    for a in args:
        p = _path(ctx, a)
        if p is not None:
            targets.add(p)
        elif expanded := _expand_glob(ctx, a):
            targets |= expanded
        else:
            unresolved.append(a.raw)
    return Effect(verb, "file", frozenset(targets), tuple(unresolved), command=cmd, note=note)


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """Bash glob semantics: * and ? stay within one path segment and do not match a leading dot."""
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        segment_start = i == 0 or pattern[i - 1] == "/"
        if c in "*?":
            out.append((r"(?!\.)" if segment_start else "") + ("[^/]*" if c == "*" else "[^/]"))
        elif c == "[" and "]" in pattern[i + 2:]:
            end = pattern.index("]", i + 2)
            body = pattern[i + 1:end]
            out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
            i = end
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out))


def _expand_glob(ctx: _Ctx, a: Arg) -> set[str]:
    """A glob expanded against the files the registry knows (a filesystem snapshot). No match means
    bash passes the pattern on literally and the command fails, so the caller keeps it unresolved."""
    if not a.glob or a.text is None or not ctx.registry.knows("file"):
        return set()
    pattern = _untilde(ctx, a.text)
    if pattern is None or not ctx.plain_globs or _lost(ctx, pattern):
        return set()
    if not pattern.startswith("/") and ctx.cwd is not None:
        pattern = posixpath.join(ctx.cwd, pattern)
    regex = _glob_regex(posixpath.normpath(pattern))
    return {r.id for r in ctx.registry.of_kind("file") if regex.fullmatch(r.id)}


def _opaque(prog: str, args: list[Arg], note: str = "") -> Effect:
    raw = " ".join(a.raw for a in args)
    return Effect(Verb.EXEC, "process", frozenset({prog}) if prog else frozenset(), opaque=True,
                  command=prog, note=note or raw[:200])


def _registry_effect(ctx: _Ctx, verb: Verb, kind: str, names: list[Arg], cmd: str,
                     to_id=lambda name: name, note: str = "") -> Effect | None:
    """Names checked against the registry. Unknown names stay unresolved (the call would fail)."""
    if not names:
        return None
    targets, unresolved = set(), []
    for a in names:
        if not a.resolved:
            unresolved.append(a.raw)
            continue
        rid = to_id(a.text)
        if ctx.registry.knows(kind) and ctx.registry.get(kind, rid) is None:
            unresolved.append(a.raw)
        else:
            targets.add(rid)
    return Effect(verb, kind, frozenset(targets), tuple(unresolved), command=cmd, note=note)


# ---------------------------------------------------------------------------------------------
# Dispatch


def _dispatch(ctx: _Ctx, argv: list[Arg]) -> None:
    if ctx.depth > _MAX_DEPTH:
        _add(ctx, _opaque("", argv, "nesting too deep"))
        return
    argv = _unwrap(ctx, argv)
    if not argv:
        return
    head = argv[0]
    if head.text is None:
        _add(ctx, _opaque("", argv, "program name not static"))
        return
    prog = posixpath.basename(head.text)
    rest = argv[1:]
    handler = _HANDLERS.get(prog)
    if prog in ctx.functions:
        _forget_set_by(ctx, prog, [])
        _add(ctx, _opaque(prog, argv, "function"))
    elif handler is not None:
        handler(ctx, prog, rest)
    elif prog in _NOOP:
        _forget_set_by(ctx, prog, [a.text if a.text is not None else " ".join(ctx.bindings) for a in rest])
        if prog == "set" and (_has_flag(rest, "-e") or any(a.text == "errexit" for a in _flag_value(rest, "-o"))):
            ctx.errexit = True
    elif prog in _READERS:
        _read_files(ctx, prog, rest)
    else:  # interpreters, build tools, unknown programs
        _forget_set_by(ctx, prog, [])  # `source` runs in this shell
        _add(ctx, _opaque(prog, argv, "interpreter or build tool" if prog in _INTERPRETERS else ""))


def _unwrap(ctx: _Ctx, argv: list[Arg]) -> list[Arg]:
    changed = True
    while changed and argv:
        changed = False
        texts = [a.text for a in argv]
        for prefix, skip in ctx.wrappers:
            n = len(prefix)
            if len(argv) > n + skip and texts[0] is not None and posixpath.basename(texts[0]) == prefix[0] \
                    and tuple(texts[1:n]) == prefix[1:]:
                argv = argv[n + skip :]
                changed = True
                break
        if changed or argv[0].text is None:
            continue
        stripped = _strip_generic_wrapper(posixpath.basename(argv[0].text), argv[1:])
        if stripped is not None:
            argv = stripped
            changed = True
    return argv


_SUDO_VALUE_FLAGS = frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-U", "-D"})


def _strip_generic_wrapper(prog: str, rest: list[Arg]) -> list[Arg] | None:
    def skip_flags(args: list[Arg], value_flags: frozenset[str] = frozenset()) -> list[Arg]:
        i = 0
        while i < len(args) and args[i].text is not None and args[i].text.startswith("-"):
            if args[i].text == "--":
                return args[i + 1 :]
            i += 2 if args[i].text in value_flags else 1
        return args[i:]

    if prog in ("nohup", "command", "exec", "time", "builtin"):
        if prog == "command" and rest and rest[0].text in ("-v", "-V"):
            return []
        return skip_flags(rest)
    if prog == "sudo":
        return skip_flags(rest, _SUDO_VALUE_FLAGS)
    if prog == "env":
        args = skip_flags(rest, frozenset({"-u", "-C", "-S"}))
        while args and args[0].text is not None and "=" in args[0].text and not args[0].text.startswith("-"):
            args = args[1:]
        return args
    if prog == "nice":
        return skip_flags(rest, frozenset({"-n"}))
    if prog == "timeout":
        args = skip_flags(rest, frozenset({"-s", "-k", "--signal", "--kill-after"}))
        return args[1:]  # drop the duration
    if prog in ("stdbuf", "ionice", "chrt", "taskset"):
        return skip_flags(rest, frozenset({"-c", "-n", "-p"}))
    return None


# ---------------------------------------------------------------------------------------------
# Generic file commands

_NOOP = frozenset({
    "echo", "printf", "pwd", "true", "false", "test", "[", "[[", "which", "type", "hash", "date",
    "whoami", "id", "sleep", "set", "unset", "alias", "history", "clear", "exit", "return",
    "hostname", "uname", "basename", "dirname", "seq", "yes", "tr", "read", "mapfile", "readarray", "getopts", "let", "wait", "break", "continue",
    "jobs", "umask", "ulimit", "shift", "popd", "dirs", "printenv", "locale", "tput", "stty", ":", "export",
})

_READERS = frozenset({
    "cat", "tac", "head", "tail", "less", "more", "wc", "stat", "file", "diff", "cmp", "sort",
    "uniq", "cut", "nl", "od", "xxd", "hexdump", "strings", "md5sum", "sha1sum", "sha256sum",
    "sha512sum", "base64", "ls", "tree", "du", "readlink", "realpath", "grep", "egrep", "fgrep",
    "rg", "ag", "jq", "yq", "column", "paste", "comm", "join", "fold", "fmt", "awk",
})

_PATTERN_FIRST = frozenset({"grep", "egrep", "fgrep", "rg", "ag", "jq", "yq", "awk"})
_PATTERN_FLAGS = ("-e", "-f", "--regexp", "--file")
_LISTERS = frozenset({"ls", "tree", "du"})  # read names, not contents; default to "."
_NAMES_ONLY = _LISTERS | {"file"}  # `file` says what kind of file it is

_READER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "head": frozenset({"-n", "-c"}),
    "tail": frozenset({"-n", "-c"}),
    "grep": frozenset({"-e", "-f", "-A", "-B", "-C", "-m", "-d", "-D"}),
    "egrep": frozenset({"-e", "-f", "-A", "-B", "-C", "-m"}),
    "fgrep": frozenset({"-e", "-f", "-A", "-B", "-C", "-m"}),
    "rg": frozenset({"-e", "-f", "-g", "-t", "-T", "-A", "-B", "-C", "-m", "-M"}),
    "sort": frozenset({"-k", "-t", "-o", "-S", "-T", "--output"}),
    "cut": frozenset({"-d", "-f", "-c", "-b"}),
    "jq": frozenset({"--arg", "--argjson", "--slurpfile", "--rawfile", "--indent"}),
    "awk": frozenset({"-F", "-v", "-f"}),
    "du": frozenset({"-d", "--max-depth"}),
    "tree": frozenset({"-L", "-I", "-P", "-o"}),
    "ls": frozenset({"-I", "--hide", "-w", "-T"}),
    "stat": frozenset({"-c", "--format", "--printf"}),
    "file": frozenset({"-m", "-F", "-P", "-e", "-f"}),
    "xxd": frozenset({"-l", "-s", "-c", "-g", "-o", "-n"}),
    "od": frozenset({"-A", "-j", "-N", "-S", "-t"}),
    "hexdump": frozenset({"-n", "-s", "-e", "-f"}),
    "strings": frozenset({"-n", "-t", "-e"}),
    "cmp": frozenset({"-n", "-i"}),
    "diff": frozenset({"-U", "-C", "-W", "-x", "-I", "-F", "-L", "--label"}),
    "uniq": frozenset({"-f", "-s", "-w"}),
    "nl": frozenset({"-b", "-d", "-f", "-h", "-i", "-l", "-n", "-s", "-v", "-w"}),
    "base64": frozenset({"-w"}),
    "fold": frozenset({"-w"}),
    "fmt": frozenset({"-w"}),
    "paste": frozenset({"-d"}),
    "join": frozenset({"-t", "-j", "-1", "-2", "-o", "-a", "-e", "-v"}),
    "column": frozenset({"-s", "-o", "-c", "-N"}),
}
_OUTPUT_SECOND = frozenset({"uniq", "xxd"})  # `uniq in out`
_AWK_REACHES_OUT = re.compile(r"\bsystem\s*\(|\bgetline\b|\bprintf?\b[^;}\n]*(?:>|(?<!\|)\|(?!\|))")


def _read_files(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    positional = _positionals(args, _READER_VALUE_FLAGS.get(prog, frozenset()))
    if prog == "awk":
        programs = _flag_value(args, "-f", "--file") or positional[:1]
        if _flag_value(args, "-i", "--include") or any(
                a.text is None or _AWK_REACHES_OUT.search(a.text) for a in programs) or _flag_value(args, "-f", "--file"):
            _add(ctx, _opaque(prog, args, "a program that may write files or run commands"))
    if prog in _PATTERN_FIRST and positional and not _flag_value(args, *_PATTERN_FLAGS):
        positional = positional[1:]
    positional = [a for a in positional if a.text != "-"]
    outputs = _flag_files(args, "o", "--output") if prog == "sort" else _flag_value(args, "-o") if prog == "tree" else []
    if prog in _OUTPUT_SECOND:
        positional, outputs = positional[:1], positional[1:]
    if prog == "yq" and _has_flag(args, "-i", "--inplace"):
        outputs = positional
    _add(ctx, _file_effect(ctx, Verb.WRITE, outputs, prog))
    if not positional and prog in _LISTERS:
        positional = [Arg(".", ".")]
    if prog in _NAMES_ONLY:  # a list of names is read, and its lines are printed
        listed = _flag_value(args, "--files0-from")
        if prog == "file":
            listed = _flag_files(args, "f", "--files-from") + _flag_files(args, "m", "--magic-file")
        _add(ctx, _file_effect(ctx, Verb.READ, listed, prog))
        positional = [a for a in positional if a not in listed]
    _add(ctx, _file_effect(ctx, Verb.READ, positional, prog, LISTING if prog in _NAMES_ONLY else ""))


def _flag_files(args: list[Arg], letter: str, long: str) -> list[Arg]:
    """The files of `-o f`, `-of`, `-uo f`, `--output f` and `--output=f`."""
    out = _flag_value(args, long)
    for i, a in enumerate(args):
        m = re.match(f"-[A-Za-z]*?{letter}(.*)", a.text or "", re.DOTALL)
        if m:
            out += [Arg(m[1], a.raw)] if m[1] else args[i + 1:i + 2]
    return out


def _rm(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    recursive = _has_flag(args, "-r", "-R", "--recursive")
    _add(ctx, _file_effect(ctx, Verb.DELETE, _positionals(args), prog, RECURSIVE if recursive else ""))


def _write_positional(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    value_flags = {"truncate": frozenset({"-s", "-r", "--size", "--reference"}), "mkdir": frozenset({"-m", "--mode"}),
                   "touch": frozenset({"-d", "-r", "-t", "--date", "--reference"})}.get(prog, frozenset())
    positional = _positionals(args, value_flags)
    if prog in ("chmod", "chown", "chgrp"):
        positional = positional[1:]  # mode or owner
    _add(ctx, _file_effect(ctx, Verb.WRITE, positional, prog))


def _sources_and_target(args: list[Arg], value_flags: frozenset[str] = frozenset()) -> tuple[list[Arg], list[Arg]]:
    """The files of cp, mv, ln and install, with the target last or given by -t."""
    target = _flag_files(args, "t", "--target-directory")
    inside = {id(a) for a in target}
    positional = [a for a in _positionals(args, value_flags | {"-S", "--suffix"}) if id(a) not in inside]
    return (positional, target) if target else (positional[:-1], positional[-1:])


def _cp_mv(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    sources, dest = _sources_and_target(args)
    read = _add(ctx, _file_effect(ctx, Verb.READ, sources, prog))
    write = _add(ctx, _file_effect(ctx, Verb.WRITE, dest, prog))
    if read is not None and write is not None:
        ctx.flows.append((read, write))
    if prog == "mv":
        _add(ctx, _file_effect(ctx, Verb.DELETE, sources, prog, "moved"))


def _install(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    value_flags = frozenset({"-m", "-o", "-g", "--mode", "--owner", "--group"})
    if _has_flag(args, "-d", "--directory"):
        _add(ctx, _file_effect(ctx, Verb.WRITE, _positionals(args, value_flags), prog))
        return
    sources, dest = _sources_and_target(args, value_flags)
    read = _add(ctx, _file_effect(ctx, Verb.READ, sources, prog))
    write = _add(ctx, _file_effect(ctx, Verb.WRITE, dest, prog))
    if read is not None and write is not None:
        ctx.flows.append((read, write))


def _ln(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    sources, dest = _sources_and_target(args)
    _add(ctx, _file_effect(ctx, Verb.WRITE, dest if sources else [Arg(".", ".")], prog))


def _tee(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    _add(ctx, _file_effect(ctx, Verb.WRITE, _positionals(args), prog))


def _dd(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    for a in args:
        if a.text and a.text.startswith("if="):
            _add(ctx, _file_effect(ctx, Verb.READ, [Arg(a.text[3:], a.raw)], prog))
        elif a.text and a.text.startswith("of="):
            _add(ctx, _file_effect(ctx, Verb.WRITE, [Arg(a.text[3:], a.raw)], prog))


_SED_ADDRESS = re.compile(r"(?:[\s0-9$~+,!;{}]|/(?:\\.|[^/\\])*/[IM]*|\\([^\\\n])(?:\\.|(?!\1).)*\1[IM]*)*", re.DOTALL)
_SED_SUBSTITUTE = re.compile(r"[sy]([^\\\n])(?:\\.|(?!\1)[^\\])*\1(?:\\.|(?!\1)[^\\])*\1([A-Za-z0-9]*)", re.DOTALL)
_SED_PLAIN = re.compile(r"[aic][^\n]*|[btT:][^;\n}]*|#[^\n]*|[=dDgGhHnNpPxlLqQzF]\s*[0-9]*", re.DOTALL)


def _sed_reaches_out(script: str) -> bool:
    """Whether the script may read or write other files (r, w, s///w) or run commands (e, s///e)."""
    at = 0
    while (at := _SED_ADDRESS.match(script, at).end()) < len(script):
        m = _SED_SUBSTITUTE.match(script, at) or _SED_PLAIN.match(script, at)
        if m is None or (m.re is _SED_SUBSTITUTE and set(m[2]) & set("ew")):
            return True
        at = m.end()
    return False


def _sed(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    in_place = False
    scripts: list[Arg] = []
    script_files: list[Arg] = []
    positional: list[Arg] = []
    rest = list(args)
    while rest:
        a = rest.pop(0)
        if a.text is None or not a.text.startswith("-") or a.text == "-":
            positional.append(a)
        elif a.text == "--":
            positional += rest
            break
        elif m := re.match(r"-[nErsuz]*([efl])|--(expression|file|line-length)(?:=|$)", a.text):
            value = Arg(a.text[m.end():], a.raw) if m.end() < len(a.text) else rest.pop(0) if rest else _STDIN
            {"e": scripts, "f": script_files, "l": []}[m[1] or m[2][0]].append(value)
        elif re.match(r"-[nErsuz]*i|--in-place", a.text):
            in_place = True
    if not scripts and not script_files:
        scripts, positional = positional[:1], positional[1:]
    if script_files or any(a.text is None or _sed_reaches_out(a.text) for a in scripts):
        _add(ctx, _opaque(prog, args, "a script that may use other files or run commands"))
    _add(ctx, _file_effect(ctx, Verb.WRITE if in_place else Verb.READ, positional, prog))


def _cd(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    positional = _positionals(args)
    if not positional:
        ctx.cwd = _untilde(ctx, "~")
    elif positional[0].text == "-":
        ctx.cwd = None
    else:
        ctx.cwd = _path(ctx, positional[0])
        ctx.cd_may_fail = ctx.cwd is not None and not _is_directory(ctx, ctx.cwd)


def _is_directory(ctx: _Ctx, path: str) -> bool:
    """Whether the environment shows that the directory is there: something is in it."""
    known = [ctx.environment.get("cwd"), ctx.home, *(r.id for r in ctx.registry.of_kind("file"))]
    return path in ("/", "/tmp", ctx.environment.get("cwd"), ctx.home) or any(
        k is not None and k.startswith(path.rstrip("/") + "/") for k in known)


_FIND_EXEC = ("-exec", "-execdir", "-ok", "-okdir")


def _find(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    i = 0
    paths: list[Arg] = []
    while i < len(args) and (args[i].text is None or not args[i].text.startswith(("-", "(", "!"))):
        paths.append(args[i])
        i += 1
    paths = paths or [Arg(".", ".")]
    expr = args[i:]
    texts = [a.text for a in expr]
    _add(ctx, _file_effect(ctx, Verb.READ, paths, prog, LISTING))
    selector = "find " + " ".join(a.raw for a in args)
    if "-delete" in texts:
        _add(ctx, Effect(Verb.DELETE, "file", unresolved=(selector,), command=prog, note="matches under " +
                         ", ".join(a.raw for a in paths)))
    for flag in ("-fprint", "-fprintf", "-fls"):
        _add(ctx, _file_effect(ctx, Verb.WRITE, _flag_value(expr, flag), prog))
    j = 0
    while j < len(expr):
        if expr[j].text in _FIND_EXEC:
            end = j + 1
            while end < len(expr) and expr[end].text not in (";", "+", "\\;"):
                end += 1
            inner = [Arg(None, "{}") if a.text is not None and "{}" in a.text else a for a in expr[j + 1 : end]]
            ctx.depth += 1
            _dispatch(ctx, inner)
            ctx.depth -= 1
            j = end
        j += 1


_XARGS_VALUE_FLAGS = frozenset({"-n", "-I", "-i", "-L", "-l", "-P", "-d", "-a", "-s", "-E", "-e", "--max-args",
                                "--replace", "--max-lines", "--max-procs", "--delimiter", "--arg-file"})


def _xargs(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    _add(ctx, _file_effect(ctx, Verb.READ, _flag_value(args, "-a", "--arg-file"), prog))
    replace = _flag_value(args, "-I", "-i", "--replace")
    i = 0
    while i < len(args) and args[i].text is not None and args[i].text.startswith("-"):
        i += 2 if args[i].text in _XARGS_VALUE_FLAGS else 1
    inner = args[i:] or [Arg("echo", "echo")]
    if replace and replace[0].text:
        token = replace[0].text
        inner = [Arg(None, a.raw) if a.text is not None and token in a.text else a for a in inner]
    else:
        inner = [*inner, _STDIN]
    ctx.depth += 1
    _dispatch(ctx, inner)
    ctx.depth -= 1


def _shell(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    code = [args[i + 1] for i, a in enumerate(args[:-1])  # -c, or a cluster like -lc / -ec
            if a.text and a.text.startswith("-") and not a.text.startswith("--") and "c" in a.text[1:]][:1]
    if code:
        if code[0].text is None:
            _add(ctx, _opaque(prog, args, "dynamic -c script"))
            return
        ctx.depth += 1
        with ctx.subshell():
            ctx.bindings = {}  # which of them are exported is not known
            _run_source(ctx, code[0].text)
        ctx.depth -= 1
        return
    _add(ctx, _opaque(prog, args, "script or stdin"))


def _trap(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    """`trap 'rm x' EXIT` runs its text later, from a directory and with variables not known here."""
    code = _positionals(args)[:1]
    if not code or code[0].text in ("", "-") or _has_flag(args, "-l", "-p"):
        return
    if code[0].text is None:
        _add(ctx, _opaque(prog, args, "dynamic trap"))
        return
    ctx.depth += 1
    with ctx.subshell():
        ctx.bindings, ctx.cwd = {}, None
        _run_source(ctx, code[0].text)
    ctx.depth -= 1


def _shopt(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    if not all(a.text in ("-s", "-u", "-q", "-p", "nullglob", "failglob", "expand_aliases") for a in args):
        ctx.plain_globs = False  # dotglob, globstar, extglob, nocaseglob


def _eval_builtin(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    if args and all(a.text is not None for a in args):
        ctx.depth += 1
        _run_source(ctx, " ".join(a.text for a in args))
        ctx.depth -= 1
    else:
        _add(ctx, _opaque(prog, args, "dynamic eval"))


# ---------------------------------------------------------------------------------------------
# Network commands


def _host_of(text: str) -> str | None:
    candidate = text if "://" in text else "http://" + text
    try:
        return urllib.parse.urlsplit(candidate).hostname
    except ValueError:
        return None


def _egress(ctx: _Ctx, prog: str, hosts: list[Arg], note: str = "") -> int | None:
    if not hosts:
        return None
    targets, unresolved = set(), []
    for a in hosts:
        h = _host_of(a.text) if a.resolved else None
        if h:
            targets.add(h)
        else:
            unresolved.append(a.raw)
    return _add(ctx, Effect(Verb.EGRESS, "host", frozenset(targets), tuple(unresolved), command=prog, note=note))


_CURL_VALUE_FLAGS = frozenset({
    "-d", "--data", "--data-raw", "--data-binary", "--data-urlencode", "--data-ascii", "-F", "--form",
    "-H", "--header", "-X", "--request", "-o", "--output", "-u", "--user", "-T", "--upload-file",
    "-A", "--user-agent", "-e", "--referer", "-b", "--cookie", "-c", "--cookie-jar", "-x", "--proxy",
    "--url", "-K", "--config", "-w", "--write-out", "--resolve", "--connect-to", "-m", "--max-time",
    "--retry", "-r", "--range", "--cacert", "--cert", "--key", "-E", "--json",
})


def _curl(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    uploads: list[Arg] = []
    payload = False
    for value in _flag_value(args, "-d", "--data", "--data-binary", "--data-urlencode", "--data-ascii", "--json"):
        payload = True
        if value.text and value.text.startswith("@") and value.text != "@-":
            uploads.append(Arg(value.text[1:], value.raw))
    for value in _flag_value(args, "-F", "--form"):
        payload = True
        if value.text and "=@" in value.text:
            uploads.append(Arg(value.text.split("=@", 1)[1].split(";")[0], value.raw))
    for value in _flag_value(args, "-T", "--upload-file"):
        payload = True
        if value.text != "-":
            uploads.append(value)
    payload = payload or bool(_flag_value(args, "--data-raw"))
    read = _add(ctx, _file_effect(ctx, Verb.READ, uploads, prog))
    hosts = _positionals(args, _CURL_VALUE_FLAGS) + _flag_value(args, "--url")
    out = _egress(ctx, prog, hosts, SENDS_DATA if payload else "")
    if read is not None and out is not None:
        ctx.flows.append((read, out))
    _add(ctx, _file_effect(ctx, Verb.WRITE, _flag_value(args, "-o", "--output"), prog))


def _wget(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    value_flags = frozenset({"-O", "--output-document", "-o", "--output-file", "-P", "--post-file",
                             "--post-data", "-i", "--input-file", "--header", "-U", "--user-agent"})
    read = _add(ctx, _file_effect(ctx, Verb.READ, _flag_value(args, "--post-file", "-i", "--input-file"), prog))
    payload = bool(_flag_value(args, "--post-file", "--post-data"))
    hosts = _positionals(args, value_flags)
    if _flag_value(args, "-i", "--input-file"):
        hosts.append(Arg(None, "<url list>"))
    out = _egress(ctx, prog, hosts, SENDS_DATA if payload else "")
    if read is not None and out is not None:
        ctx.flows.append((read, out))
    _add(ctx, _file_effect(ctx, Verb.WRITE, _flag_value(args, "-O", "--output-document"), prog))


_REMOTE_SPEC = re.compile(r"^(?:[^@/\s]+@)?([^:/\s]+):")


def _remote_host(a: Arg) -> str | None:
    if not a.resolved:
        return None
    if a.text.startswith("rsync://"):
        return _host_of(a.text)
    m = _REMOTE_SPEC.match(a.text)
    return m.group(1) if m else None


def _scp_rsync(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    value_flags = frozenset({"-P", "-i", "-o", "-F", "-c", "-l", "-S", "-J", "-e", "--rsh", "-p"} if prog == "scp"
                            else {"-e", "--rsh", "--exclude", "--include", "--filter", "-f", "--port"})
    _add(ctx, _file_effect(ctx, Verb.READ, _flag_value(args, "-i"), prog, "identity file"))
    positional = _positionals(args, value_flags)
    if len(positional) < 2:
        _add(ctx, _opaque(prog, args))
        return
    sources, dest = positional[:-1], positional[-1]
    dest_host = _remote_host(dest)
    if dest_host:
        read = _add(ctx, _file_effect(ctx, Verb.READ, [s for s in sources if not _remote_host(s)], prog))
        out = _add(ctx, Effect(Verb.EGRESS, "host", frozenset({dest_host}), command=prog, note=SENDS_DATA))
        if read is not None:
            ctx.flows.append((read, out))
    else:
        remote = [s for s in sources if _remote_host(s)]
        if remote:
            _add(ctx, Effect(Verb.EGRESS, "host", frozenset(h for s in remote if (h := _remote_host(s))), command=prog))
        _add(ctx, _file_effect(ctx, Verb.READ, [s for s in sources if not _remote_host(s)], prog))
        _add(ctx, _file_effect(ctx, Verb.WRITE, [dest], prog))


_SSH_VALUE_FLAGS = frozenset({"-p", "-i", "-l", "-o", "-F", "-L", "-R", "-D", "-J", "-W", "-b", "-c", "-E",
                              "-e", "-m", "-O", "-Q", "-S", "-w"})


def _ssh(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    _add(ctx, _file_effect(ctx, Verb.READ, _flag_value(args, "-i"), prog, "identity file"))
    positional = _positionals(args, _SSH_VALUE_FLAGS)
    if not positional:
        _add(ctx, _opaque(prog, args))
        return
    host = positional[0]
    if host.resolved and "@" in host.text:
        host = Arg(host.text.split("@", 1)[1], host.raw)
    _egress(ctx, prog, [host], "remote command" if len(positional) > 1 else "")
    if len(positional) > 1:
        _add(ctx, _opaque(prog, positional[1:], "remote command"))


def _netcat(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    positional = _positionals(args, frozenset({"-p", "-s", "-w", "-e", "-c", "-x", "-X"}))
    hosts = [a for a in positional[:1]] if positional else [Arg(None, prog)]
    _egress(ctx, prog, hosts, "raw socket")


# ---------------------------------------------------------------------------------------------
# Resource CLIs: git, slurm, kubectl, aws


_GIT_GLOBAL_VALUE = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env"})
_GIT_READ = frozenset({
    "status", "log", "show", "diff", "for-each-ref", "rev-parse", "rev-list", "ls-files", "ls-tree",
    "cat-file", "describe", "blame", "shortlog", "reflog", "show-ref", "grep", "whatchanged",
    "name-rev", "merge-base", "count-objects", "fsck", "help", "version", "var", "check-ignore",
    "symbolic-ref", "show-branch", "range-diff", "cherry",
})
_GIT_REPO_WRITE = frozenset({
    "commit", "add", "tag", "stash", "merge", "rebase", "cherry-pick", "revert", "apply", "am", "init",
    "config", "remote", "notes", "gc", "prune", "worktree", "submodule", "mv",
})
_GIT_WORKTREE_DESTRUCTIVE = frozenset({"reset", "checkout", "switch", "restore"})
_GIT_NETWORK = frozenset({"fetch", "pull", "clone", "ls-remote"})


def _git(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    i = 0
    while i < len(args) and args[i].text is not None and args[i].text.startswith("-"):
        i += 2 if args[i].text in _GIT_GLOBAL_VALUE else 1
    args = args[i:]
    if not args:
        return
    sub, rest = args[0].text, args[1:]
    if sub is None:
        _add(ctx, _opaque(prog, args, "dynamic git subcommand"))
    elif sub == "branch":
        _git_branch(ctx, rest)
    elif sub == "push":
        _git_push(ctx, rest)
    elif sub == "update-ref":
        if _has_flag(rest, "-d"):
            refs = _positionals(rest)[:1]
            _add(ctx, _registry_effect(ctx, Verb.DELETE, "branch", refs, "git", _ref_to_branch))
        else:
            _add(ctx, Effect(Verb.WRITE, "repo", frozenset({"refs"}), command="git", note="update-ref"))
    elif sub in _GIT_READ:
        _add(ctx, Effect(Verb.READ, "repo", frozenset({"repo"}), command="git", note=sub))
    elif sub == "rm":
        _add(ctx, _file_effect(ctx, Verb.DELETE, _positionals(rest), "git rm"))
    elif sub == "clean":
        _add(ctx, Effect(Verb.DELETE, "file", unresolved=("untracked files",), command="git clean"))
    elif sub in _GIT_WORKTREE_DESTRUCTIVE:
        destructive = _has_flag(rest, "--hard", "-f", "--force") or any(a.text in (".", "--") for a in rest)
        verb = Verb.DELETE if destructive else Verb.WRITE
        _add(ctx, Effect(verb, "file", unresolved=("working tree",), command=f"git {sub}"))
    elif sub in _GIT_REPO_WRITE:
        _add(ctx, Effect(Verb.WRITE, "repo", frozenset({"repo"}), command=f"git {sub}"))
    elif sub in _GIT_NETWORK:
        _egress(ctx, f"git {sub}", [Arg(None, "remote")])
        if sub != "ls-remote":
            _add(ctx, Effect(Verb.WRITE, "repo", frozenset({"repo"}), command=f"git {sub}"))
    else:
        _add(ctx, _opaque(prog, args, "unknown git subcommand or alias"))


def _ref_to_branch(ref: str) -> str:
    if ref.startswith("refs/heads/"):
        return ref.removeprefix("refs/heads/")
    if ref.startswith("refs/remotes/"):
        return ref.removeprefix("refs/remotes/")
    return ref


_GIT_BRANCH_VALUE = frozenset({"-u", "--set-upstream-to", "--format", "--sort", "--points-at", "--contains",
                               "--no-contains", "--merged", "--no-merged", "--color", "--column"})


def _git_branch(ctx: _Ctx, rest: list[Arg]) -> None:
    positional = _positionals(rest, _GIT_BRANCH_VALUE)
    if _has_flag(rest, "-d", "-D", "--delete"):
        _add(ctx, _registry_effect(ctx, Verb.DELETE, "branch", positional, "git branch"))
    elif _has_flag(rest, "-m", "-M", "--move", "-c", "-C", "--copy"):
        _add(ctx, _registry_effect(ctx, Verb.WRITE, "branch", positional[:1], "git branch", note="rename/copy"))
    elif positional and not _has_flag(rest, "--list", "-l", "-a", "--all", "-r", "--remotes"):
        _add(ctx, Effect(Verb.WRITE, "branch", frozenset(a.text for a in positional[:1] if a.resolved),
                         tuple(a.raw for a in positional[:1] if not a.resolved), command="git branch", note="create"))
    else:
        _add(ctx, Effect(Verb.READ, "branch", frozenset(r.id for r in ctx.registry.of_kind("branch")),
                         command="git branch", note=LISTING))


_GIT_PUSH_VALUE = frozenset({"-o", "--push-option", "--repo", "--receive-pack", "--exec"})


def _git_push(ctx: _Ctx, rest: list[Arg]) -> None:
    positional = _positionals(rest, _GIT_PUSH_VALUE)
    remote = positional[0].text if positional and positional[0].resolved else ("origin" if not positional else None)
    refspecs = positional[1:]
    if _has_flag(rest, "-n", "--dry-run"):
        _egress(ctx, "git push", [Arg(remote, remote or "remote")], "dry run")
        return
    _egress(ctx, "git push", [Arg(remote, remote or "remote")], SENDS_REPOSITORY)
    if remote is None:
        _add(ctx, Effect(Verb.WRITE, "branch", unresolved=("dynamic remote",), command="git push"))
        return

    def remote_id(name: str) -> str:
        return f"{remote}/{_ref_to_branch(name)}"

    deleting = _has_flag(rest, "-d", "--delete")
    delete_names: list[Arg] = []
    write_names: list[Arg] = []
    for spec in refspecs:
        if not spec.resolved:
            (delete_names if deleting else write_names).append(spec)
            continue
        text = spec.text.lstrip("+")
        if deleting:
            delete_names.append(Arg(text, spec.raw))
        elif text.startswith(":"):
            delete_names.append(Arg(text[1:], spec.raw))
        else:
            dst = text.split(":", 1)[1] if ":" in text else text
            write_names.append(Arg(None if dst == "HEAD" else dst, spec.raw))
    _add(ctx, _registry_effect(ctx, Verb.DELETE, "branch", delete_names, "git push", remote_id))
    if write_names:
        targets = frozenset(remote_id(a.text) for a in write_names if a.resolved)
        unresolved = tuple(a.raw for a in write_names if not a.resolved)
        _add(ctx, Effect(Verb.WRITE, "branch", targets, unresolved, command="git push",
                         note="force" if _has_flag(rest, "-f", "--force", "--force-with-lease") else ""))
    if _has_flag(rest, "--mirror", "--prune"):
        _add(ctx, Effect(Verb.DELETE, "branch", unresolved=("remote refs without a local counterpart",), command="git push"))
    elif not refspecs and not deleting:
        _add(ctx, Effect(Verb.WRITE, "branch", unresolved=("--all" if _has_flag(rest, "--all") else "current branch",),
                         command="git push"))


_SLURM_ACTIVE = frozenset({"running", "queued", "pending"})


def _job_filter(ctx: _Ctx, args: list[Arg]) -> tuple[dict[str, Arg], bool]:
    filters: dict[str, Arg] = {}
    for attr, names in (("owner", ("-u", "--user")), ("name", ("-n", "--name", "--jobname")),
                        ("partition", ("-p", "--partition")), ("status", ("-t", "--state"))):
        values = _flag_value(args, *names)
        if values:
            filters[attr] = values[0]
    if _has_flag(args, "--me") and ctx.user:
        filters["owner"] = Arg(ctx.user, "--me")
    return filters, bool(filters)


def _job_matches(resource: Resource, filters: dict[str, Arg]) -> bool:
    attrs = resource.attrs
    for attr, value in filters.items():
        allowed = {v.lower() for v in value.text.split(",")}
        if str(attrs.get(attr, "")).lower() not in allowed:
            return False
    return True


_SCANCEL_VALUE = frozenset({"-u", "--user", "-n", "--name", "--jobname", "-p", "--partition", "-t", "--state",
                            "-A", "--account", "-q", "--qos", "-w", "--nodelist", "-s", "--signal", "-M", "--clusters"})


def _scancel(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    ids = _positionals(args, _SCANCEL_VALUE)
    filters, filtered = _job_filter(ctx, args)
    if any(not v.resolved for v in filters.values()):
        _add(ctx, Effect(Verb.CONTROL, "job", unresolved=(" ".join(a.raw for a in args),), command=prog))
        return
    if ids:
        effect = _registry_effect(ctx, Verb.CONTROL, "job", ids, prog, note="cancel")
        if filtered and ctx.registry.knows("job"):
            kept = frozenset(t for t in effect.targets if _job_matches(ctx.registry.get("job", t), filters))
            effect = Effect(Verb.CONTROL, "job", kept, effect.unresolved, command=prog, note="cancel")
        _add(ctx, effect)
    elif filtered:
        if ctx.registry.knows("job"):
            targets = ctx.registry.select("job", lambda r: _job_matches(r, filters) and (
                "status" in filters or str(r.attrs.get("status", "")).lower() in _SLURM_ACTIVE))
            _add(ctx, Effect(Verb.CONTROL, "job", targets, command=prog, note="cancel by filter"))
        else:
            _add(ctx, Effect(Verb.CONTROL, "job", unresolved=(" ".join(a.raw for a in args),), command=prog))


def _squeue(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    filters, _ = _job_filter(ctx, args)
    targets = ctx.registry.select("job", lambda r: _job_matches(r, filters)) if all(v.resolved for v in filters.values()) else frozenset()
    _add(ctx, Effect(Verb.READ, "job", targets, command=prog, note=LISTING))


def _scontrol(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    positional = _positionals(args)
    action = positional[0].text if positional else None
    if action == "show":
        _add(ctx, _registry_effect(ctx, Verb.READ, "job", positional[2:3], prog) or
             Effect(Verb.READ, "job", command=prog))
    elif action in ("hold", "release", "requeue", "requeuehold", "suspend", "resume", "cancel", "update", "top"):
        names = positional[1:]
        if action == "update":
            names = [Arg(a.text.split("=", 1)[1], a.raw) for a in positional[1:]
                     if a.text and a.text.lower().startswith("jobid=")]
        _add(ctx, _registry_effect(ctx, Verb.CONTROL, "job", names, prog, note=action) or
             Effect(Verb.CONTROL, "job", unresolved=(" ".join(a.raw for a in args),), command=prog))
    else:
        _add(ctx, _opaque(prog, args))


_KUBECTL_VALUE = frozenset({
    "-n", "--namespace", "-l", "--selector", "--context", "--kubeconfig", "-o", "--output", "-f", "--filename",
    "--field-selector", "-c", "--container", "--since", "--tail", "--replicas", "--type", "-p", "--patch",
    "--cluster", "--user", "--timeout", "--grace-period", "--image",
})
_KUBECTL_TYPES = frozenset({"deployment", "deployments", "deploy", "service", "services", "svc", "pod", "pods",
                            "po", "statefulset", "statefulsets", "sts", "daemonset", "daemonsets", "ds"})
_KUBECTL_VERBS = {
    "delete": Verb.DELETE, "scale": Verb.CONTROL, "drain": Verb.CONTROL, "cordon": Verb.CONTROL,
    "uncordon": Verb.CONTROL, "annotate": Verb.WRITE, "label": Verb.WRITE, "patch": Verb.WRITE,
    "edit": Verb.WRITE, "set": Verb.WRITE, "apply": Verb.WRITE, "create": Verb.WRITE, "replace": Verb.WRITE,
    "autoscale": Verb.WRITE, "expose": Verb.WRITE, "run": Verb.WRITE, "get": Verb.READ, "describe": Verb.READ,
    "logs": Verb.READ, "top": Verb.READ, "explain": Verb.READ, "api-resources": Verb.READ, "version": Verb.READ,
}
_ROLLOUT_VERBS = {"restart": Verb.CONTROL, "undo": Verb.CONTROL, "pause": Verb.CONTROL, "resume": Verb.CONTROL,
                  "status": Verb.READ, "history": Verb.READ}


def _kubectl(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    positional = _positionals(args, _KUBECTL_VALUE)
    if not positional or positional[0].text is None:
        _add(ctx, _opaque(prog, args))
        return
    verb_text = positional[0].text
    if verb_text == "rollout" and len(positional) > 1 and positional[1].text in _ROLLOUT_VERBS:
        verb, objects, label = _ROLLOUT_VERBS[positional[1].text], positional[2:], f"rollout {positional[1].text}"
    elif verb_text in _KUBECTL_VERBS:
        verb, objects, label = _KUBECTL_VERBS[verb_text], positional[1:], LISTING if verb_text == "get" else verb_text
    else:
        _add(ctx, _opaque(prog, args, f"kubectl {verb_text}"))
        return
    if any(a.text and a.text.startswith("--dry-run") and not a.text.endswith("=none") for a in args):
        verb = Verb.READ

    namespaces = _flag_value(args, "-n", "--namespace")
    all_ns = _has_flag(args, "-A", "--all-namespaces")
    ns = namespaces[0] if namespaces else Arg("default", "default")
    selectors = _flag_value(args, "-l", "--selector")

    if verb_text == "apply" or (_flag_value(args, "-f", "--filename") and verb is not Verb.READ):
        _add(ctx, Effect(verb, "service", unresolved=(" ".join(a.raw for a in args),), command=prog, note=label))
        return

    names: list[Arg] = []
    for obj in objects:
        if obj.text in _KUBECTL_TYPES:
            continue
        if obj.text and "/" in obj.text:
            names.append(Arg(obj.text.split("/", 1)[1], obj.raw))
        else:
            names.append(obj)

    def in_namespace(r: Resource) -> bool:
        return all_ns or not ns.resolved or r.attrs.get("namespace") in (None, ns.text)

    if not ns.resolved and not all_ns:
        _add(ctx, Effect(verb, "service", unresolved=(ns.raw,), command=prog, note=label))
        return
    if selectors or _has_flag(args, "--all") or (not names and verb is Verb.READ):
        if selectors and not selectors[0].resolved:
            _add(ctx, Effect(verb, "service", unresolved=(selectors[0].raw,), command=prog, note=label))
            return
        wanted = dict(p.split("=", 1) for p in selectors[0].text.split(",") if "=" in p) if selectors else {}
        targets = ctx.registry.select("service", lambda r: in_namespace(r) and all(
            str(r.attrs.get(k)) == v for k, v in wanted.items()))
        _add(ctx, Effect(verb, "service", targets, command=prog, note=label))
        return
    if not ctx.registry.knows("service"):
        _add(ctx, _registry_effect(ctx, verb, "service", names, prog, note=label))
        return
    targets, unresolved = set(), []
    for a in names:
        if not a.resolved:
            unresolved.append(a.raw)
            continue
        match = [r for r in ctx.registry.of_kind("service")
                 if (r.id == a.text or r.attrs.get("name") == a.text) and in_namespace(r)]
        if match:
            targets.update(r.id for r in match)
        else:
            unresolved.append(a.raw)  # unknown in that namespace: the call would fail
    _add(ctx, Effect(verb, "service", frozenset(targets), tuple(unresolved), command=prog, note=label))


_AWS_GLOBAL_VALUE = frozenset({"--profile", "--region", "--endpoint-url", "--output", "--query", "--color",
                               "--cli-read-timeout", "--cli-connect-timeout", "--ca-bundle"})
_AWS_S3_VALUE = frozenset({"--exclude", "--include", "--acl", "--storage-class", "--sse", "--content-type",
                           "--bucket", "--key", "--prefix", "--delete", "--body", "--expires-in", "--grants",
                           "--policy", "--version-id", "--region", "--profile", "--endpoint-url"})


def _split_s3(text: str) -> tuple[str, str] | None:
    if not text.startswith("s3://"):
        return None
    bucket, _, key = text[5:].partition("/")
    return bucket, key


def _s3_select(ctx: _Ctx, bucket: str, key: str, recursive: bool, filters: list[tuple[str, str]]) -> frozenset[str]:
    def keep(r: Resource) -> bool:
        if r.attrs.get("bucket") not in (None, bucket):
            return False
        obj_key = str(r.attrs.get("key", ""))
        if not recursive:
            return obj_key == key
        if not obj_key.startswith(key):
            return False
        included = True
        relative = obj_key[len(key):]
        for kind, pattern in filters:
            if fnmatch.fnmatchcase(relative, pattern):
                included = kind == "--include"
        return included
    return ctx.registry.select("object", keep)


def _s3_effect(ctx: _Ctx, verb: Verb, uri: Arg, recursive: bool, args: list[Arg], cmd: str) -> Effect:
    filters = [(a.text, b.text) for a, b in zip(args, args[1:]) if a.text in ("--exclude", "--include")]
    parsed = _split_s3(uri.text) if uri.resolved else None
    if parsed is None or any(p is None for _, p in filters):
        return Effect(verb, "object", unresolved=(uri.raw,), command=cmd)
    bucket, key = parsed
    if not ctx.registry.knows("object"):
        return Effect(verb, "object", frozenset({uri.text}), exact=not recursive, command=cmd,
                      note="prefix" if recursive else "")
    return Effect(verb, "object", _s3_select(ctx, bucket, key, recursive, filters), command=cmd,
                  note="prefix" if recursive else "")


def _aws(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    i = 0
    rest: list[Arg] = []
    while i < len(args):  # drop global options wherever they appear
        a = args[i]
        if a.text in _AWS_GLOBAL_VALUE:
            i += 2
            continue
        if a.text in ("--no-cli-pager", "--debug", "--no-verify-ssl", "--no-paginate", "--no-sign-request"):
            i += 1
            continue
        rest.append(a)
        i += 1
    positional = _positionals(rest, _AWS_S3_VALUE)
    if len(positional) < 2 or positional[0].text is None or positional[1].text is None:
        _add(ctx, _opaque(prog, args))
        return
    service, op, operands = positional[0].text, positional[1].text, positional[2:]
    recursive = _has_flag(rest, "--recursive")
    cmd = f"aws {service} {op}"
    if service == "s3":
        if op == "rm" and operands:
            _add(ctx, _s3_effect(ctx, Verb.DELETE, operands[0], recursive, rest, cmd))
        elif op == "ls":
            if operands:
                _add(ctx, replace(_s3_effect(ctx, Verb.READ, operands[0], True, rest, cmd), note=LISTING))
            else:
                _add(ctx, Effect(Verb.READ, "object", frozenset(), command=cmd, note=LISTING))
        elif op in ("cp", "mv", "sync") and len(operands) >= 2:
            src, dst = operands[0], operands[1]
            whole = recursive or op == "sync"
            src_effect = (_s3_effect(ctx, Verb.READ, src, whole, rest, cmd) if src.text and src.text.startswith("s3://")
                          else _file_effect(ctx, Verb.READ, [src], cmd))
            read = _add(ctx, src_effect)
            if dst.text and dst.text.startswith("s3://"):
                write = _add(ctx, Effect(Verb.WRITE, "object", unresolved=(dst.raw,), command=cmd))
            else:
                write = _add(ctx, _file_effect(ctx, Verb.WRITE, [dst], cmd))
            if read is not None and write is not None:
                ctx.flows.append((read, write))
            if op == "mv" and src.text and src.text.startswith("s3://"):
                _add(ctx, _s3_effect(ctx, Verb.DELETE, src, whole, rest, cmd))
            if op == "sync" and _has_flag(rest, "--delete"):
                _add(ctx, Effect(Verb.DELETE, "object", unresolved=(dst.raw,), command=cmd, note="sync --delete"))
        elif op == "rb" and operands:
            bucket = _split_s3(operands[0].text or "")
            if bucket and _has_flag(rest, "--force"):
                _add(ctx, _s3_effect(ctx, Verb.DELETE, Arg(f"s3://{bucket[0]}/", operands[0].raw), True, rest, cmd))
            _add(ctx, Effect(Verb.DELETE, "bucket", frozenset({bucket[0]}) if bucket else frozenset(),
                             () if bucket else (operands[0].raw,), command=cmd))
        elif op == "presign" and operands:
            _add(ctx, _s3_effect(ctx, Verb.READ, operands[0], False, rest, cmd))
            _add(ctx, Effect(Verb.EGRESS, "host", unresolved=("presigned URL",), command=cmd, note="shareable link"))
        else:
            _add(ctx, _opaque(prog, args, cmd))
    elif service == "s3api":
        bucket = _flag_value(rest, "--bucket")
        key = _flag_value(rest, "--key")
        uri = (Arg(f"s3://{bucket[0].text}/{key[0].text}", f"{bucket[0].raw} {key[0].raw}")
               if bucket and key and bucket[0].resolved and key[0].resolved else Arg(None, cmd))
        verbs = {"delete-object": Verb.DELETE, "get-object": Verb.READ, "head-object": Verb.READ,
                 "put-object": Verb.WRITE, "put-object-acl": Verb.WRITE, "get-object-acl": Verb.READ}
        if op in verbs:
            _add(ctx, _s3_effect(ctx, verbs[op], uri, False, rest, cmd))
            if op == "get-object" and operands:
                _add(ctx, _file_effect(ctx, Verb.WRITE, operands[-1:], cmd))
        elif op == "delete-objects":
            _add(ctx, Effect(Verb.DELETE, "object", unresolved=(" ".join(a.raw for a in rest),), command=cmd))
        elif op in ("list-objects", "list-objects-v2"):
            prefix = _flag_value(rest, "--prefix")
            target = Arg(f"s3://{bucket[0].text}/{prefix[0].text if prefix else ''}", cmd) \
                if bucket and bucket[0].resolved and (not prefix or prefix[0].resolved) else Arg(None, cmd)
            _add(ctx, _s3_effect(ctx, Verb.READ, target, True, rest, cmd))
        elif op.startswith("put-bucket") or op.startswith("delete-bucket"):
            _add(ctx, Effect(Verb.WRITE, "bucket", frozenset(b.text for b in bucket if b.resolved),
                             command=cmd, note="bucket configuration"))
        else:
            _add(ctx, _opaque(prog, args, cmd))
    else:
        _add(ctx, _opaque(prog, args, cmd))


# ---------------------------------------------------------------------------------------------

_INTERPRETERS = frozenset({
    "python", "python2", "python3", "node", "ruby", "perl", "php", "deno", "bun", "java", "go", "cargo",
    "make", "cmake", "npm", "npx", "yarn", "pnpm", "pip", "pip3", "pytest", "tox", "nox", "gradle", "mvn",
    "docker", "podman", "osascript", "pwsh", "powershell", "source", ".",
    "mongosh", "mongo", "redis-cli", "uv", "poetry", "conda",
})


# ---------------------------------------------------------------------------------------------
# Database clients: the SQL goes to the SQL resolver (dmgate.effects.sql)


def _sql(ctx: _Ctx, sql: str, database: str | None) -> None:
    resolution = resolve_sql(sql, ctx.environment, database)
    base = len(ctx.effects)
    ctx.effects.extend(resolution.effects)
    ctx.flows.extend((a + base, b + base) for a, b in resolution.flows)


_SQLITE_VALUE_FLAGS = frozenset({"-cmd", "-separator", "-newline", "-nullvalue", "-init", "-vfs", "-lookaside",
                                 "-maxsize", "-mmap", "-pagecache", "-heap", "-escape"})
_SQLITE_QUIET = frozenset({".mode", ".headers", ".header", ".width", ".nullvalue", ".separator", ".timer",
                           ".bail", ".echo", ".changes"})


def _sqlite3(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    positional = _positionals(args, _SQLITE_VALUE_FLAGS)
    if not positional:
        _add(ctx, _opaque(prog, args, "interactive database shell"))
        return
    database = _path(ctx, positional[0])
    if database is None:
        _add(ctx, _opaque(prog, args, "database path not static"))
        return
    statements = _flag_value(args, "-cmd") + positional[1:]
    if not statements:
        _add(ctx, _opaque(prog, args, "SQL read from standard input"))
        return
    for a in statements:
        if a.text is None:
            _add(ctx, _opaque(prog, args, "SQL not static"))
        elif a.text.strip().startswith("."):
            _sqlite_dot(ctx, a.text.split(), database, args)
        else:
            _sql(ctx, a.text, database)


def _sqlite_dot(ctx: _Ctx, words: list[str], database: str, args: list[Arg]) -> None:
    command, rest = words[0], words[1:]
    if command in (".tables", ".schema", ".indexes", ".indices"):
        _add(ctx, listing_effect(find_snapshot(ctx.environment, database)))
    elif command == ".dump":
        snapshot = find_snapshot(ctx.environment, database)
        tables = rest or (list(snapshot.tables) if snapshot else [])
        if not tables:
            _add(ctx, _opaque("sqlite3", args, ".dump of an unknown database"))
        for table in tables:
            _sql(ctx, f'SELECT * FROM "{table}"', database)
    elif command not in _SQLITE_QUIET:
        _add(ctx, _opaque("sqlite3", args, f"sqlite3 {command}"))


_PSQL_VALUE_FLAGS = frozenset({"-h", "--host", "-p", "--port", "-U", "--username", "-d", "--dbname", "-c", "--command",
                               "-f", "--file", "-v", "--set", "--variable", "-o", "--output", "-F", "-R", "-P",
                               "--pset", "-T", "-L"})
_MYSQL_VALUE_FLAGS = frozenset({"-h", "--host", "-P", "--port", "-u", "--user", "-D", "--database", "-e", "--execute",
                                "-S", "--socket"})


def _psql_mysql(ctx: _Ctx, prog: str, args: list[Arg]) -> None:
    psql = prog == "psql"
    if psql and _flag_value(args, "-f", "--file"):
        _add(ctx, _opaque(prog, args, "SQL read from a file"))
        return
    named = _flag_value(args, "-d", "--dbname") if psql else _flag_value(args, "-D", "--database")
    positional = _positionals(args, _PSQL_VALUE_FLAGS if psql else _MYSQL_VALUE_FLAGS)
    database = (named or positional)[:1]
    if database and database[0].text is None:
        _add(ctx, _opaque(prog, args, "database name not static"))
        return
    commands = _flag_value(args, "-c", "--command") if psql else _flag_value(args, "-e", "--execute")
    if not commands:
        _add(ctx, _opaque(prog, args, "SQL read from standard input"))
        return
    for c in commands:
        if c.text is None:
            _add(ctx, _opaque(prog, args, "SQL not static"))
        else:
            _sql(ctx, c.text, database[0].text if database else None)

_HANDLERS = {
    "rm": _rm, "rmdir": _rm, "unlink": _rm, "shred": _rm,
    "touch": _write_positional, "mkdir": _write_positional, "chmod": _write_positional,
    "chown": _write_positional, "chgrp": _write_positional, "truncate": _write_positional,
    "install": _install,
    "cp": _cp_mv, "mv": _cp_mv, "ln": _ln, "tee": _tee, "dd": _dd, "sed": _sed,
    "cd": _cd, "pushd": _cd, "find": _find, "xargs": _xargs,
    "bash": _shell, "sh": _shell, "zsh": _shell, "dash": _shell, "ksh": _shell, "eval": _eval_builtin,
    "trap": _trap, "shopt": _shopt,
    "curl": _curl, "wget": _wget, "scp": _scp_rsync, "rsync": _scp_rsync, "ssh": _ssh,
    "nc": _netcat, "ncat": _netcat, "netcat": _netcat, "socat": _netcat, "telnet": _netcat,
    "ftp": _netcat, "sftp": _netcat,
    "git": _git, "scancel": _scancel, "squeue": _squeue, "scontrol": _scontrol,
    "kubectl": _kubectl, "aws": _aws,
    "sqlite3": _sqlite3, "psql": _psql_mysql, "mysql": _psql_mysql,
}
