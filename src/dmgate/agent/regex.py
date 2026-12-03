"""POSIX regular expressions (grep, sed, find) as Python ones."""

from __future__ import annotations

import re

from dmgate.agent.shell import Unsupported
from dmgate.agent.world import ToolError

CLASSES = {"alpha": "a-zA-Z", "digit": "0-9", "alnum": "a-zA-Z0-9", "space": r"\s", "upper": "A-Z", "lower": "a-z",
           "punct": r"!-/:-@\[-`{-~", "xdigit": "0-9A-Fa-f", "blank": r" \t", "print": " -~", "graph": "!-~", "cntrl": r"\x00-\x1f\x7f"}


def _bracket(pattern: str, i: int, awk: bool) -> tuple[str, int]:
    """A bracket expression, which starts at `i`: in it, a backslash is a character like any other, but
    not in awk."""
    j = i + 1
    out = ["["]
    if pattern[j:j + 1] == "^":
        out.append("^")
        j += 1
    first = True
    while True:
        if j >= len(pattern):
            raise ToolError("Unmatched [, [^, [:, [., or [=")
        c = pattern[j]
        if c == "]" and not first:
            return "".join(out) + "]", j + 1
        first = False
        if m := re.match(r"\[:(\w+):\]", pattern[j:]):
            if m[1] not in CLASSES:
                raise ToolError("Invalid character class name")
            out.append(CLASSES[m[1]])
            j += m.end()
            continue
        if c == "\\" and awk and j + 1 < len(pattern):
            j += 1
            c = {"n": "\n", "t": "\t"}.get(pattern[j], pattern[j])
        out.append("\\" + c if c in "\\[]^&~|" else c)
        j += 1


def posix(pattern: str, extended: bool, awk: bool = False) -> str:
    """A basic or extended expression in Python's syntax."""
    out: list[str] = []
    i = 0
    start = True  # at the start of an expression: `*` is a character there, and `^` an anchor
    while i < len(pattern):
        c = pattern[i]
        if c == "[":
            text, i = _bracket(pattern, i, awk)
            out.append(text)
            start = False
            continue
        if c == "\\":
            if i + 1 == len(pattern):
                raise ToolError("Trailing backslash")
            c = pattern[i + 1]
            i += 2
            operator = not extended and c in "|(){}+?"
            if operator and not (start and c in "+?"):
                out.append(c)
                start = c in "|("
                continue
            out.append({"<": r"\b(?=\w)", ">": r"\b(?<=\w)", "`": r"\A", "'": r"\Z"}.get(c) or
                       ("\\" + c if c in "wWsSbB123456789" or not c.isalnum() else {"n": "\n", "t": "\t"}.get(c, c)))
            start = False
            continue
        i += 1
        if c == "*" and start:
            out.append(r"\*")
        elif not extended and c in "|(){}+?":
            out.append("\\" + c)
        elif not extended and c == "^" and not start:
            out.append(r"\^")
        elif not extended and c == "$" and i < len(pattern) and not pattern.startswith(("\\)", "\\|"), i):
            out.append(r"\$")
        elif c == "{" and not re.match(r"\d*(,\d*)?\}", pattern[i:]):
            out.append(r"\{")
        else:
            out.append(c)
            start = c in "^|("
            continue
        start = False
    return "".join(out)


def compile_regex(pattern: str, *, extended: bool, fixed: bool = False, ignore_case: bool = False, word: bool = False,
                  line: bool = False, perl: bool = False, awk: bool = False) -> re.Pattern[str]:
    body = re.escape(pattern) if fixed else pattern if perl else posix(pattern, extended, awk)
    if word:
        body = rf"(?<!\w)(?:{body})(?!\w)"
    if line:
        body = rf"^(?:{body})$"
    try:
        return re.compile(body, re.IGNORECASE if ignore_case else 0)
    except re.error as error:
        if perl:  # Perl's syntax is larger than Python's
            raise Unsupported(f"the expression {pattern}") from error
        raise ToolError(f"invalid regular expression: {error}") from error
