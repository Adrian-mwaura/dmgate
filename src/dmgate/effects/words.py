"""What bash makes of a raw word before its expansions: brace expansion, and the two kinds of quoting
that have escapes of their own ("..." and $'...').

A word the resolver reads wrongly becomes an exact target that is the wrong one, so everything here
either gives bash's own answer or None. The agent harness has its own shell (`dmgate.agent.shell`),
which must not use this module: it is what the resolver is checked against.
"""

from __future__ import annotations

import re

_SPACE = ("", " ", "\t", "\n")


def expand_braces(word: str, limit: int) -> list[str] | None:
    """`a{b,c}` to [`ab`, `ac`] and `{1..3}` to [`1`, `2`, `3`], quoting left in place. [word] when there
    is nothing to expand; None when there would be more than `limit` words, or a range this does not
    read the way bash does."""
    pair = _find_pair(word)
    if pair is None:
        return [word]
    start, end = pair
    inside = word[start + 1:end]
    items = _split_items(inside)
    if len(items) > 1:
        middle: list[str] = []
        for item in items:
            sub = expand_braces(item, limit)
            if sub is None:
                return None
            middle += sub
    else:
        sequence = _sequence(inside, limit)
        if sequence is None:
            return None
        middle = sequence or ["{" + inside + "}"]
    rest = expand_braces(word[end + 1:], limit)
    if rest is None or len(middle) * len(rest) > limit:
        return None
    return [word[:start] + m + r for m in middle for r in rest]


def _find_pair(word: str) -> tuple[int, int] | None:
    """The first `{` with a `}` that makes a list or a range of it."""
    start = -1
    while (start := _scan(word, start + 1, "{")) is not None:
        end = _scan(word, start + 1, "}")
        if end is not None:
            return start, end
    return None


def _split_items(inside: str) -> list[str]:
    items, start = [], 0
    while (comma := _scan(inside, start, ",")) is not None:
        items.append(inside[start:comma])
        start = comma + 1
    return [*items, inside[start:]]


def _scan(text: str, i: int, want: str) -> int | None:
    """The next `want` that is outside quotes, substitutions and inner braces. A `}` only counts once a
    comma or `..` has made the braces mean something, which is how bash reads `{a},b}`."""
    level, separators = 0, want != "}"
    while i < len(text):
        c = text[i]
        after = text[i + 1:i + 2]
        if c == "\\":
            i += 2
        elif c == "$" and after == "{":
            level += 1
            i += 2
        elif c in "\"'`":
            i = _closing_quote(text, i) + 1
        elif c in "$<>" and after == "(":
            i = _closing_paren(text, i + 1) + 1
        elif c == want and level == 0 and separators:
            if want != "{" or text[max(i - 1, 0):i] not in _SPACE or after not in (*_SPACE, "}"):
                return i
            i += 1
        else:
            if c == "{":
                level += 1
            elif c == "}":
                level = max(level - 1, 0)
            elif level == 0 and (c == "," or (c == "." and after == "." and text[i + 2:i + 3] != want)):
                separators = True
            i += 1
    return None


def _closing_quote(text: str, i: int) -> int:
    quote = text[i]
    i += 1
    while i < len(text) and text[i] != quote:
        if quote != "'" and text[i] == "\\":
            i += 1
        elif quote == '"' and text[i:i + 2] == "$(":
            i = _closing_paren(text, i + 1)
        i += 1
    return i


def _closing_paren(text: str, i: int) -> int:
    depth = 0
    while i < len(text):
        c = text[i]
        if c == "\\":
            i += 1
        elif c in "\"'`":
            i = _closing_quote(text, i)
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return i


_RANGE = re.compile(r"([-+]?[0-9]+|[A-Za-z])\.\.([-+]?[0-9]+|[A-Za-z])(?:\.\.([-+]?[0-9]+))?")
_PADDED = re.compile(r"-?0[0-9]")


def _sequence(inside: str, limit: int) -> list[str] | None:
    """The words of `1..3` or `a..e..2`; [] when the braces are literal after all."""
    m = _RANGE.fullmatch(inside)
    if m is None:
        return []
    first, last = m[1], m[2]
    step = abs(int(m[3] or 1)) or 1
    letters = first.isalpha()
    if letters != last.isalpha():
        return []
    if letters and first.isupper() != last.isupper():
        return None  # the range runs through quotes, brackets and a backslash
    a, b = (ord(first), ord(last)) if letters else (int(first), int(last))
    count = abs(b - a) // step + 1
    if count > limit:
        return None
    values = range(a, a + (count * step if b >= a else -count * step), step if b >= a else -step)
    if letters:
        return [chr(v) for v in values]
    width = max(len(first), len(last)) if _PADDED.match(first) or _PADDED.match(last) else 0
    return [str(v).zfill(width) for v in values]


def unescape_double(text: str) -> str:
    """The text between double quotes, where a backslash only escapes $ ` " \\ and the line end."""
    return re.sub(r'\\([$`"\\\n])', lambda m: "" if m[1] == "\n" else m[1], text)


_ANSI_C = re.compile(
    r"\\(?:([0-7]{1,3})|x([0-9A-Fa-f]{1,2})|u([0-9A-Fa-f]{1,4})|U([0-9A-Fa-f]{1,8})|(.))", re.DOTALL
)
_ANSI_C_NAMED = {"a": "\a", "b": "\b", "e": "\x1b", "E": "\x1b", "f": "\f", "n": "\n", "r": "\r", "t": "\t",
                 "v": "\v", "\\": "\\", "'": "'", '"': '"', "?": "?"}


def unescape_ansi_c(text: str) -> str | None:
    """The text between $' and '. None for what depends on more than the text: a control character, a
    byte that is not a character by itself, or the NUL that cuts the word short."""
    out, at = [], 0
    for m in _ANSI_C.finditer(text):
        out.append(text[at:m.start()])
        at = m.end()
        octal, byte, short, long, other = m.groups()
        if other is not None:
            if other == "c":
                return None
            out.append(_ANSI_C_NAMED.get(other, "\\" + other))
            continue
        code = int(octal, 8) if octal else int(byte or short or long, 16)
        if code == 0 or code > 0x10FFFF or ((octal or byte) and code > 0x7F):
            return None
        out.append(chr(code))
    return "".join(out) + text[at:]
