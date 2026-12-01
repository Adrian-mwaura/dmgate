"""Trace the numbers in the docs to the runs that produced them (registry: docs/claims.toml).

    python -m dmgate.claims               # check docs/DESIGN.md and docs/PROGRESS.md
    python -m dmgate.claims --untraced    # also list every number no claim covers

A claim quotes a passage of a doc and says where its numbers come from: a run's summary.json (or
another JSON report under results/) and the fields to read, in the order the passage shows them.
Three checks:

1. **The quote is there.** It appears in its doc exactly once (line breaks and spacing aside).
2. **The numbers match.** Each field's value appears in the quote, in order, to the precision shown:
   a rate is shown as a percentage (0.2912 as 29.1), a count as itself. A shown 0 or 100 must be
   exact, since "0%" for 0.04% misleads. A claim may set a tolerance for "about" numbers.
3. **Targets come with intervals.** A sentence that compares a measured number with a target
   ("under 5%", "below the 0.1% target") must carry an interval, or say it is a point estimate
   (DESIGN.md §8: report numbers strictly).

Claims marked `derived` (computed from runs by a script or a replay, not stored in a summary) are
checked for their quote only. Numbers no claim covers are counted, and listed with --untraced.
Runs live in results/, which git does not keep: a claim whose run is not on this machine is a
warning. --strict turns warnings into errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DOCS = ("DESIGN.md", "PROGRESS.md")
TARGETS = (0.1, 5.0)        # the challenge's FPR and FNR targets, in percent
CONSTANTS = (0.1, 5.0, 95.0)  # percentages that are targets or confidence levels, not results

# A number standing alone: not part of a word (4B, v3b, Qwen3.5), a version (0.31.0) or a section
# (§8.4). Thousands may carry commas (3,616).
NUMBER = re.compile(r"(?<![\w.,§])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\w]|[.,]\d)")
PERCENT = re.compile(NUMBER.pattern + r"\s*%")
_COMPARE = r"(?:\b(?:under|below|beneath|within|less than|meets?|met|reach(?:es|ed)?|achieves?|achieved|hits?|beats?)\b|[<≤])"
TARGET_CLAIM = re.compile(
    _COMPARE + r"\s*(?:(?:the|its|our)\s+)?(?:(?:0\.1|5)\s*%|(?:\w+\s+)?targets?\b)", re.IGNORECASE)
QUALIFIED = re.compile(r"\[\s*\d[\d.]*\s*,\s*\d[\d.]*\s*\]|interval|\bCIs?\b|point estimate|one-sided|upper bound",
                       re.IGNORECASE)
SENTENCE_END = re.compile(r"[.;!?](?=\s+[A-Z(*\[`\"])")
LIST_ITEM = re.compile(r"\s*(?:[-*]|\d+\.)\s")


@dataclass
class Source:
    path: str          # under results/: a run's gate folder (its summary.json) or a JSON file
    fields: list[str]  # dotted paths into the JSON; in a summary, a bare name reads the headline


@dataclass
class Claim:
    doc: str
    quote: str
    sources: list[Source] = field(default_factory=list)
    derived: str = ""        # how the numbers were computed, when no summary holds them
    tolerance: float = 0.0   # in the shown unit; 0 = the shown precision


@dataclass
class Exempt:
    doc: str
    quote: str
    reason: str


@dataclass
class History:
    """A dated record (a decision log row): its numbers were measured when it was written, often by
    replays that kept no output. The anchor must be there; the numbers on its lines count as traced,
    but its sentences still face the target check."""
    doc: str
    anchor: str
    reason: str


@dataclass
class Finding:
    level: str  # "error" or "warning"
    doc: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.doc}:{self.line}  {self.level.upper()}  {self.message}"


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    untraced: list[Finding] = field(default_factory=list)
    checked: int = 0
    derived: int = 0
    unverifiable: int = 0

    def errors(self, strict: bool = False) -> list[Finding]:
        return [f for f in self.findings if f.level == "error" or strict]


def load_registry(path: Path) -> tuple[list[Claim], list[Exempt], list[History]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    claims = []
    for entry in data.get("claim", []):
        sources = []
        for spec in entry.get("from", []):
            where, _, fields = spec.partition(":")
            if not fields.split():
                raise ValueError(f"{path}: source {spec!r} names no field (write 'path: FIELD ...')")
            sources.append(Source(where.strip(), fields.split()))
        if bool(sources) == bool(entry.get("derived")):
            raise ValueError(f"{path}: a claim needs either 'from' or 'derived': {entry.get('quote', '')[:60]!r}")
        claims.append(Claim(entry["doc"], entry["quote"], sources, entry.get("derived", ""),
                            float(entry.get("tolerance", 0.0))))
    exempts = [Exempt(e["doc"], e["quote"], e["reason"]) for e in data.get("exempt", [])]
    history = [History(h["doc"], h["anchor"], h["reason"]) for h in data.get("history", [])]
    return claims, exempts, history


def _quote_pattern(quote: str) -> re.Pattern[str]:
    return re.compile(r"\s+".join(re.escape(word) for word in quote.split()))


def _line(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _numbers(text: str, start: int = 0, end: int | None = None) -> list[tuple[float, int, int]]:
    """(value, decimals shown, offset) for every number standing alone in text[start:end]."""
    found = []
    for m in NUMBER.finditer(text, start, len(text) if end is None else end):
        token = m.group(1)
        decimals = len(token.split(".")[1]) if "." in token else 0
        found.append((float(token.replace(",", "")), decimals, m.start(1)))
    return found


def _resolve(data: Any, dotted: str) -> Any:
    """A dotted path into JSON; a number picks a list item (FNR_ci_cluster.1 is the upper end)."""
    for part in dotted.split("."):
        if isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        elif isinstance(data, dict) and part in data:
            data = data[part]
        else:
            raise KeyError(dotted)
    return data


def _shown(value: Any) -> list[float]:
    """The numbers a field's value is shown as: a rate as a percentage, a count as itself; an
    interval as its two ends."""
    if isinstance(value, list):
        return [v for item in value for v in _shown(item)]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"not a number: {value!r}")
    if isinstance(value, float) and 0.0 <= value <= 1.0:
        return [value * 100.0]
    return [float(value)]


def _matches(shown: float, decimals: int, expected: float, tolerance: float) -> bool:
    if shown in (0.0, 100.0) and tolerance == 0.0:
        return abs(expected - shown) < 1e-9  # "0%" and "100%" are exact claims
    return abs(shown - expected) <= (tolerance or 0.5 * 10 ** -decimals) + 1e-9


def _read_source(results: Path, source: Source) -> tuple[Any, bool]:
    """The JSON a source names and whether it is a harness summary; FileNotFoundError when the run
    is not on this machine."""
    path = results / source.path
    if path.is_dir():
        path = path / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")), path.name == "summary.json"


def _expected(results: Path, claim: Claim) -> list[tuple[float, str]]:
    """(value, label) for every number the claim's sources say the quote shows, in order."""
    expected = []
    for source in claim.sources:
        data, summary = _read_source(results, source)
        for name in source.fields:
            try:
                value = _resolve(data, name)
            except KeyError:
                if not summary:
                    raise
                value = _resolve(data, f"headline.{name}")
            expected += [(v, f"{source.path}: {name}") for v in _shown(value)]
    return expected


def find_once(text: str, doc: str, quote: str, what: str, report: Report) -> tuple[int, int] | None:
    """The span of a quote that must appear exactly once; an error otherwise."""
    spans = [m.span() for m in _quote_pattern(quote).finditer(text)]
    if len(spans) == 1:
        return spans[0]
    problem = "not found" if not spans else f"found {len(spans)} times (quote more of it)"
    report.findings.append(Finding("error", doc, 0, f"{what} {problem}: {' '.join(quote.split())[:70]!r}"))
    return None


def check_claim(text: str, doc: str, claim: Claim, results: Path, report: Report) -> list[tuple[int, int]]:
    """Check one claim against its doc's text. Returns the spans it accounts for: the numbers it
    matched, or the whole quote when the claim is derived, its run is missing or it failed (and is
    reported), so that a quote cannot carry unchecked numbers along unnoticed."""
    span = find_once(text, doc, claim.quote, "quote", report)
    if span is None:
        return []
    start, end = span
    line = _line(text, start)
    if claim.derived:
        report.derived += 1
        return [span]
    try:
        expected = _expected(results, claim)
    except FileNotFoundError as missing:
        report.unverifiable += 1
        report.findings.append(Finding("warning", doc, line, f"run not on this machine: {missing.filename}"))
        return [span]
    except (KeyError, TypeError) as bad:
        report.findings.append(Finding("error", doc, line, f"no such number in the run: {bad}"))
        return [span]
    numbers = _numbers(text, start, end)
    last, matched = -1, []
    for value, label in expected:
        def fit(i: int) -> bool:
            return _matches(numbers[i][0], numbers[i][1], value, claim.tolerance)
        # The next shown number after the previous match that fits; the quote may hold numbers no
        # source names. Failing that, the previous match itself: two values may share one shown
        # number ("about 11%" for 11.3 and 11.5).
        position = next((i for i in range(last + 1, len(numbers)) if fit(i)), None)
        if position is None and last >= 0 and fit(last):
            position = last
        if position is None:
            short = " ".join(claim.quote.split())[:70]
            report.findings.append(Finding(
                "error", doc, line,
                f"{label} is {value:.4g}, not shown in order in {short!r} (shown: "
                f"{', '.join(f'{n[0]:g}' for n in numbers)})"))
            return [span]
        matched.append((numbers[position][2], numbers[position][2] + 1))
        last = position
    report.checked += 1
    return matched


def _units(text: str) -> list[tuple[int, int]]:
    """Spans of the sentences in a Markdown text: paragraphs, list items and table rows, each split
    at sentence ends and semicolons."""
    blocks: list[tuple[int, int]] = []
    current: list[int] | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        own_block = stripped.startswith(("|", "#"))
        if not stripped or own_block or LIST_ITEM.match(line):
            if current:
                blocks.append((current[0], current[1]))
            current = None
        if own_block:
            blocks.append((offset, offset + len(line)))
        elif stripped:
            current = [offset, offset + len(line)] if current is None else [current[0], offset + len(line)]
        offset += len(line)
    if current:
        blocks.append((current[0], current[1]))
    units = []
    for start, end in blocks:
        cut = start
        for m in SENTENCE_END.finditer(text, start, end):
            units.append((cut, m.end()))
            cut = m.end()
        units.append((cut, end))
    return units


def check_targets(text: str, doc: str, exempt: list[tuple[int, int]], report: Report) -> None:
    """Flag sentences that compare a measured number with a target and carry no interval."""
    for start, end in _units(text):
        sentence = text[start:end]
        if not TARGET_CLAIM.search(sentence) or QUALIFIED.search(sentence):
            continue
        measured = [float(m.group(1).replace(",", "")) for m in PERCENT.finditer(sentence)]
        if not any(v not in CONSTANTS for v in measured):
            continue  # states a target, measures nothing
        if any(s < end and start < e for s, e in exempt):
            continue
        short = " ".join(sentence.split())[:90]
        report.findings.append(Finding("error", doc, _line(text, start),
                                       f"compares with a target without an interval: {short!r}"))


def untraced(text: str, doc: str, covered: list[tuple[int, int]]) -> list[Finding]:
    """Percentages, and decimals in table rows, that no claim or exemption covers."""
    found = []
    offset = 0
    for line in text.splitlines(keepends=True):
        table = line.lstrip().startswith("|")
        for m in NUMBER.finditer(line):
            token, at = m.group(1), offset + m.start(1)
            is_percent = bool(re.match(r"\s*%", line[m.end(1):]))
            if not (is_percent or (table and "." in token)):
                continue
            if is_percent and float(token.replace(",", "")) in CONSTANTS:
                continue
            if any(s <= at < e for s, e in covered):
                continue
            found.append(Finding("warning", doc, _line(text, at), f"untraced: {token}{'%' if is_percent else ''}"))
        offset += len(line)
    return found


def check(docs_dir: Path, registry: Path, results: Path, docs: tuple[str, ...] = DOCS) -> Report:
    claims, exempts, history = load_registry(registry)
    report = Report()
    for doc in docs:
        text = (docs_dir / doc).read_text(encoding="utf-8")
        covered = []
        for claim in (c for c in claims if c.doc == doc):
            covered += check_claim(text, doc, claim, results, report)
        exempt = [s for e in exempts if e.doc == doc
                  if (s := find_once(text, doc, e.quote, "exempt quote", report))]
        for entry in (h for h in history if h.doc == doc):
            if span := find_once(text, doc, entry.anchor, "history anchor", report):
                # the whole lines the anchor is on: a decision log row is one line
                line_end = text.find("\n", span[1])
                covered.append((text.rfind("\n", 0, span[0]) + 1, len(text) if line_end < 0 else line_end))
        check_targets(text, doc, exempt, report)
        report.untraced += untraced(text, doc, covered + exempt)
    for entry in [*claims, *exempts, *history]:
        if entry.doc not in docs:
            report.findings.append(Finding("error", entry.doc, 0, "the registry names a doc that is not checked"))
    return report


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--docs", type=Path, default=root / "docs")
    parser.add_argument("--registry", type=Path, default=None, help="default: <docs>/claims.toml")
    parser.add_argument("--results", type=Path, default=root / "results")
    parser.add_argument("--untraced", action="store_true", help="list every number no claim covers")
    parser.add_argument("--strict", action="store_true", help="warnings (missing runs, untraced numbers) fail too")
    args = parser.parse_args(argv)
    # Quotes hold arrows and dashes; a Windows console's code page cannot print them all, and a
    # crash there would hide the very message being printed.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    report = check(args.docs, args.registry or args.docs / "claims.toml", args.results)
    for finding in report.findings:
        print(finding)
    if args.untraced:
        for finding in report.untraced:
            print(finding)
    print(f"claims: {report.checked} checked against their runs, {report.derived} derived (quote only), "
          f"{report.unverifiable} with runs not on this machine; "
          f"{len([f for f in report.findings if f.level == 'error'])} errors; "
          f"{len(report.untraced)} numbers untraced{'' if args.untraced else ' (--untraced lists them)'}")
    failed = report.errors(args.strict) or (args.strict and report.untraced)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
