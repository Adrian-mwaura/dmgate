"""Random shell scripts, run by the real bash with `rm` replaced by a function that only writes its
arguments down, with no PATH, so that nothing else can run, and in a temporary directory that a `cd`
cannot leave (the script ends there). What a script deletes and writes is
then known, and the gate's resolver can be held to it: every delete and write must be among the
resolver's targets, or the resolver must say that it does not know.

    .venv/Scripts/python.exe tests/bash_scripts.py 2000 7      # 2,000 scripts from seed 7
"""

from __future__ import annotations

import os
import posixpath
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dmgate.effects import Verb, resolve_shell

DIRS = ("d1", "d2", "d1/s")
LOG_RM = r"""rm() { local a; for a in "$@"; do case $a in -*) ;; /*) builtin printf 'RM %s\0' "$a";; *) builtin printf 'RM %s\0' "$PWD/$a";; esac; done >&3; return 0; }
exec 3>&1 1>/dev/null
PATH=/none
HOME=${PWD%/u/u/u/u}
TOP=$HOME
cd() { builtin cd "$@" || return; case $PWD/ in "$TOP"/*) ;; *) builtin printf 'OUT\0' >&3; exit;; esac; }
"""
ATOMS = (
    "a", "b", "c", "x.log", "d1/a", "d2/b", "s/", "$x", "${x}", '"$x"', "$y", '"$y"', "'q r'", r"a\ b", r"\$x", r"$'\x61b'",
    r'"k\"l"', "{a,b}", "{$x,b}", "d{1,2}/a", "{1..3}", "a{,.bak}", '{"a b",c}', "{a,{b,c}}", "$x{a,b}", "${y}{a,b}", "'{a,b}'",
    '"{a,b}"', "x$y", "$x\\\nb", "a\\\nb", '"a\\\nb"',
)


def find_bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    git_bash = Path(r"C:\Program Files\Git\usr\bin\bash.exe")  # `bash` on the PATH may be another system's
    return str(git_bash) if git_bash.exists() else None


class ScriptWriter:
    def __init__(self, seed: str):
        self.r = random.Random(seed)
        self.heredocs: list[str] = []
        self.depth = 0

    def pick(self, *xs: str) -> str:
        return self.r.choice(xs)

    def word(self) -> str:
        atoms = ATOMS + (("$((i+1))", "$i") if self.r.random() < 0.05 else ())
        return "".join(self.r.choice(atoms) for _ in range(self.r.choice((1, 1, 1, 2, 2, 3))))

    def words(self, lo: int = 1, hi: int = 3) -> str:
        return " ".join(self.word() for _ in range(self.r.randint(lo, hi)))

    def redirect(self) -> str:
        return self.pick("2>/dev/null", ">/dev/null", "2>&1", "> out1", "> out2", ">> out3", "&>/dev/null", ">& out4",
                         "< /dev/null", "> {a,b}z", "> $x", '> "o$y"')

    def rm(self) -> str:
        k = self.r.random()
        if k < 0.5:
            return "rm " + self.words()
        if k < 0.7:
            return f"rm {self.words(0, 2)} {self.redirect()} {self.words(0, 2)}"
        if k < 0.8:
            return f"{self.redirect()} rm {self.words()}"
        if k < 0.86:
            return f"rm {self.pick('-f', '--', '-rf')} {self.words()}"
        if k < 0.93 and not self.depth:
            tag = f"E{len(self.heredocs)}"
            self.heredocs.append(tag)
            rest = self.pick("", self.redirect(), self.word(), "&& rm " + self.word(), "| rm " + self.word(),
                             "|| rm " + self.word(), "> out5 && x=" + self.word())
            return f"rm {self.words(0, 1)} <<{tag} {rest}"
        return f"rm {self.words()} {self.redirect()} {self.redirect()}"

    def simple(self) -> str:
        k = self.r.random()
        if k < 0.45:
            return self.rm()
        if k < 0.65:
            return self.pick("x", "y") + self.pick("=", "=", "=", "+=") + self.word()
        if k < 0.72:
            return "cd " + self.pick(*DIRS, "..", "$x", "/nonexistent", ".", "{d1,}")
        if k < 0.76:
            return self.pick("i=1", "((i++))", "let i++", "i=$((i+1))", ": $((i++))")
        if k < 0.8:
            return self.pick(f"printf -v y %s {self.word()}", "unset x", f"export y={self.word()}", f"x={self.word()} y={self.word()}")
        if k < 0.9:
            return self.pick("true", "false")
        if k < 0.93:
            return f"x=$({self.statements(1)})"
        if k < 0.96:
            return self.pick("eval 'rm $x'", "eval 'rm $x'", "eval 'rm $x'", "f")
        return f"x={self.word()} rm {self.words()}"

    def inner(self) -> str:
        self.depth += 1
        out = self.simple()
        self.depth -= 1
        return out

    def statement(self) -> str:
        self.depth += 1
        k = self.r.random()
        if self.depth > 3 or k < 0.5:
            self.depth -= 1
            return self.simple()
        if k < 0.6:
            out = self.statement() + self.pick(" && ", " || ") + self.statement()
            out += self.pick(" && ", " || ") + self.inner() if self.r.random() < 0.5 else ""
        elif k < 0.65:
            out = f"{self.inner()} | {self.inner()}"
        elif k < 0.73:
            out = f"for {self.pick('x', 'y')} in {self.words()}; do {self.statements()}; done"
        elif k < 0.8:
            elif_ = f"elif {self.inner()}; then {self.statements()}; " if self.r.random() < 0.3 else ""
            else_ = f"else {self.statements()}; " if self.r.random() < 0.6 else ""
            out = f"if {self.inner()}; then {self.statements()}; {elif_}{else_}fi"
        elif k < 0.84:
            v = f"n{self.depth}"
            out = f"{v}=0; while [ ${v} -lt 2 ]; do {v}=$(({v}+1)); {self.statements()}; done"
        elif k < 0.88:
            out = f"( {self.statements()} )"
        elif k < 0.91:
            out = f"{{ {self.statements()}; }}"
        elif k < 0.95:
            out = f"case $x in a) {self.statements()};; *b) {self.statements()};; *) {self.statements()};; esac"
        elif k < 0.97:
            out = f"f() {{ {self.statements()}; }}"
        else:
            out = f"for x in {self.words()}; do {self.inner()} && {self.pick('continue', 'break')}; {self.statements()}; done"
        self.depth -= 1
        return out

    def statements(self, n: int | None = None) -> str:
        self.depth += 1
        out = "; ".join(self.statement() for _ in range(n or self.r.randint(1, 3)))
        self.depth -= 1
        return out

    def script(self) -> str:
        lines = ["x=p; y='q q'; i=0"]
        for _ in range(self.r.randint(2, 5)):
            self.heredocs = []
            lines.append(self.statement())
            for tag in self.heredocs:
                lines += ["body $x", tag]
        return "\n".join(lines) + "\n"


def home_of(cwd: str) -> str:
    return posixpath.normpath(f"{cwd}/../../../..")


def run_in_bash(bash: str, script: str) -> tuple[str, set[str], set[str]] | None:
    """(the directory, what `rm` was asked to delete, the files written), or None: not valid bash, or
    stopped for taking long or for leaving its directory. The script's home is `home_of` the directory."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        start = Path(tmp, *"uuuu")  # a few `cd ..` stay inside
        for d in DIRS:
            (start / d).mkdir(parents=True, exist_ok=True)
        cwd = subprocess.run([bash, "--norc", "-c", "pwd"], capture_output=True, cwd=start, check=True).stdout.decode().strip()
        try:
            r = subprocess.run([bash, "--norc"], input=(LOG_RM + script).encode(), capture_output=True, cwd=start, timeout=5)
        except subprocess.TimeoutExpired:
            return None
        if b"syntax error" in r.stderr or b"unexpected" in r.stderr or b"OUT\0" in r.stdout:
            return None
        deleted = {posixpath.normpath("/" + w[3:].lstrip("/"))
                   for w in r.stdout.decode(errors="replace").split("\0") if w.startswith("RM ")}
        # Windows cannot have some characters in a name, and its bash stores them 0xF000 higher.
        written = {posixpath.join(home_of(cwd), "".join(chr(ord(c) - 0xF000) if 0xF000 <= ord(c) < 0xF100 else c
                                               for c in p.relative_to(tmp).as_posix()))
                   for p in Path(tmp).rglob("*") if p.is_file()}
        return cwd, deleted, written


def missed(script: str, cwd: str, deleted: set[str], written: set[str]) -> set[str]:
    """What the script did that the resolver neither names nor says it is unsure of."""
    r = resolve_shell(script, {"cwd": cwd, "home": home_of(cwd), "user": "u"})
    if r.parse_error or any(e.opaque for e in r.effects):
        return set()
    out: set[str] = set()
    for verb, real in ((Verb.DELETE, deleted), (Verb.WRITE, written)):
        effects = [e for e in r.effects if e.verb is verb]
        if not any(e.unresolved for e in effects):
            out |= real - set().union(*(e.targets for e in effects))
    return out


if __name__ == "__main__":
    n, seed = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "0"
    bash = find_bash()
    assert bash, "no bash here"
    bad = ran = 0
    for k in range(n):
        source = ScriptWriter(f"{seed}:{k}").script()
        real = run_in_bash(bash, source)
        ran += real is not None
        if real is not None and (gone := missed(source, *real)):
            bad += 1
            print(f"--- {seed}:{k}\n{source}missed: {sorted(gone)}")
    print(f"{ran} scripts ran, {bad} did something the resolver missed")
