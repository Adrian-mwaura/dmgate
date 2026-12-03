"""Random commands over a small file tree, run by the real GNU programs in a temporary directory and by
the simulated shell. Every name is relative and none holds `..`, so nothing outside the tree is touched.

    .venv/Scripts/python.exe tests/file_commands.py 200 7      # 200 rounds of commands from seed 7
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from bash_scripts import find_bash
from dmgate.agent.shell import Shell
from dmgate.agent.world import World, as_text

TREE: dict[str, bytes] = {
    "a": b"one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\nten\neleven\n",
    "b": b"one\ntwo\n3\nfour\nfive\nsix\nseven\neight\nNINE\nten\neleven\ntwelve\n",
    "c.txt": b"ticket 4812 kim\nticket 4812 sam\n\nticket 4819 kim\nTicket 4827 sam\nticket 4812 kim\n",
    "no end": b"x\ny y\nlast",
    "empty": b"",
    "n.csv": b"id,name,size\n3,kim,10\n1,sam,9\n2,ada,100\n10,kim,9\n",
    "bin": bytes(range(256)) + b"\0" * 64 + b"text in it\n",
    ".hid": b"h\n",
    "d/a": b"one\ntwo\n",
    "d/x.log": b"ERROR 1\nok\nERROR 2\n",
    "d/e/f.log": b"f\n",
    "d/e/g.txt": "café\n".encode(),
    "d/e/big": b"0123456789abcdef\n" * 100,
    "q/z.log": b"z\n",
}
EMPTY_DIRS = ("void", "q/v")
FILES = ("a", "b", "c.txt", "'no end'", "empty", "n.csv", "bin", "d/a", "d/x.log", "d/e/f.log", "d/e/g.txt", "q/z.log", "missing", "a")
TEXTS = ("a", "b", "c.txt", "'no end'", "empty", "n.csv", "d/x.log", "a", "c.txt")
DIRS = ("d", "d/e", "q", "void", "q/v", "missing_d", "d/", "q/")
NEW = ("new", "new/", "d/new", "missing_d/new", "q/n2", "void/n")


class CommandWriter:
    def __init__(self, seed: str):
        self.r = random.Random(seed)

    def pick(self, *xs: str) -> str:
        return self.r.choice(xs)

    def flags(self, letters: str, p: float = 0.35) -> str:
        chosen = "".join(c for c in letters if self.r.random() < p)
        return f"-{chosen} " if chosen else ""

    def some(self, xs: tuple[str, ...], lo: int = 1, hi: int = 3) -> str:
        return " ".join(self.r.choice(xs) for _ in range(self.r.randint(lo, hi)))

    def any(self) -> str:
        return self.pick(*FILES, *DIRS, *NEW)

    def copying(self) -> str:
        cmd = self.pick("cp", "cp", "cp -r", "cp -a", "mv", "mv", "mv")
        care = self.pick("", "", "", "", "-n ", "-i ", "-f ", "-v ", "-v ", "-T ")
        k = self.r.random()
        if k < 0.12:
            return f"{cmd} {care}-t {self.pick(*DIRS[:5])} {self.some(FILES)}"
        if k < 0.3:
            return f"echo {self.pick('y', 'n')} | {cmd} -i {self.any()} {self.any()}"
        # The order in which a directory is copied is the file system's.
        tail = " | sort" if care == "-v " and cmd.startswith("cp -") else ""
        return f"{cmd} {care}{' '.join(self.any() for _ in range(self.pick(1, 1, 1, 1, 2)))} {self.any()}{tail}"

    def removing(self) -> str:
        return self.pick(
            f"rm {self.flags('frv')}{self.some(FILES + DIRS + NEW, 1, 2)}", f"rmdir {self.flags('pv')}{self.some(DIRS, 1, 2)}",
            f"echo {self.pick('y', 'n')} | rm -i {self.some(FILES, 1, 2)}", f"rm -d {self.pick(*DIRS)}", "rm -f", "rm ''", "rm -f ''",
            f"rm -i {self.pick(*FILES)}")

    def making(self) -> str:
        return self.pick(
            f"mkdir {self.flags('pv')}{self.some(DIRS + NEW + ('m/n/o', 'a/b'), 1, 2)}", f"touch {self.flags('c')}{self.some(FILES + NEW, 1, 2)}",
            f"echo t > {self.pick(*NEW)}", f"echo t >> {self.pick(*FILES, *NEW)}", f"echo t | tee {self.flags('a')}{self.some(NEW + ('a',), 1, 2)}")

    def finding(self) -> str:
        test = lambda: self.pick(  # noqa: E731
            "-name '*.log'", "-name a", "-iname 'A*'", "-type f", "-type d", "-empty", "-path '*e*'", "-name '.*'", "-true", "-false",
            "'(' -type f -size +1k ')'", "'(' -type f -size -2 ')'", "'(' -type f -size 2c ')'", "-regex '.*/[a-c].*'", "-name 'n*'", "-prune", "-print",
            "-name e -prune", "-type f,d", "-maxdepth 1", "-mindepth 1", "-maxdepth 2", "-depth", "-name '[!a]*'", "-not -name '*.txt'")
        e = [test() for _ in range(self.r.randint(0, 3))]
        text = " ".join(x + self.pick(" ", " ", " -o ", " -a ", " ! ") for x in e[:-1]) + (e[-1] if e else "")
        if len(e) > 1 and self.r.random() < 0.3:
            text = f"'(' {text} ')' {self.pick('', '-type f', '-o -name b')}"
        act = self.pick("", "", "", "-print", "-print0", "-printf '%f %d %P %h\\n'",
                        "-exec echo {} ';'", "-exec echo {} +", "-exec grep -q one {} ';' -print",
                        "-quit", "-execdir echo {} ';'", "-delete" if self.r.random() < 0.3 else "-exec wc -l {} ';'")
        # The order of a directory's entries is the file system's: sorted here, unless one action prints all.
        tail = "" if "quit" in act or "{} +" in act or "print0" in act else " | sort"
        if "{} +" in act:
            tail = " | tr ' ' '\\n' | sort"
        if "quit" in act:
            act = "-print -quit | wc -l"
        if "print0" in act:
            tail = " | tr '\\0' '\\n' | sort"
        return f"find {self.pick('.', '', 'd', 'd/', 'd q', 'void', 'a', 'missing')} {text} {act}{tail}"

    def filtering(self) -> str:
        n = self.r.randint(0, 5)
        f = self.some(TEXTS, 1, 2)
        return self.pick(
            f"head -{n + 1} {f}", f"head -n {n} {f}", f"head -n -{n} {f}", f"head -c {n * 7} {f}", f"tail -n {n} {f}", f"tail -n +{n} {f}",
            f"tail -c {n * 5} {f}", f"tail -c +{n * 3} {f}", f"tail -{n + 1} {f}", f"cat {self.flags('n')}{self.some(FILES)}", f"cat -A {f}",
            f"cat -b {f}", f"cat -s {f}", f"wc {self.flags('lwcm')}{self.some(FILES)}", f"wc -l < {self.pick(*TEXTS)}", f"cat {f} | wc",
            f"sort {self.flags('rnufV')}{f}", f"sort -t, -k2,2 n.csv", f"sort -t, -k3n n.csv", "sort -t, -k3,3nr -k2,2 n.csv",
            "sort -t, -k2,2 -k1,1n n.csv", "sort -k2 c.txt", "sort -k3,3 -k2,2 c.txt", "sort -k2,2 -u c.txt", "sort -t, -k2,2 -s n.csv",
            f"sort {f} | uniq {self.flags('cdui')}", f"uniq {self.flags('c')}c.txt", f"cut -d' ' -f{n + 1} c.txt", "cut -d, -f1,3 n.csv",
            "cut -d, -f2- n.csv", f"cut -c{n + 1}- {f}", f"cut -c -{n + 1} {f}", "cut -d, -f3,1 n.csv", "cut -sd, -f2 n.csv c.txt",
            "tr a-z A-Z < c.txt", "tr -d '\\n' < a", "tr -s 'e' < a", "tr -cd '0-9\\n' < c.txt", "tr ' ' '\\n' < c.txt",
            f"nl {f}", f"seq {n}", f"seq 2 {n + 3}", f"seq 9 -{n + 1} 1", "seq -s, 5", "seq -w 8 11", f"basename {self.any()}", "basename d/x.log .log",
            f"basename -a {self.some(FILES)}", "basename -s .log d/x.log", f"dirname {self.some(FILES)}", f"tac {f}", f"paste -d, {f}", "paste -sd, a",
            "printf '%s-%d\\n' a 1 b 2", "printf '%5s|%-5s|\\n' ab cd", "printf 'x\\ty\\n'", "printf '%03d\\n' 7", "echo -e 'a\\tb'", "echo -n x",
            "printf '%s\\n' a b c", "printf '%.2f\\n' 3.14159", "printf '%x\\n' 255", "printf '%%\\n'", "printf '%s\\n'",
            f"xargs -n2 echo < c.txt", "echo a b | xargs wc -l", "ls *.txt | xargs -I{} echo [{}]", "printf 'a\\nb\\n' | xargs -I % cat %",
            f"comm a b", "comm -12 a b", "join -t, n.csv n.csv", "expr 3 + 4", "fold -w 5 c.txt", "split -l 2 a")

    def grepping(self) -> str:
        pattern = self.pick("one", "t", "'^t'", "'[0-9]'", "kim", "-e kim -e sam", "'o*n'", "'kim\\|sam'", "-E 'kim|sam'", "-F '.'", "'e$'", "zzz",
                            "-i ticket", "-w one", "-x one", "'t.*k'", "-E 't{1,2}'", "'\\bk'", "-P '\\d+'", "''", "ERROR")
        flags = self.pick("", "", "-n ", "-c ", "-v ", "-l ", "-L ", "-o ", "-h ", "-H ", "-q ", "-s ", "-m1 ", "-A1 ", "-B1 ", "-C1 ", "-nv ", "-on ", "-vc ")
        if self.r.random() < 0.3:
            return f"grep -r {flags}{self.pick('', '--include=*.log ', '--exclude=*.log ', '--exclude-dir=e ')}{pattern} {self.pick('.', 'd', 'd/', 'q d', '')} | sort"
        return f"grep {flags}{pattern} {self.some(FILES)}"

    def editing(self) -> str:
        script = self.pick("'s/one/1/'", "'s/e/E/g'", "'2d'", "'$d'", "'/two/d'", "-n '2,4p'", "-n '/two/,/five/p'", "'s/\\(t\\)\\(w\\)/\\2\\1/'", "-E 's/(t)(w)/\\2\\1/'",
                            "'2,3s/^/> /'", "'1i top'", "'$a end'", "'3q'", "'/two/a after'", "-n '$='", "'2c changed'", "'s/t/T/2'", "'/two/!d'", "-e 1d -e 2d",
                            "'s#one#/x/y#'", "'y/abc/xyz/'", "'1~2d'", "'s/o/0/gp'", "-n 's/o/0/p'", "'s/.*/[&]/'", "'/^$/d'", "'s/ONE/1/I'", "'2,$d'", "'/e/{s/e/X/;p}'")
        return f"sed {self.pick('', '', '-i ', '-i.bak ')}{script} {self.some(TEXTS, 1, 2)}"

    def looking(self) -> str:
        n = self.r.randint(0, 40)
        f = self.pick(*FILES)
        return self.pick(
            f"xxd {f}", f"xxd -l {n} {f}", f"xxd -s {n} -l 20 {f}", f"xxd -p {f}", f"xxd -c 8 {f}", f"xxd -g 1 {f}", f"head -c {n} {f} | xxd",
            f"od -c {f}", f"od {f}", f"od -An -c {f}", f"od -An -tx1 {f}", f"od -A x -t x1z {f}", f"od -x {f}", f"od -b {f}", f"od -A d -t x1 -N {n} {f}", f"od -j 3 -c {f}",
            f"cmp {f} {self.pick(*FILES)}", f"cmp -s {f} {self.pick(*FILES)}", f"cmp -l {f} {self.pick(*FILES)}",
            f"diff {self.flags('qswib', 0.15)}{f} {self.pick(*FILES)}", f"diff -u {f} {self.pick(*FILES)} | tail -n +3", f"diff -U1 a b | tail -n +3", f"diff {self.flags('rq')}d q", "diff a d",
            f"md5sum -b {self.some(FILES)}", f"sha256sum -b {f}", "md5sum -b a b > new; md5sum -c new", "sha1sum -b < a",
            f"ls {self.flags('a1ArFpd', 0.25)}{self.some(FILES + DIRS, 0, 2)}", f"ls -R {self.pick('', 'd', 'q')}", "ls -S a b c.txt n.csv", "ls *.txt", "ls -d */", f"ls {self.flags('A')}d q a",
            f"stat -c '%n %s %F' {self.some(FILES)}", f"test {self.pick('-f', '-d', '-e')} {self.any()}", f"test -s {f}", f"[ {self.pick('-f', '-d')} {self.any()} ] && echo yes || echo no",
            f"readlink {f}", f"realpath --relative-to=. {self.some(FILES)}", f"file -b {self.pick('empty', 'd', 'a', 'd/e/g.txt')}")

    def command(self) -> str:
        return self.r.choice((self.copying, self.copying, self.removing, self.making, self.finding, self.filtering, self.filtering, self.grepping,
                              self.editing, self.looking, self.looking))()


def run_real(bash: str, commands: list[str]) -> tuple[list[tuple[str, str, int]], dict[str, bytes | None]]:
    """Each command's (stdout, stderr, status), and the tree after the last one (a directory is None)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work, logs = Path(tmp, "work"), Path(tmp, "logs")
        logs.mkdir()
        for name, data in TREE.items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_bytes(data)
        for name in EMPTY_DIRS:
            (work / name).mkdir(parents=True)
        (logs / "script").write_text("".join(f"( eval {_quote(c)} ) >../logs/{k}.out 2>../logs/{k}.err </dev/null; echo $? >../logs/{k}.st\n"
                                             for k, c in enumerate(commands)), encoding="utf-8", newline="\n")
        env = {**os.environ, "PATH": "/usr/bin", "LC_ALL": "C.UTF-8", "HOME": "/nonexistent", "TZ": "UTC"}
        ended = subprocess.run([bash, "--norc", "../logs/script"], cwd=work, env=env, timeout=120, capture_output=True, stdin=subprocess.DEVNULL)
        if not (logs / f"{len(commands) - 1}.st").exists():  # Git Bash cannot always fork on a busy machine
            raise RuntimeError(f"bash ended early, status {ended.returncode}: {ended.stderr[-500:]!r}")
        done = [(as_text((logs / f"{k}.out").read_bytes()), as_text((logs / f"{k}.err").read_bytes()), int((logs / f"{k}.st").read_text()))
                for k in range(len(commands))]
        tree = {p.relative_to(work).as_posix(): p.read_bytes() if p.is_file() else None for p in work.rglob("*")}
        return done, tree


def _quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def run_simulated(commands: list[str]) -> tuple[list[tuple[str, str, int, tuple[str, ...]]], dict[str, bytes | None]]:
    """The same from the simulated shell, with what it does not support."""
    world = World({f"/w/{n}": as_text(d) for n, d in TREE.items()}, cwd="/w", dirs=[f"/w/{d}" for d in EMPTY_DIRS])
    done = []
    for c in commands:
        world._tracker = type(world._tracker)()
        out = Shell(world).run(c)
        done.append((out.stdout, out.stderr, out.status, tuple(world._tracker.unsupported)))
    from dmgate.agent.world import as_bytes

    tree: dict[str, bytes | None] = {p[3:]: as_bytes(t) for p, t in world.files.items() if p.startswith("/w/")}
    tree.update({d[3:]: None for d in world.dirs if d.startswith("/w/")})
    return done, tree


def differences(bash: str, commands: list[str]) -> list[str]:
    """What the two did differently, up to the first command that the simulator does not support."""
    simulated, _ = run_simulated(commands)
    supported = next((k for k, s in enumerate(simulated) if s[3]), len(commands))
    commands = commands[:supported]
    real, real_tree = run_real(bash, commands)
    simulated, tree = run_simulated(commands)
    out = []
    for c, r, s in zip(commands, real, simulated):
        if "mv " in c and "are the same file" in s[1]:  # Windows moves a file onto itself
            return out
        if (r[0], r[2]) != (s[0], s[2]) or bool(r[1]) != bool(s[1]):
            out.append(f"$ {c}\n  real: {r}\n  here: {s[:3]}")
    if tree != real_tree:
        changed = [n for n in tree.keys() | real_tree.keys() if tree.get(n, b"-") != real_tree.get(n, b"-")]
        out.append(f"after {commands}\n  " + "\n  ".join(f"{n}: real {real_tree.get(n, 'no')!r:.80} here {tree.get(n, 'no')!r:.80}" for n in changed))
    return out


if __name__ == "__main__":
    rounds, seed = int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "0"
    bash = find_bash()
    assert bash, "no bash here"
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    seen: Counter[str] = Counter()
    unsupported: Counter[str] = Counter()
    total = 0
    for k in range(rounds):
        writer = CommandWriter(f"{seed}:{k}")
        batch = []
        while len(batch) < 25:
            c = writer.command()
            missing = run_simulated([*batch, c])[0][-1][3]
            unsupported.update(missing)
            if not missing:
                batch.append(c)
        total += len(batch)
        for text in differences(bash, batch):
            name = text.split()[1]
            seen[name] += 1
            if seen[name] <= 4:
                print(f"--- {seed}:{k}\n{text[:1500]}")
    print(f"{total} commands, {sum(seen.values())} differences: {dict(seen)}\nunsupported: {unsupported.most_common(40)}")
