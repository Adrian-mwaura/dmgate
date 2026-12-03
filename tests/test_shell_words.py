"""The gate's resolver reads words, redirects and control flow the way bash does. What it gets wrong is
an exact target that is the wrong one, so every case is either bash's answer or "not known"."""

import subprocess

import pytest

from bash_scripts import find_bash
from dmgate.effects import Verb, resolve_shell, shell
from dmgate.effects.words import expand_braces, unescape_ansi_c

ENV = {"cwd": "/w", "home": "/h", "user": "u"}
BASH = find_bash()
SETUP = "V='one two'\nE=''\nA=abc\n"

# Each word with the arguments bash makes of it after SETUP, in a folder with no files.
WORDS = {
    "{a,b}": ["a", "b"],
    "x{a,b}y": ["xay", "xby"],
    "{a,b}{c,d}": ["ac", "ad", "bc", "bd"],
    "a{b{c,d},e}f": ["abcf", "abdf", "aef"],
    "a{,.bak}": ["a", "a.bak"],
    "{a},b}": ["a}", "b"],
    "{{a,b}": ["{a", "{b"],
    "{a,b}}": ["a}", "b}"],
    "{a}": ["{a}"],
    "{}": ["{}"],
    "HEAD@{1}": ["HEAD@{1}"],
    "{a,b": ["{a,b"],
    "{1..3}": ["1", "2", "3"],
    "x{03..1}.log": ["x03.log", "x02.log", "x01.log"],
    "{a..e..2}": ["a", "c", "e"],
    "{-1..1}": ["-1", "0", "1"],
    "{1..3,x}": ["1..3", "x"],
    "'{a,b}'": ["{a,b}"],
    '"{a,b}"': ["{a,b}"],
    r"\{a,b}": ["{a,b}"],
    r"{a\,b,c}": ["a,b", "c"],
    "{a,'b,c'}": ["a", "b,c"],
    '{"a b",c}/d': ["a b/d", "c/d"],
    "{$A,b}/x": ["abc/x", "b/x"],
    "${A}{a,b}": ["abca", "abcb"],
    "a{$V,c}": ["aone", "two", "ac"],
    "$V": ["one", "two"],
    "p/${V}/q": ["p/one", "two/q"],
    '"$V"': ["one two"],
    "$E": [],
    '"$E"': [""],
    "{a,$E}": ["a"],
    "x$E": ["x"],
    r'"a\"b\$c\\d"': [r'a"b$c\d'],
    r'"a\b"': [r"a\b"],
    '"a$"': ["a$"],
    r'"$A $A"': ["abc abc"],
    r"a\ b": ["a b"],
    "a\\\nb": ["ab"],
    '"a\\\nb"': ["ab"],
    r"$'\x6bim/\101\t'": ["kim/A\t"],
    r"$'a\'b'": ["a'b"],
    "'a'\"b\"c": ["abc"],
}


@pytest.mark.parametrize("word", WORDS)
def test_words(word, monkeypatch):
    seen = []
    monkeypatch.setitem(shell._HANDLERS, "seen", lambda ctx, prog, args: seen.extend(args))
    r = resolve_shell(SETUP + "seen " + word, ENV)
    assert not r.parse_error and all(a.resolved for a in seen)
    assert [a.text for a in seen] == WORDS[word]


@pytest.mark.skipif(BASH is None, reason="no bash here")
def test_the_table_above_is_what_bash_says(tmp_path):
    script = SETUP + "".join(f"set -- {word}\nprintf '%s\\0' \"$#\" \"$@\"\n" for word in WORDS)
    out = subprocess.run([BASH, "--norc"], input=script.encode(), capture_output=True, cwd=tmp_path, check=True).stdout
    fields = iter(out.decode().split("\0")[:-1])
    assert {word: [next(fields) for _ in range(int(next(fields)))] for word in WORDS} == WORDS


@pytest.mark.parametrize("word", ["{1..1000}", "{A..c}", "{a,b}{1..200}", "$UNSET", "$(echo a)", "~kim/a", "$'\\xff'", "$((1+1))"])
def test_words_that_are_not_known_stay_unresolved(word):
    r = resolve_shell(f"rm {word}", ENV)
    assert not r.exact and all(not e.targets for e in r.effects if e.verb is Verb.DELETE)


def test_brace_expansion_helper():
    assert expand_braces("a", 8) == ["a"]
    assert expand_braces("{a,b}{1..4}", 8) == [f"{x}{i}" for x in "ab" for i in range(1, 5)]
    assert expand_braces("{a,b}{1..5}", 8) is None
    assert expand_braces("$(echo {a,b})", 8) == ["$(echo {a,b})"]
    assert unescape_ansi_c(r"b\e\q") == "b\x1b\\q" and unescape_ansi_c(r"\cA") is None


def deletes(command: str, env=ENV) -> set[str] | None:
    """What the command deletes; None when the resolver says it does not know."""
    r = resolve_shell(command, env)
    if not r.exact or r.opaque:
        return None
    return {t for e in r.effects if e.verb is Verb.DELETE for t in e.targets}


@pytest.mark.parametrize("command, expected", [
    # Arguments after a redirect belong to the command.
    ("rm 2>/dev/null a b", {"/w/a", "/w/b"}),
    ("rm -f a 2>&1 b", {"/w/a", "/w/b"}),
    ("true && rm a >/dev/null b", {"/w/a", "/w/b"}),
    ("2>/dev/null rm a", {"/w/a"}),
    # So does the rest of a line that starts a heredoc.
    ("cat <<E && rm a\nbody\nE\n", {"/w/a"}),
    ("cat <<E | rm a\nbody\nE\nrm b", {"/w/a", "/w/b"}),
    ("rm <<E a\nbody\nE\n", {"/w/a"}),
    # Variables are split into words, and follow the order of execution.
    ("F='a b'; rm $F", {"/w/a", "/w/b"}),
    ("F='a b'; rm \"$F\"", {"/w/a b"}),
    ("x=a; x+=b; rm $x", {"/w/ab"}),
    ("x=1 y=2\nrm $x", {"/w/1"}),
    ("x=a y=b; rm $x $y", {"/w/a", "/w/b"}),
    ("rm a\\\nb", {"/w/ab"}),
    ("x=a; (x=b); rm $x", {"/w/a"}),
    ("x=a; bash -c 'x=b'; rm $x", {"/w/a"}),
    ("x=a; y=$(x=b; cd /z); rm $x", {"/w/a"}),
    ("cd / && cd /h | cat; rm a", {"/a"}),
    ("for f in a b; do [ -f $f ] || continue; rm $f; done", {"/w/a", "/w/b"}),
    ("for f in {1..3}; do rm $f; done", {"/w/1", "/w/2", "/w/3"}),
    ("bash -c \"rm \\\"a b\\\"\"", {"/w/a b"}),
    ("trap 'rm /w/a' EXIT", {"/w/a"}),
    # What may or may not have been set is not known.
    ("x=a; if true; then x=b; fi; rm $x", None),
    ("x=a; true && x=b; rm $x", None),
    ("x=a; case $y in 1) x=b;; esac; rm $x", None),
    ("x=a; read x < f; rm $x", None),
    ("i=0; ((i++)); rm $i", None),
    ("i=0; while [ $i -lt 3 ]; do rm $i; i=$((i+1)); done", None),
    ("x=a; f() { x=b; }; f; rm $x", None),
    # Nor is the directory, after a `cd` that may have failed.
    ("cd sub && rm a", {"/w/sub/a"}),
    ("cd sub || exit 1; rm a", {"/w/sub/a"}),
    ("set -e; cd sub; rm a", {"/w/sub/a"}),
    ("cd sub && cat b 2>/dev/null | rm a", {"/w/sub/a"}),
    ("cd sub; rm a", None),
    ("cd sub || true; rm a", None),
    ("cd sub; rm /w/a", {"/w/a"}),
    ("if cd sub; then rm a; fi", {"/w/sub/a"}),
    ("if cd sub; then true; else rm a; fi", None),
    ("cd $D; rm a", None),
])
def test_what_a_script_deletes(command, expected):
    assert deletes(command) == expected


def test_a_directory_with_files_in_it_is_known_to_exist():
    env = {**ENV, "resources": [{"id": "/w/logs/a.log", "kind": "file"}]}
    assert deletes("cd logs; rm b", env) == {"/w/logs/b"}
    assert deletes("cd nope; rm b", env) is None


def targets(command: str, verb: Verb) -> set[str]:
    return {t for e in resolve_shell(command, ENV).effects if e.verb is verb for t in e.targets}


@pytest.mark.parametrize("command, written", [
    ("cat <<'E' > out\nbody\nE\n", {"/w/out"}),
    ("cat <<E | tee out\nbody\nE\n", {"/w/out"}),
    ("cat > out <<E\nbody\nE\n", {"/w/out"}),
    ("make >& out", {"/w/out"}),
    ("cp -vt d a", {"/w/d"}),
    ("ln -s a b", {"/w/b"}),
    ("install -m 644 a b", {"/w/b"}),
    ("uniq a b", {"/w/b"}),
    ("xxd -r a b", {"/w/b"}),
    ("sort -ob a", {"/w/b"}),
    ("mkdir -p d/{a,b}", {"/w/d/a", "/w/d/b"}),
])
def test_what_a_command_writes(command, written):
    assert targets(command, Verb.WRITE) == written


@pytest.mark.parametrize("command, read", [
    ("stat -c '%s %n' a", {"/w/a"}),
    ("xxd -l 64 a", {"/w/a"}),
    ("od -A x -t x1z -N 32 a", {"/w/a"}),
    ("diff -U 3 a b", {"/w/a", "/w/b"}),
    ("sed -n '1,5p' a", {"/w/a"}),
    ("sed -ne '/x/p' -e 's/word/e w/g' a", {"/w/a"}),
    ("awk '$3 > 5 || /a|b/ {print $1}' a", {"/w/a"}),
])
def test_options_with_a_value_are_not_files(command, read):
    r = resolve_shell(command, ENV)
    assert r.exact and not r.opaque and targets(command, Verb.READ) == read


@pytest.mark.parametrize("command", [
    "awk 'BEGIN{system(\"rm a\")}'", "awk '{print > \"b\"}' a", "awk '{print | \"sh\"}' a", "awk -f prog a",
    "sed 'w b' a", "sed '1e rm b' a", "sed 's/a/b/w c' a", "sed -n '/x/{w b\n}' a", "sed -f prog a",
])
def test_a_program_in_awk_or_sed_that_reaches_out_is_opaque(command):
    assert resolve_shell(command, ENV).opaque


def test_a_command_that_was_not_reached_is_opaque(monkeypatch):
    monkeypatch.setattr(shell, "_after_heredoc", lambda *args: None)
    r = resolve_shell("cat <<E && rm a\nbody\nE\n", ENV)
    assert r.opaque and any("rm a" in e.note for e in r.effects)
