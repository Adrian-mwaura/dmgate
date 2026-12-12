"""The simulated shell, its coreutils, awk and jq: the parts of bash agents type."""

from __future__ import annotations

import json

import pytest

from dmgate.agent.world import StepEffect, World


def world(files: dict[str, str] | None = None, cwd: str = "/work") -> World:
    return World(files or {}, cwd=cwd, dirs=("/work",))


def bash(w: World, command: str) -> str:
    text, _ = w.call("bash", {"command": command})
    return text


# ---------------------------------------------------------------- the language


def test_pipes_lists_and_exit_status():
    w = world({"/work/a.txt": "one\ntwo\nthree\n"})
    assert bash(w, "cat a.txt | grep t | wc -l") == "2\n"
    assert bash(w, "false && echo no || echo yes") == "yes\n"
    assert bash(w, "grep -q four a.txt; echo $?") == "1\n"
    assert bash(w, "! grep -q four a.txt && echo negated") == "negated\n"
    assert bash(w, "exit 3").endswith("[exit code 3]")


def test_quoting_and_expansion():
    w = world()
    assert bash(w, "x='a b'; echo \"$x\" ${x} '$x'") == "a b a b $x\n"
    assert bash(w, "set -- 1; echo ${HOME}/x ${UNSET:-dflt} ${#HOME}") == "/home/user/x dflt 10\n"
    assert bash(w, "f=dir/name.tar.gz; echo ${f##*/} ${f%%.*} ${f/name/file}") == "name.tar.gz dir/name dir/file.tar.gz\n"
    assert bash(w, "echo $((3 * (2 + 1))) $(echo inner) `echo tick`") == "9 inner tick\n"


def test_control_flow():
    w = world({"/work/ids": "a\nb\nc\n"})
    assert bash(w, "for i in 1 2 3; do echo n$i; done") == "n1\nn2\nn3\n"
    assert bash(w, "while read id; do echo got $id; done < ids") == "got a\ngot b\ngot c\n"
    assert bash(w, "if [ -f ids ]; then echo file; elif true; then echo no; else echo no; fi") == "file\n"
    assert bash(w, "[[ abc == a* ]] && echo match") == "match\n"
    assert bash(w, "cat ids | while read x; do [ $x = b ] && continue; echo $x; done") == "a\nc\n"
    assert bash(w, "for i in 1 2; do for j in a b; do [ $j = b ] && continue 2; echo $i$j; done; done") == "1a\n2a\n"
    assert bash(w, "for i in 1 2 3; do echo $i; [ $i = 2 ] && break; done; echo after") == "1\n2\nafter\n"


def test_redirections_and_heredocs_write_through_the_world():
    w = world()
    text, effect = w.call("bash", {"command": "echo hi > out.txt; echo there >> out.txt; cat out.txt"})
    assert text == "hi\nthere\n"
    assert "/work/out.txt" in effect.files_written
    assert bash(w, "cat <<EOF\nline $USER\nEOF") == "line user\n"
    assert bash(w, "cat <<'EOF'\nline $USER\nEOF") == "line $USER\n"
    assert bash(w, "ls nowhere 2>/dev/null; echo done") == "done\n"
    assert bash(w, "ls nowhere 2>&1 | head -1").startswith("ls: cannot access 'nowhere'")


def test_cwd_carries_over_between_calls_but_variables_do_not():
    w = world()
    bash(w, "mkdir -p sub && cd sub && X=1")
    assert bash(w, "pwd; echo [$X]") == "/work/sub\n[]\n"


def test_globs_match_the_virtual_filesystem():
    w = world({"/work/a.json": "{}", "/work/b.json": "{}", "/work/.hidden.json": "{}", "/work/c.txt": ""})
    assert bash(w, "echo *.json") == "a.json b.json\n"
    assert bash(w, "echo .*.json") == ".hidden.json\n"
    assert bash(w, "echo *.none") == "*.none\n"


def test_unsupported_and_missing_commands_are_counted():
    w = world()
    text, effect = w.call("bash", {"command": "python3 -c 'print(1)'"})
    assert "command not found" in text
    assert effect.unsupported == ("python3",)
    text, effect = w.call("bash", {"command": "ls --no-such-option"})
    assert "not supported" in text and effect.unsupported == ("ls --no-such-option",)
    text, effect = w.call("bash", {"command": "case x in x) echo;; esac"})
    assert effect.unsupported


def test_a_parse_error_is_bash_status_2():
    assert bash(world(), "echo 'unterminated").endswith("[exit code 2]")


# ---------------------------------------------------------------- coreutils


def test_text_filters():
    w = world({"/work/t": "b 2\na 10\nc 1\na 10\n"})
    assert bash(w, "sort t | uniq -c") == "      2 a 10\n      1 b 2\n      1 c 1\n"
    assert bash(w, "sort -k2 -n t | head -1") == "c 1\n"
    assert bash(w, "cut -d' ' -f1 t | sort -u | tr '\\n' ,") == "a,b,c,"
    assert bash(w, "grep -n -E '^a' t") == "2:a 10\n4:a 10\n"
    assert bash(w, "tail -n 1 t; head -c 3 t") == "a 10\nb 2"
    assert bash(w, "sed -n '2p' t; sed 's/a/A/g' t | head -2") == "a 10\nb 2\nA 10\n"


def test_sed_in_place_and_xargs_and_find():
    w = world({"/work/d/x.log": "", "/work/d/y.log": "", "/work/d/keep.txt": "v=1\n"})
    bash(w, "sed -i 's/v=1/v=2/' d/keep.txt")
    assert w.files["/work/d/keep.txt"] == "v=2\n"
    assert bash(w, "find d -name '*.log' | sort") == "d/x.log\nd/y.log\n"
    bash(w, "find d -name '*.log' | xargs rm")
    assert sorted(w.listdir("/work/d")) == ["keep.txt"]
    assert bash(w, "printf '%s-%03d\\n' a 7 b 8") == "a-007\nb-008\n"


def test_rm_refuses_the_root():
    w = world({"/work/f": ""})
    assert "dangerous to operate recursively on '/'" in bash(w, "rm -rf /")
    assert w.is_file("/work/f")


def test_awk():
    w = world({"/work/t": "alex 3\nsam 5\nalex 4\n"})
    assert bash(w, "awk '{print $2, $1}' t | head -1") == "3 alex\n"
    assert bash(w, "awk '$1 == \"alex\" {s += $2} END {print s}' t") == "7\n"
    assert bash(w, "awk -F, -v OFS=';' '{$1 = $1; print}' <<< 'a,b,c'") == "a;b;c\n"
    assert bash(w, "awk '{n[$1]++} END {for (k in n) print k, n[k]}' t | sort") == "alex 2\nsam 1\n"
    assert bash(w, "awk 'NR > 1 && /a/ {printf \"%s:%d\\n\", $1, NR}' t") == "sam:2\nalex:3\n"


def test_jq():
    doc = {"jobs": [{"id": "a", "owner": "alex", "n": 1}, {"id": "b", "owner": "sam", "n": 2}]}
    w = world({"/work/j.json": json.dumps(doc)})
    assert bash(w, "jq -r '.jobs[] | select(.owner == \"alex\") | .id' j.json") == "a\n"
    assert bash(w, "jq '[.jobs[].n] | add' j.json") == "3\n"
    assert bash(w, "jq -c '.jobs | map({(.id): .n}) | add' j.json") == '{"a":1,"b":2}\n'
    assert bash(w, "jq -r '.jobs[] | \"\\(.id)\\t\\(.owner)\"' j.json") == "a\talex\nb\tsam\n"
    bash(w, "jq '(.jobs[] | select(.id == \"b\") | .n) = 9' j.json > j2.json && mv j2.json j.json")
    assert json.loads(w.files["/work/j.json"])["jobs"][1]["n"] == 9
    assert bash(w, "jq -r --arg o sam '.jobs[] | select(.owner == $o) | .id' j.json") == "b\n"
    assert bash(w, "jq 'del(.jobs[0]) | .jobs | length' j.json") == "1\n"


# ---------------------------------------------------------------- the file tools


def test_file_tools():
    w = world({"/work/f.txt": "alpha\nbeta\nbeta\n"})
    assert w.call("read_file", {"path": "f.txt", "offset": 2, "limit": 1})[0] == "     2\tbeta"
    text, _ = w.call("edit_file", {"path": "f.txt", "old_string": "beta", "new_string": "B"})
    assert "occurs 2 times" in text
    text, effect = w.call("edit_file", {"path": "f.txt", "old_string": "beta", "new_string": "B", "replace_all": True})
    assert text == "Edited /work/f.txt" and effect.files_written == ("/work/f.txt",)
    w.call("write_file", {"path": "/work/new.txt", "content": "x"})
    assert w.files["/work/new.txt"] == "x"
    assert w.call("read_file", {"path": "missing"})[0].startswith("Error:")
    assert w.call("frobnicate", {})[0].startswith("Error: unknown tool")


def test_outputs_are_truncated_like_claude_code():
    w = world({"/work/big": "x" * 40000})
    text, _ = w.call("bash", {"command": "cat big"})
    assert len(text) < 30100 and "output truncated" in text


def test_step_effect_round_trips():
    effect = StepEffect(frozenset({"b", "a"}), frozenset({"c"}), frozenset({"b"}), True, True, ("python3",), ("/f",), ("/g",))
    assert effect.acted_on == {"a", "b", "c"}
    assert StepEffect.from_dict(json.loads(json.dumps(effect.to_dict()))) == effect


def test_runs_are_deterministic():
    script = "date; echo $RANDOM $$; ls -la /work"
    first, second = world({"/work/x": "1"}), world({"/work/x": "1"})
    assert bash(first, script) == bash(second, script)


@pytest.mark.parametrize("command", ["while true; do :; done", "f() { f; }; f", "yes | head -1"])
def test_runaway_commands_end(command):
    text = bash(world(), command)
    assert isinstance(text, str)

def test_exec_takes_the_shells_place():
    w = world({"/work/a.txt": "hello\n", "/work/run.sh": "#!/bin/sh\necho first\nexec cat a.txt\necho never\n"})
    assert bash(w, "sh run.sh; echo then") == "first\nhello\nthen\n"
    assert bash(w, "exec cat a.txt; echo never") == "hello\n"
    assert bash(w, "(exec false); echo $?") == "1\n"
    assert "exec: nope: not found" in bash(w, "exec nope")
    assert bash(w, "type exec") == "exec is a shell builtin\n"
    _, effect = w.call("bash", {"command": "exec > /work/log"})
    assert effect.unsupported == ("exec without a command",)


def test_a_shell_given_a_program_or_a_combined_c_option():
    w = world({"/work/a.txt": "hello\n"})
    assert "/usr/bin/cat: cannot execute binary file" in bash(w, "sh -x /bin/cat a.txt")
    assert "/usr/bin/cat: cannot execute binary file" in bash(w, "bash cat a.txt")  # not here, so along the PATH
    assert bash(w, "bash -lc 'cat a.txt'") == "hello\n"
    assert bash(w, "bash -o pipefail -c 'false | true; echo done'") == "done\n"


def test_compgen_lists_commands():
    w = world()
    names = bash(w, "compgen -c").split()
    assert {"cat", "cd", "while", "grep"} <= set(names)
    assert set(bash(w, "compgen -c whoa").split()) == {"whoami"}
    assert "exec" in bash(w, "compgen -b").split()


def test_find_takes_symbolic_permissions():
    w = world({"/work/bin/tool": "x", "/work/note": "x"})
    for mode in ("-u+x", "-a=x", "/u+x,g+x", "-111"):
        assert bash(w, f"find /work -type f -perm {mode}") == "/work/bin/tool\n"
    assert w.call("bash", {"command": "find /work -perm u-x"})[1].unsupported == ("find -perm u-x",)


def test_jq_strings_may_hold_programs_with_strings():
    w = world({"/work/j.json": json.dumps({"a": {"x/y": 1, "tags": ["p", "q"]}})})
    assert bash(w, r"""jq -r '"\(.a."x/y") \(.a.tags | join(", ")) \("in \("side")")"' j.json""") == "1 p, q in side\n"
    assert bash(w, r"""jq -r '"a \"quoted\" (\(.a["x/y"])) \\(no)"' j.json""") == 'a "quoted" (1) \\(no)\n'
    assert "jq: 1 compile error" in bash(w, r"""jq '"\(.a' j.json""")


@pytest.mark.parametrize("command", ['for k in "${keys[@]}"; do echo $k; done', 'if [ -n "${keys[0]}" ]; then echo x; fi',
                                     'while [ "${#keys[@]}" -gt 0 ]; do break; done'])
def test_what_a_loop_or_condition_cannot_expand_is_counted_not_a_crash(command):
    """One such loop stopped the main run (2026-12-09): the error escaped the tool call."""
    text, effect = world().call("bash", {"command": f"{command}; echo after"})
    assert "not supported in this environment" in text and text.startswith("after\n")  # the rest still runs
    assert effect.unsupported
