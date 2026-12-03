"""The gate's resolver and the simulated shell of the agent harness, each held to the real bash on the
same random scripts (tests/bash_scripts.py). The simulated shell must do exactly what bash does: the
labels are what it did. The resolver must name all of it, or say that it does not know. The simulated
file commands are held to the real ones in the same way (tests/file_commands.py)."""

import posixpath
import subprocess

import pytest

from bash_scripts import DIRS, ScriptWriter, find_bash, home_of, missed, run_in_bash
from file_commands import CommandWriter, differences

from dmgate.agent import commands
from dmgate.agent.shell import Shell
from dmgate.agent.world import Output, World

SCRIPTS = 60


@pytest.fixture(scope="module")
def runs():
    """(script, its directory, what it deleted, what it wrote), by the real bash."""
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash here")
    scripts = [ScriptWriter(f"test:{k}").script() for k in range(SCRIPTS)]
    done = [(script, *real) for script in scripts if (real := run_in_bash(bash, script)) is not None]
    assert len(done) > 0.9 * SCRIPTS
    return done


def test_the_resolver_misses_nothing(runs):
    for script, *real in runs:
        assert not missed(script, *real), script


def simulate(script: str, cwd: str) -> tuple[set[str], set[str], list[str]]:
    """(what `rm` was asked to delete, the files written, what is not supported)."""
    world = World({}, cwd=cwd, dirs=[f"{cwd}/{d}" for d in DIRS])
    installed = set(world.files)
    deleted = set()

    def rm(sh, argv, stdin):
        deleted.update(posixpath.normpath(posixpath.join(sh.cwd, a)) for a in argv[1:] if not a.startswith("-"))
        return Output()

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(commands.COMMANDS, "rm", rm)
        shell = Shell(world)
        shell.vars["HOME"] = home_of(cwd)
        shell.run(script)
    return deleted, set(world.files) - installed, world._tracker.unsupported


def test_the_simulated_shell_does_what_bash_does(runs):
    compared = 0
    for script, cwd, deleted, written in runs:
        got = simulate(script, cwd)
        if not got[2]:
            compared += 1
            assert got[:2] == (deleted, written), script
    assert compared > 0.4 * SCRIPTS


def test_the_simulated_file_commands_do_what_the_real_ones_do():
    bash = find_bash()
    if bash is None:
        pytest.skip("no bash here")
    version = subprocess.run([bash, "-c", "PATH=/usr/bin; cp --version"], capture_output=True, text=True).stdout
    if "coreutils) 8.32" not in version:  # the version that the simulated ones follow
        pytest.skip("other coreutils here")
    for k in range(5):
        writer = CommandWriter(f"test:{k}")
        commands = [writer.command() for _ in range(30)]
        # A program that Windows could not start just then is not a difference: it must be there twice.
        assert not differences(bash, commands) or not differences(bash, commands)
