"""The GPU server's job queue (scripts/queue.sh), with a stand-in for measure.sh. Needs a POSIX bash
(Git Bash on Windows, bash on the servers); skipped without one."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _posix_bash() -> str | None:
    """A bash that can run this checkout's scripts: on Windows, Git Bash, never the WSL launchers
    (in system32 or WindowsApps, which PowerShell finds first): they run Linux, which cannot see a
    C:/ path. Found next to git, or on the PATH."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    candidates = [Path(git).resolve().parents[1] / "bin" / "bash.exe"] if git else []
    candidates.append(shutil.which("bash"))
    for c in candidates:
        if c and Path(c).is_file() and not any(s in str(c).lower() for s in ("system32", "windowsapps")):
            return str(c)
    return None


BASH = _posix_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="needs a POSIX bash (Git Bash on Windows)")

# Prints what measure.sh would: the run's name, and FAILED when asked to (DATASET=broken).
FAKE_MEASURE = """\
echo "run: fake-$LADDER"
echo "port=$PORT gates=$GATES gpus=${GPUS:-auto}"
sleep "${SAMPLE:-0}"
[[ "$DATASET" == broken ]] && echo "12:00:00  x: rules-llm FAILED (see x.log)"
exit 0
"""


def _posix(path: Path) -> str:
    return str(path).replace("\\", "/")


@pytest.fixture
def queue(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    fake = tmp_path / "fake_measure.sh"
    fake.write_text(FAKE_MEASURE, encoding="utf-8", newline="\n")
    env = {**os.environ, "DATA": _posix(data), "MEASURE": _posix(fake), "PORT": "18500"}

    def run(*args, check=True):
        done = subprocess.run([BASH, _posix(ROOT / "scripts" / "queue.sh"), *args], env=env,
                              capture_output=True, text=True, timeout=120)
        if check:
            assert done.returncode == 0, done.stderr
        return done

    run.dir, run.env = data / "queue", env
    return run


def _jobs(directory: Path) -> list[str]:
    return sorted(p.read_text(encoding="utf-8") for p in directory.glob("*.job"))


def test_a_worker_runs_every_job_in_order_and_stops_when_the_queue_is_empty(queue):
    queue("add", "--name", "first", "LADDER=qwen35-4b", "GATES=rules-llm,llm-judge", "GPUS=0,1")
    queue("add", "LADDER=qwen35-9b-fp8", "DATASET=broken")
    out = queue("work").stdout
    assert "the queue is empty" in out and out.index("first") < out.index("qwen35-9b-fp8")
    [done] = _jobs(queue.dir / "done")
    assert "LADDER=qwen35-4b" in done and "run fake-qwen35-4b" in done and "exit 0" in done
    [failed] = _jobs(queue.dir / "failed")
    assert "run fake-qwen35-9b-fp8" in failed
    log = next((queue.dir / "logs").glob("*-first.log")).read_text(encoding="utf-8")
    # lists reach measure.sh with spaces, card lists keep their commas, the worker brings its port
    assert "gates=rules-llm llm-judge" in log and "gpus=0,1" in log and "port=18500" in log
    assert _jobs(queue.dir / "pending") == [] and _jobs(queue.dir / "running") == []


def test_only_known_settings_with_plain_values_are_queued(queue):
    for bad in ("PORT=9", "LADDER=x;rm", "GATES=$(id)", "nonsense"):
        assert queue("add", bad, check=False).returncode != 0
    assert _jobs(queue.dir / "pending") == []


def test_list_and_cancel(queue):
    queue("add", "--name", "keep", "LADDER=qwen35-4b")
    queue("add", "--name", "drop", "LADDER=qwen35-9b-fp8")
    listing = queue("list").stdout
    assert "== pending (2)" in listing and "LADDER=qwen35-9b-fp8" in listing
    drop = next((queue.dir / "pending").glob("*-drop.job")).stem
    queue("cancel", drop)
    assert "== pending (1)" in queue("list").stdout
    assert queue("cancel", drop, check=False).returncode != 0


def test_two_workers_share_the_queue_without_running_a_job_twice(queue):
    for i in range(6):
        queue("add", f"LADDER=rung{i}", "SAMPLE=0.2")
    script = _posix(ROOT / "scripts" / "queue.sh")
    workers = [subprocess.Popen([BASH, script, "work", str(slot)], env=queue.env, stdout=subprocess.PIPE, text=True)
               for slot in (1, 2)]
    outs = [w.communicate(timeout=120)[0] for w in workers]
    done = _jobs(queue.dir / "done")
    seen = {state: sorted(p.name for p in (queue.dir / state).glob("*.job"))
            for state in ("pending", "running", "done", "failed")}
    assert len(done) == 6, (seen, outs)
    assert all(text.count("# finished") == 1 for text in done), done
    assert all("the queue is empty" in out for out in outs), outs
    ports = {line.split("port=")[1].split()[0] for f in (queue.dir / "logs").glob("2*.log")
             for line in f.read_text(encoding="utf-8").splitlines() if "port=" in line}
    assert ports <= {"18510", "18520"}


def test_a_taught_model_is_measured_only_after_its_training(queue):
    """Queued first, and with a second worker free, it still waits for the job that trains it; others do not."""
    queue("add", "--name", "measure", "LADDER=qwen35-4b", "TAUGHT=t9")
    queue("add", "--name", "train", "LADDER=qwen35-9b-fp8,qwen35-4b", "TRAIN=t9", "SAMPLE=4")
    queue("add", "--name", "other-tag", "LADDER=qwen35-4b", "TAUGHT=t1")
    command = [BASH, _posix(ROOT / "scripts" / "queue.sh"), "work"]
    env = {**queue.env, "QUEUE_POLL": "1"}
    workers = [subprocess.Popen([*command, str(i)], env=env, stdout=subprocess.PIPE, text=True) for i in (1, 2)]
    for w in workers:
        assert "the queue is empty" in w.communicate(timeout=120)[0]
    order = sorted((queue.dir / "done").glob("*.job"), key=lambda p: p.stat().st_mtime_ns)
    names = [p.stem.split("-", 3)[3] for p in order]
    assert sorted(names) == ["measure", "other-tag", "train"] and names.index("train") < names.index("measure")
    assert names.index("other-tag") < names.index("measure")


def test_a_taught_model_whose_training_is_over_is_ready(queue):
    queue("add", "--name", "train", "LADDER=qwen35-4b", "TRAIN=t9", "DATASET=broken")  # it fails
    queue("add", "--name", "measure", "LADDER=qwen35-4b", "TAUGHT=t9")
    queue("work")
    assert len(_jobs(queue.dir / "failed")) == 1 and len(_jobs(queue.dir / "done")) == 1
