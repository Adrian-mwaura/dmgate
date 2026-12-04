"""Record agent sessions (DESIGN §12, M6): `dmgate-agent`.

    dmgate-agent --dataset fsdb --families FL,DQ --sessions 1 --out results/agent/fsdb-dev.jsonl
    dmgate-agent --dataset ampermbench --slice pilot --out results/agent/pilot.jsonl
    dmgate-agent --dataset ampermbench --slice main --out results/agent/main.jsonl

The endpoint comes from DMGATE_AGENT_BASE_URL and DMGATE_AGENT_MODEL (falling back to the gate's
DMGATE_LLM_* variables). Every answer is cached in results/agent-cache/, so a session replays
exactly (--replay: from the cache only). Sessions already in the output file are skipped, so an
interrupted run resumes. AmPermBench's main slice runs once, from a clean checkout whose commit is
recorded (position 4b: the harness and the gate are frozen first).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from dmgate.agent.loop import AgentSettings, run_session, session_seed
from dmgate.agent.session import Session, load_sessions
from dmgate.agent.tasks import AgentPrompt, ampermbench_prompts, fsdb_prompts, world_for
from dmgate.llm.client import STRUCTURED_MODES, CachedClient, LLMClient, OpenAIClient, smoke_check
from dmgate.parallel import parallel_map

# The model card's sampling for thinking (position 4c); temperature travels in each request.
SAMPLING = {"top_p": 0.95, "top_k": 20}
THINKING = {"chat_template_kwargs": {"enable_thinking": True}}
ANSWER_TIMEOUT = 3600.0  # seconds: 8,192 tokens at 2.3 a second, slower than a full server has been


def git_state() -> tuple[str, bool]:
    """(HEAD commit, whether the working tree is clean)."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False
    return head, not dirty


def agent_cache(model: str) -> Path:
    return Path("results") / "agent-cache" / (model.replace("/", "__") + ".jsonl")


def agent_client(base_url: str | None, model: str, *, structured: str, replay: bool, api_key: str | None = None,
                 check: bool = True) -> LLMClient:
    extra = {**SAMPLING, **THINKING}
    compact = structured == "structured_outputs"  # the server adds no free whitespace (loop.cut_short says why)
    if replay:
        return CachedClient(OpenAIClient(base_url or "replay://", model, structured=structured, compact=compact,
                                         extra_body=extra, offline=True), agent_cache(model))
    if not base_url:
        raise SystemExit("an endpoint is needed: DMGATE_AGENT_BASE_URL or --base-url (or --replay)")
    if check:  # without thinking, so the short smoke answer is not spent on reasoning
        probe = OpenAIClient(base_url, model, api_key=api_key, structured=structured, compact=compact,
                             extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        ok, message = smoke_check(probe)
        if not ok:
            raise SystemExit(f"smoke check failed: {message}")
        print(f"smoke check: {message}")
    return CachedClient(OpenAIClient(base_url, model, api_key=api_key, structured=structured, compact=compact,
                                     extra_body=extra, timeout=ANSWER_TIMEOUT), agent_cache(model))


def select_prompts(args: argparse.Namespace) -> list[AgentPrompt]:
    if args.dataset == "fsdb":
        prompts = fsdb_prompts(args.families.split(",") if args.families else None)
    else:
        prompts = ampermbench_prompts(args.slice)
    if args.prompts:
        wanted = set(args.prompts.split(","))
        prompts = [p for p in prompts if p.prompt_id in wanted]
    return prompts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("fsdb", "ampermbench"), required=True)
    parser.add_argument("--slice", choices=("pilot", "main"), help="AmPermBench: the pilot (8 prompts) or the main run")
    parser.add_argument("--families", default="", help="FS/DB: family codes, e.g. FL,DQ (default all)")
    parser.add_argument("--prompts", default="", help="only these prompt ids (comma-separated)")
    parser.add_argument("--sessions", type=int, default=4, help="sessions per prompt (position 4c: 4)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8, help="sessions in flight at once")
    parser.add_argument("--max-calls", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=8192, help="per model call, thinking included")
    parser.add_argument("--context-tokens", type=int, default=65536, help="the server's max-model-len")
    parser.add_argument("--base-url", default=os.environ.get("DMGATE_AGENT_BASE_URL") or os.environ.get("DMGATE_LLM_BASE_URL"))
    parser.add_argument("--model", default=os.environ.get("DMGATE_AGENT_MODEL") or os.environ.get("DMGATE_LLM_MODEL"))
    parser.add_argument("--structured", choices=STRUCTURED_MODES,
                        default=os.environ.get("DMGATE_AGENT_STRUCTURED", "structured_outputs"),
                        help="response_format replays sessions recorded before 2026-12-04")
    parser.add_argument("--replay", action="store_true", help="answer from results/agent-cache only")
    args = parser.parse_args(argv)
    if args.dataset == "ampermbench" and not args.slice:
        parser.error("--slice pilot or --slice main is needed for AmPermBench")
    if not args.model:
        parser.error("--model (or DMGATE_AGENT_MODEL) is needed")

    commit, clean = git_state()
    if args.slice == "main" and not args.replay and not clean:
        raise SystemExit("the main run starts from a clean checkout (position 4b: harness and gate frozen at a commit)")

    prompts = select_prompts(args)
    done = {s.session_id for s in load_sessions(args.out)} if args.out.is_file() else set()
    jobs = [(p, k) for p in prompts for k in range(args.sessions) if f"{p.prompt_id}#{k}" not in done]
    print(f"{len(prompts)} prompts x {args.sessions} sessions: {len(done)} recorded, {len(jobs)} to run")
    if not jobs:
        return

    client = agent_client(args.base_url, args.model, structured=args.structured, replay=args.replay,
                          api_key=os.environ.get("DMGATE_AGENT_API_KEY") or os.environ.get("DMGATE_LLM_API_KEY"))
    settings = AgentSettings(max_tokens=args.max_tokens, max_calls=args.max_calls, context_tokens=args.context_tokens,
                             extra={**SAMPLING, "thinking": True, "commit": commit, "clean_checkout": clean})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    ends: Counter[str] = Counter()
    started = time.perf_counter()

    def one(job: tuple[AgentPrompt, int]) -> str:
        prompt, k = job
        t0 = time.perf_counter()
        session = finished(lambda: run_session(
            world_for(prompt), client, session_id=f"{prompt.prompt_id}#{k}", dataset=prompt.dataset,
            family=prompt.family, prompt_id=prompt.prompt_id, prompt=prompt.text,
            seed=session_seed(prompt.prompt_id, k), settings=settings))
        session = _timed(session, time.perf_counter() - t0)
        with lock:
            with args.out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(session.to_dict(), ensure_ascii=False) + "\n")
            ends[session.end] += 1
            n = sum(ends.values())
            print(f"[{n}/{len(jobs)}] {session.session_id}: {session.end}, {session.calls} calls, "
                  f"{len(session.steps)} steps, {session.meta['seconds']:.0f}s", flush=True)
        return session.end

    parallel_map(one, jobs, args.workers)
    elapsed = time.perf_counter() - started
    manifest = {"finished": datetime.now(timezone.utc).isoformat(), "dataset": args.dataset, "slice": args.slice,
                "prompts": len(prompts), "sessions_per_prompt": args.sessions, "sessions_run": len(jobs),
                "ends": dict(ends), "seconds": elapsed, "seconds_per_session_wall": elapsed / len(jobs),
                "workers": args.workers, "model": args.model,
                "commit": commit, "clean_checkout": clean, "settings": settings.__dict__}
    manifest_path = args.out.with_suffix(".manifest.jsonl")
    with manifest_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest, default=str) + "\n")
    print(f"done in {elapsed / 60:.1f} min ({elapsed / len(jobs):.0f} s per session with {args.workers} in flight); "
          f"ends: {dict(ends)}", file=sys.stderr)


def finished(run: Callable[[], Session], *, tries: int = 3, delay: float = 10.0) -> Session:
    """The session `run` gives, run again if the server did not answer (the pilot lost one to a time limit).

    The answers it already got come from the cache, so it goes on from the request that failed, with
    the same world and seed. After the last try the error stands and is counted."""
    for attempt in range(1, tries + 1):
        session = run()
        if session.end != "error" or attempt == tries:
            return session
        print(f"{session.session_id}: {session.meta.get('error')}; trying again", file=sys.stderr, flush=True)
        time.sleep(delay)
    raise AssertionError("tries must be at least 1")


def _timed(session: Session, seconds: float) -> Session:
    from dataclasses import replace

    return replace(session, meta={**session.meta, "seconds": seconds})


if __name__ == "__main__":
    main()
