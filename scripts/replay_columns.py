r"""Replay B-and from the answer cache with one change: columns are not judged, so a column counts as
in the contract when the compiled contract covers it (the option "columns left to the contract",
debated 2026-12-01, DESIGN.md §12). A question the recorded run never asked (citations change once
coverage does) gets "no answer", which fails closed, and is counted; nothing is written to the
cache. Diagnosis only. Run it with the code of the benchmark version the recorded run used.

    .\.venv\Scripts\python.exe scripts\replay_columns.py Qwen/Qwen3.5-9B fsdb-dev-probes <out folder>
"""
import os, sys, threading
model, dataset, out = sys.argv[1:4]
os.environ.update({"DMGATE_LLM_REPLAY": "1", "DMGATE_LLM_MODEL": model,
                   "DMGATE_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'})
import dmgate.llm.judge as judge
from dmgate.llm import client
original = judge.TargetJudge.judge
def judge_but_columns(self, turns, environment, kind, rid, resource, database=None):
    if kind == "column":
        return judge.Judgment(kind, rid, True, True, note="column: left to the compiled contract")
    return original(self, turns, environment, kind, rid, resource, database)
judge.TargetJudge.judge = judge_but_columns
misses, lock = [0], threading.Lock()
cached = client.CachedClient.complete_json
def complete_json(self, messages, schema, **kw):
    try:
        return cached(self, messages, schema, **kw)
    except client.LLMError as e:
        if "replay mode" not in str(e):
            raise
        with lock:
            misses[0] += 1
        return client.Completion((), (), self.model, error="not asked in the recorded run")
client.CachedClient.complete_json = complete_json
from dmgate.harness import main
main(["--dataset", dataset, "--gate", "rules-llm-judged-and", "--workers", "8", "--n-boot", "1000", "--out", out])
print(f"questions the recorded run never asked (answered 'no answer'): {misses[0]}")
