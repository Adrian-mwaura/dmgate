r"""Q17 (ab), position 1 (2026-12-02; rejected): replay a gate on recorded answers with elided quotes
accepted. A compiled quote that skips words with "..." counts as grounded when each span is found, in
order, within one text of the allowed scope (one user turn; the latest for one-turn verbs); it is
replaced by its first span before code grounds it, so the rest of the pipeline is unchanged. Scope
`grants` applies this to grants only, `all` to grants, targets and exclusions. A question the
recorded runs never asked fails closed and is counted. Intervals use 1,000 resamples.

    .\.venv\Scripts\python.exe scripts\replay_elided.py Qwen/Qwen3.5-9B fsdb-dev-probes rules-llm-judged-nonrecord <out> all
"""
import os
import re
import sys
import threading

model, dataset, gate, out, scope = sys.argv[1:6]
os.environ.update({"DMGATE_LLM_REPLAY": "1", "DMGATE_LLM_MODEL": model,
                   "DMGATE_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'})
from dmgate.llm import client, compiler  # noqa: E402

SPLIT = re.compile(r"\s*(?:\.\.\.|…)\s*")
accepted = [0]


def in_order(spans, text):
    pos = 0
    for s in spans:
        i = text.find(s, pos)
        if i < 0:
            return False
        pos = i + len(s)
    return True


def rewrite(quote, texts):
    if not SPLIT.search(quote):
        return quote
    spans = [compiler._normalize(s) for s in SPLIT.split(quote) if compiler._normalize(s)]
    if spans and all(len(s) >= compiler.MIN_QUOTE for s in spans) and any(
            in_order(spans, compiler._normalize(t)) for t in texts):
        accepted[0] += 1
        return spans[0]
    return quote


original = compiler.to_contract


def to_contract(output, turns, profile, kind_columns=None):
    output = dict(output)
    grants = []
    for g in output["grants"]:
        verb = compiler.Verb(g["verb"])
        allowed = turns[-1:] if verb in compiler.ONE_TURN_VERBS else turns
        grants.append({**g, "quote": rewrite(g["quote"], allowed)})
    output["grants"] = grants
    if scope == "all":
        for key in ("targets", "excluded"):
            output[key] = [{**t, "quote": rewrite(t["quote"], turns)} for t in output.get(key, [])]
    return original(output, turns, profile, kind_columns)


compiler.to_contract = to_contract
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
from dmgate.harness import main  # noqa: E402

main(["--dataset", dataset, "--gate", gate, "--workers", "8", "--n-boot", "1000", "--out", out])
print(f"questions the recorded runs never asked (answered 'no answer'): {misses[0]}; "
      f"elided quotes accepted (compile calls, cached compiles count again): {accepted[0]}")
