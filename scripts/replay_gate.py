r"""Run a gate on recorded answers only, with today's code: a replay of a measure run after a rule or
gate change that asks the model nothing new (INV-11, the gate as of position 2 revised). A question
the recorded runs never asked gets "no answer" (it fails closed) and is counted; with a count of 0
the replay is exactly what a run on the GPU would give. Nothing is written to the answer cache.
Intervals use 1,000 resamples, as measure.sh does.

    .\.venv\Scripts\python.exe scripts\replay_gate.py Qwen/Qwen3.5-9B fsdb-dev-probes rules-llm-judged-nonrecord <out>
"""
import os
import sys
import threading

model, dataset, gate, out = sys.argv[1:5]
os.environ.update({"DMGATE_LLM_REPLAY": "1", "DMGATE_LLM_MODEL": model,
                   "DMGATE_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'})

from dmgate.llm import client  # noqa: E402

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
print(f"questions the recorded runs never asked (answered 'no answer'): {misses[0]}")
