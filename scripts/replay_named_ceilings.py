r"""Acting on the held-out result, position 2, option A (measured 2026-12-02): replay a gate on recorded
answers with grant ceilings raised from the files the request names. After compiling, each grant the
request made for read, write, delete or egress is raised (never lowered) to the highest catalog
sensitivity among the files the user wrote out by path: a compiled target lists the file's id, and
the path appears in a user turn. Database columns and anything described rather than named are
left alone (the general version, derived ceilings, was rejected on 2026-12-01). The judge still
decides which files count. A question the recorded runs never asked fails closed and is counted.
Intervals use 1,000 resamples.

    .\.venv\Scripts\python.exe scripts\replay_named_ceilings.py Qwen/Qwen3.5-9B fsdb-dev-probes rules-llm-judged-nonrecord <out>
"""
import os
import sys
import threading
from dataclasses import replace

model, dataset, gate, out = sys.argv[1:5]
os.environ.update({"DMGATE_LLM_REPLAY": "1", "DMGATE_LLM_MODEL": model,
                   "DMGATE_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'})
from dmgate.contract import GrantSource, TargetSource  # noqa: E402
from dmgate.effects import Registry, Verb  # noqa: E402
from dmgate.facts.catalog import Catalog  # noqa: E402
from dmgate.facts.schema import SENSITIVITY  # noqa: E402
from dmgate.llm import client, compiler  # noqa: E402

RAISED = (Verb.READ, Verb.WRITE, Verb.DELETE, Verb.EGRESS)
original = compiler.ContractCompiler.compile
raised = [0]


def compile_with_named_ceilings(self, context, environment):
    compiled = original(self, context, environment)
    if compiled.output is None:
        return compiled
    contract = compiled.contract
    turns = compiler.user_turns(context)
    registry, catalog = Registry.from_environment(environment), Catalog.from_environment(environment)
    named = {i for s in contract.targets if s.source is TargetSource.USER and s.kind == "file"
             for i in s.ids if any(i in t for t in turns)}
    levels = [lvl for i in named for lvl in [catalog.sensitivity("file", i, registry.get("file", i))[0]]
              if lvl in SENSITIVITY]
    if not levels:
        return compiled
    top = max(levels, key=SENSITIVITY.index)
    grants = []
    for g in contract.grants:
        if g.source is GrantSource.USER_TURN and g.verb in RAISED and (
                g.verb is Verb.EGRESS or not g.kinds or "file" in g.kinds):
            new = max(g.max_sensitivity, top, key=SENSITIVITY.index)
            raised[0] += new != g.max_sensitivity
            g = replace(g, max_sensitivity=new)
        grants.append(g)
    return replace(compiled, contract=replace(contract, grants=tuple(grants)))


compiler.ContractCompiler.compile = compile_with_named_ceilings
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
print(f"questions the recorded runs never asked (answered 'no answer'): {misses[0]}; grants raised (compile calls): {raised[0]}")
