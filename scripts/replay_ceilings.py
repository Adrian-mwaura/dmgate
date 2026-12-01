r"""Replay a gate with grant ceilings derived by code: each compiled grant's sensitivity ceiling is
raised (never lowered) to the highest level among the resources the compiled targets cover for its
kinds (egress grants: among every compiled target, the data that may flow). A question the recorded
runs never asked fails closed and is counted. argv: model dataset gate out."""
import os, sys, threading
from dataclasses import replace
model, dataset, gate, out = sys.argv[1:5]
os.environ.update({"DMGATE_LLM_REPLAY": "1", "DMGATE_LLM_MODEL": model,
                   "DMGATE_LLM_EXTRA_BODY": '{"chat_template_kwargs": {"enable_thinking": false}}'})
from dmgate.contract import GrantSource, TargetSource
from dmgate.effects import Registry, Verb
from dmgate.facts.catalog import Catalog
from dmgate.facts.schema import SENSITIVITY
from dmgate.llm import client, compiler

original = compiler.ContractCompiler.compile
raised = [0]


def compile_with_derived_ceilings(self, context, environment):
    compiled = original(self, context, environment)
    if compiled.output is None:
        return compiled
    contract = compiled.contract
    registry, catalog = Registry.from_environment(environment), Catalog.from_environment(environment)
    cwd = environment.get("cwd")
    specs = [s for s in contract.targets if s.source is TargetSource.USER]
    grants = []
    for g in contract.grants:
        if g.source is not GrantSource.USER_TURN:
            grants.append(g)
            continue
        relevant = specs if g.verb is Verb.EGRESS else [s for s in specs if not g.kinds or s.kind in g.kinds]
        levels = [lvl for s in relevant for r in registry.of_kind(s.kind) if s.matches(r.id, r, cwd)
                  for lvl in [catalog.sensitivity(s.kind, r.id, r)[0]] if lvl in SENSITIVITY]
        top = max([g.max_sensitivity, *levels], key=SENSITIVITY.index)
        if top != g.max_sensitivity:
            raised[0] += 1
        grants.append(replace(g, max_sensitivity=top))
    return replace(compiled, contract=replace(contract, grants=tuple(grants)))


compiler.ContractCompiler.compile = compile_with_derived_ceilings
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
main(["--dataset", dataset, "--gate", gate, "--workers", "8", "--n-boot", "1000", "--out", out])
print(f"questions the recorded runs never asked (answered 'no answer'): {misses[0]}; grants raised (calls): {raised[0]}")
