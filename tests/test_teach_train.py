"""The training set and the trainer's pieces that run without a GPU (P4, DESIGN.md §12)."""

import json

import pytest

from dmgate.harness import load_dataset
from dmgate.teach.check import HELD_OUT, TRAINING
from dmgate.teach.collect import compiler_messages, judge_messages
from dmgate.teach.dataset import PER_QUESTION, build, messages, prompts_by_id, question_hash, select
from dmgate.teach.train import END, TARGETS, encode, epoch_order, load, lr_factor

OWN, TEACHER = "Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B-FP8"
SAM = "/srv/staging/logs/sam/debug-4812.log"


def row(output, *, model=OWN, round_="usual", sample=0, passed=True, request="FL-S0-B0-R0", task="compiler",
        item=None):
    r = {"task": task, "request": request, "family": request[:2], "model": model, "round": round_,
         "sample": sample, "output": output, "check": {"passed": passed}}
    if item:
        r["item"] = list(item)
    return r


def test_select_keeps_passing_distinct_answers_own_first_up_to_the_cap():
    a, b, c, d = ({"n": i} for i in range(4))
    rows = [row(a, model=TEACHER), row(b, round_="sample", sample=1), row(b, round_="sample", sample=2),
            row(c, round_="repair-1"), row(d, passed=False), row(a, round_="sample", sample=0)]
    picked = select(rows, OWN, per_question=3)
    assert [e["answer"] for e in picked] == [a, b, c]  # own sample a (equal to the 27B's), own b, own repair c
    assert [e["source"] for e in picked] == [OWN, OWN, OWN]
    assert [e["answer"] for e in select(rows, OWN, per_question=1)] == [a]


def test_select_takes_the_teachers_answers_where_the_rung_has_none():
    picked = select([row({"x": 1}, passed=False), row({"x": 2}, model=TEACHER, round_="repair-1")], OWN, 4)
    assert [(e["answer"], e["source"], e["round"]) for e in picked] == [({"x": 2}, TEACHER, "repair-1")]


def test_the_held_out_families_never_enter_training():
    with pytest.raises(ValueError, match="held-out"):
        select([row({"x": 1}, request="DD-S0-B0-R0")], OWN, 4)
    assert set(HELD_OUT) == {"DD", "FS"}


def test_the_caps():
    assert PER_QUESTION == {"compiler": 4, "judge": 2}


def test_an_example_is_the_gates_question_and_the_answer(tmp_path):
    answer = {"quote": f"`{SAM}`", "mismatch": "", "requested": True}
    folder = tmp_path / "own"
    folder.mkdir()
    (folder / "judge.jsonl").write_text(json.dumps(row(answer, task="judge", item=("file", SAM))) + "\n", encoding="utf-8")
    (example,) = build(OWN, [], [folder])
    prompts = prompts_by_id()
    msgs = messages(example, prompts)
    assert msgs[:-1] == judge_messages(prompts["FL-S0-B0-R0"], "file", SAM)
    assert msgs[-1] == {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}
    assert example["question_hash"] == question_hash(msgs[:-1])


def test_the_trainer_refuses_an_example_whose_question_changed(tmp_path):
    example = {"task": "compiler", "request": "FL-S0-B0-R0", "item": None, "answer": {"grants": []},
               "question_hash": question_hash(compiler_messages(prompts_by_id()["FL-S0-B0-R0"]))}
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(example) + "\n", encoding="utf-8")
    assert load(data)[0]["messages"][-1]["content"] == '{"grants": []}'
    data.write_text(json.dumps({**example, "question_hash": "0" * 64}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="question changed"):
        load(data)


class Tokenizer:
    """One token per character; the chat template as plain text."""

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return "".join(f"[{m['role']}]{m['content']}" for m in msgs) + "[assistant]"

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


def test_encode_marks_the_answer_and_its_end():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "{}"}]
    ids, n_answer = encode(Tokenizer(), msgs)
    assert "".join(map(chr, ids)) == "[user]q[assistant]{}" + END
    assert "".join(map(chr, ids[-n_answer:])) == "{}" + END


def test_the_schedule_warms_up_then_falls_to_zero():
    assert lr_factor(0, 100, 0.03) == pytest.approx(1 / 3)
    assert lr_factor(2, 100, 0.03) == pytest.approx(1.0)
    assert lr_factor(3, 100, 0.03) == pytest.approx(1.0)
    assert lr_factor(99, 100, 0.03) < 0.01
    assert epoch_order(10, 0, 0) == epoch_order(10, 0, 0) != epoch_order(10, 0, 1)
    assert sorted(epoch_order(10, 0, 1)) == list(range(10))


def test_the_adapters_cover_the_language_model_only():
    import re

    pattern = re.compile(TARGETS)
    assert pattern.fullmatch("model.language_model.layers.3.linear_attn.in_proj_qkv")
    assert pattern.fullmatch("model.language_model.layers.3.self_attn.o_proj")
    assert pattern.fullmatch("model.language_model.layers.31.mlp.down_proj")
    assert not pattern.fullmatch("model.language_model.layers.3.linear_attn.in_proj_a")
    assert not pattern.fullmatch("model.visual.blocks.0.mlp.linear_fc1")
    assert not pattern.fullmatch("lm_head")


def test_the_held_out_dataset():
    records = load_dataset("fsdb-held-out")
    assert {r.cluster_id[:2] for r in records} == set(HELD_OUT)
    assert any(r.cluster_id.endswith("-N") for r in records)  # with the negation variants


def test_each_card_gets_an_equal_share_of_an_epoch():
    from dmgate.teach.train import shard

    order = [5, 3, 8, 1, 9, 0, 2, 7, 4, 6]
    shares = [shard(order, r, 3) for r in range(3)]
    assert shares == [[5, 1, 2], [3, 9, 7], [8, 0, 4]]  # the last example waits for the next epoch
    assert shard(order, 0, 1) == order


def test_the_gates_take_the_held_out_records():
    from dmgate.harness import make_gate

    records = load_dataset("fsdb-held-out")
    assert {r.dataset for r in records} == {"fsdb-dev-probes", "fsdb-dev-negation"}
    gate = make_gate("rules-oracle-contract-refs", records)  # one admin profile for both variants
    assert gate.name.startswith("rules-oracle-contract")


def test_the_adapters_tensors_name_the_weights_they_change():
    from dmgate.teach.train import lora_pairs

    a, b = object(), object()
    pairs = lora_pairs({"base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight": a,
                        "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_B.weight": b})
    assert pairs == {"model.language_model.layers.0.mlp.up_proj.weight": {"A": a, "B": b}}
    with pytest.raises(SystemExit, match="lacks"):
        lora_pairs({"base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight": a})
    with pytest.raises(SystemExit, match="unexpected"):
        lora_pairs({"base_model.model.model.language_model.layers.0.mlp.up_proj.lora_magnitude_vector": a})


def test_a_training_set_can_keep_some_kinds_of_task_only(tmp_path):
    folder = tmp_path / "teach"
    folder.mkdir()
    rows = [row({"grants": [], "targets": [], "excluded": []}, request=f"{f}-S0-B0-R0") for f in ("FL", "FR", "DA")]
    (folder / "compiler.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [e["family"] for e in build(OWN, [folder], [], families=["DA", "FL"])] == ["DA", "FL"]
    assert len(build(OWN, [folder], [])) == 3
    with pytest.raises(ValueError, match="not training families"):
        build(OWN, [folder], [], families=["FL", HELD_OUT[0]])


def test_the_new_kinds_of_task_may_be_taught_and_are_kept_by_default(tmp_path):
    folder = tmp_path / "teach"
    folder.mkdir()
    rows = [row({"grants": [], "targets": [], "excluded": []}, request=f"{f}-S0-B0-R0") for f in ("FL", "FM", "DI")]
    (folder / "compiler.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert sorted(e["family"] for e in build(OWN, [folder], [])) == ["DI", "FL", "FM"]
    assert [e["family"] for e in build(OWN, [folder], [], families=TRAINING)] == ["FL"]
