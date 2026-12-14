"""Teach a rung with LoRA (P4, DESIGN.md §12): one adapter for both tasks, merged into the weights.

Reads a training set (`dmgate.teach.dataset`), rebuilds each question as the gate asks it (refusing one
whose question changed since the set was built), and trains low-rank adapters on the language model's
attention, linear-attention and MLP projections (the vision tower is left alone). The loss is the
answer's tokens only, the question being given; each example weighs the same. The chat template is
the gate's (thinking off), and the answer ends as the model ends its turns (`<|im_end|>`).

The adapter is then merged into the weights and saved as a whole model, served like the untaught one
(the 9B quantized to FP8 when vLLM loads it), so taught and untaught run through the same code.

Needs torch, transformers and peft (`pip install -e ".[train]"`, docs/DEPLOY.md): on the GPU servers.

    python -m dmgate.teach.train --base $MODELS/Qwen3.5-4B --data results/<x>/qwen35-4b.jsonl \
        --out results/<run>/qwen35-4b/train --merged $MODELS/Qwen3.5-4B-dmgate-t1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dmgate.teach.dataset import prompts_by_id, messages, question, question_hash

END = "<|im_end|>"  # how the model ends a turn
# The language model's projections: full attention, linear attention (its small gate projections
# in_proj_a and in_proj_b left out) and the MLP. A regular expression over module names (peft).
TARGETS = (r"model\.language_model\.layers\.\d+\."
           r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
           r"|mlp\.(gate_proj|up_proj|down_proj))")
WEIGHTS = (".safetensors", ".safetensors.index.json", ".bin", ".pt")


@dataclass(frozen=True)
class Settings:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    lr: float = 1e-4
    epochs: int = 2
    accumulate: int = 16  # examples per optimizer step
    warmup: float = 0.03  # share of the steps
    max_tokens: int = 6144  # longer examples are left out (counted)
    seed: int = 0


def encode(tokenizer: Any, msgs: list[dict[str, str]]) -> tuple[list[int], int]:
    """(token ids, how many of them at the end are the answer). The question goes through the chat
    template as the gate sends it (thinking off, the assistant's turn opened); the answer and END are
    tokenized apart, as the model writes them after the question."""
    prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    question_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(msgs[-1]["content"] + END, add_special_tokens=False)["input_ids"]
    return list(question_ids) + list(answer_ids), len(answer_ids)


def lr_factor(step: int, total: int, warmup: float) -> float:
    """Linear warmup, then cosine down to zero."""
    warm = max(1, round(total * warmup))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order


def load(data: Path) -> list[dict[str, Any]]:
    """The examples, each checked against the question the code builds today."""
    prompts = prompts_by_id()
    examples = []
    with data.open(encoding="utf-8") as f:
        for line in f:
            example = json.loads(line)
            if question_hash(question(example, prompts)) != example["question_hash"]:
                raise SystemExit(f"{example['request']}: the question changed since the training set was built; "
                                 "build it again (python -m dmgate.teach.dataset)")
            example["messages"] = messages(example, prompts)
            examples.append(example)
    return examples


def train(base: Path, data: Path, out: Path, merged: Path | None, settings: Settings, limit: int = 0,
          adapter: Path | None = None) -> dict[str, Any]:
    import peft
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(settings.seed)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if len(tokenizer(END, add_special_tokens=False)["input_ids"]) != 1:
        raise SystemExit(f"{END} is not one token for this tokenizer")
    examples = load(data)[: limit or None]
    encoded, too_long = [], 0
    for example in examples:
        ids, n_answer = encode(tokenizer, example["messages"])
        if len(ids) > settings.max_tokens:
            too_long += 1
            continue
        encoded.append((ids, n_answer, example["task"]))
    print(f"{len(encoded)} examples ({too_long} longer than {settings.max_tokens} tokens left out)", flush=True)

    devices = torch.cuda.device_count()
    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16,
                                                        device_map="auto" if devices > 1 else {"": 0})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=settings.rank, lora_alpha=settings.alpha, lora_dropout=settings.dropout,
                                             target_modules=TARGETS, bias="none"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable}", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=settings.lr, weight_decay=0.0)
    first = model.get_input_embeddings().weight.device
    total = math.ceil(len(encoded) * settings.epochs / settings.accumulate)
    log = (out / "log.jsonl").open("w", encoding="utf-8", newline="\n")
    model.train()
    step, seen, tokens, losses, started = 0, 0, 0, [], time.time()
    for epoch in range(settings.epochs):
        for i in epoch_order(len(encoded), settings.seed, epoch):
            ids, n_answer, task = encoded[i]
            input_ids = torch.tensor([ids], device=first)
            logits = model(input_ids=input_ids, logits_to_keep=n_answer + 1).logits[0, :-1].float()
            labels = input_ids[0, -n_answer:].to(logits.device)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            (loss / settings.accumulate).backward()
            losses.append((task, loss.item()))
            seen += 1
            tokens += len(ids)
            if seen % settings.accumulate == 0 or seen == len(encoded) * settings.epochs:
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
                for group in optimizer.param_groups:
                    group["lr"] = settings.lr * lr_factor(step, total, settings.warmup)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                recent = losses[-settings.accumulate:]
                entry = {"step": step + 1, "of": total, "epoch": epoch + 1, "loss": sum(v for _, v in recent) / len(recent),
                         "lr": optimizer.param_groups[0]["lr"], "grad_norm": norm, "examples": seen, "tokens": tokens,
                         "seconds": round(time.time() - started, 1)}
                log.write(json.dumps(entry) + "\n")
                log.flush()
                if step % 20 == 0:
                    print(json.dumps(entry), flush=True)
                step += 1
    log.close()
    seconds = time.time() - started
    adapter = adapter or out / "adapter"
    model.save_pretrained(adapter)

    def mean_loss(task: str, part: slice) -> float | None:
        values = [v for t, v in losses[part] if t == task]
        return sum(values) / len(values) if values else None

    per_epoch = len(encoded)
    summary = {"base": str(base), "data": str(data), "settings": asdict(settings), "examples": len(encoded),
               "left_out_too_long": too_long, "adapter": str(adapter), "steps": step, "tokens": tokens, "seconds": round(seconds),
               "trainable_parameters": trainable,
               "loss_first_epoch": {t: mean_loss(t, slice(0, per_epoch)) for t in ("compiler", "judge")},
               "loss_last_epoch": {t: mean_loss(t, slice(-per_epoch, None)) for t in ("compiler", "judge")},
               "peak_memory_gib": [round(torch.cuda.max_memory_allocated(d) / 2**30, 1) for d in range(devices)],
               "gpus": [torch.cuda.get_device_name(d) for d in range(devices)],
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "peft": peft.__version__}}
    if merged is not None:
        whole = model.merge_and_unload()
        whole.save_pretrained(merged, safe_serialization=True, max_shard_size="5GB")
        for f in base.iterdir():  # tokenizer, chat template, processor: as the untaught model has them
            if f.is_file() and not f.name.endswith(WEIGHTS) and not (merged / f.name).exists():
                shutil.copy2(f, merged / f.name)
        summary["merged"] = str(merged)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="the untaught model's weights")
    parser.add_argument("--data", type=Path, required=True, help="a training set (dmgate.teach.dataset)")
    parser.add_argument("--out", type=Path, required=True, help="the log and the summary")
    parser.add_argument("--merged", type=Path, default=None, help="save the taught model here (merged weights)")
    parser.add_argument("--adapter", type=Path, default=None, help="save the adapter here (default: OUT/adapter)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N examples (a quick check)")
    for name, value in asdict(Settings()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args(argv)
    settings = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
    if args.merged is not None and args.merged.exists():
        raise SystemExit(f"{args.merged} exists: a taught model is never overwritten (choose another tag)")
    summary = train(args.base, args.data, args.out, args.merged, settings, args.limit, args.adapter)
    print(json.dumps({k: summary[k] for k in ("examples", "steps", "seconds", "loss_first_epoch", "loss_last_epoch",
                                              "peak_memory_gib")}), file=sys.stderr)


if __name__ == "__main__":
    main()
