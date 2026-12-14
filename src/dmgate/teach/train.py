"""Teach a rung with LoRA (P4, DESIGN.md §12): one adapter for both tasks, merged into the weights.

Reads a training set (`dmgate.teach.dataset`), rebuilds each question as the gate asks it (refusing one
whose question changed since the set was built), and trains low-rank adapters on the language model's
attention, linear-attention and MLP projections (the vision tower is left alone). The loss is the
answer's tokens only, the question being given; each example weighs the same. The chat template is
the gate's (thinking off), and the answer ends as the model ends its turns (`<|im_end|>`).

The adapter is then merged into a copy of the untaught checkpoint (`merge`): only the adapted matrices
change, every other tensor, dtype and file is the untaught one's, and the taught model is served like
the untaught (the 9B quantized to FP8 when vLLM loads it). Taught and untaught then differ by the
training alone.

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
LORA = ".lora_"  # peft's adapter tensors: base_model.model.<module>.lora_A.weight, .lora_B.weight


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


def shard(order: list[int], rank: int, world: int) -> list[int]:
    """This process's share of an epoch: every world-th example, the epoch cut to a multiple of world
    (at most world - 1 examples wait for the next epoch's shuffle), so every process steps together."""
    return order[: len(order) - len(order) % world][rank::world]


def train(base: Path, data: Path, out: Path, merged: Path | None, settings: Settings, limit: int = 0,
          adapter: Path | None = None) -> dict[str, Any] | None:
    """Train on one card, or on several when started by torchrun (one process per card, each with the
    whole model and a share of the examples; the adapters' gradients averaged at every step)."""
    import os

    import peft
    import torch
    import torch.distributed as dist
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    # The 9B's longest examples come within a few hundred MB of a 3090's 24 GB: fewer, larger blocks.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if settings.accumulate % world:
        raise SystemExit(f"{settings.accumulate} examples per step do not split over {world} cards")
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    lead = rank == 0
    say = print if lead else (lambda *a, **k: None)

    out.mkdir(parents=True, exist_ok=True)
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
    say(f"{len(encoded)} examples ({too_long} longer than {settings.max_tokens} tokens left out), {world} card(s)",
        flush=True)

    # The vision tower is never used: it stays in host memory, so the language model has the card.
    model = AutoModelForImageTextToText.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"model.visual": "cpu", "model.language_model": local, "lm_head": local})
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.manual_seed(settings.seed)
    model = get_peft_model(model, LoraConfig(r=settings.rank, lora_alpha=settings.alpha, lora_dropout=settings.dropout,
                                             target_modules=TARGETS, bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    trainable = sum(p.numel() for p in params)
    say(f"trainable parameters: {trainable}", flush=True)
    if world > 1:  # the same starting adapters everywhere
        for p in params:
            dist.broadcast(p.data, 0)
    optimizer = torch.optim.AdamW(params, lr=settings.lr, weight_decay=0.0)
    local_accumulate = settings.accumulate // world
    per_card = len(shard(list(range(len(encoded))), 0, world))
    per_epoch_steps = math.ceil(per_card / local_accumulate)
    total = per_epoch_steps * settings.epochs
    log = (out / "log.jsonl").open("w", encoding="utf-8", newline="\n") if lead else None
    model.train()
    step, tokens, losses, started = 0, 0, [], time.time()

    def average(values: list[float]) -> list[float]:
        """Sums over every card, divided by the cards (or the values themselves on one card)."""
        if world == 1:
            return values
        t = torch.tensor(values, dtype=torch.float64, device=device)
        dist.all_reduce(t)
        return (t / world).tolist()

    for epoch in range(settings.epochs):
        mine = shard(epoch_order(len(encoded), settings.seed, epoch), rank, world)
        window: list[float] = []
        for j, i in enumerate(mine):
            ids, n_answer, task = encoded[i]
            input_ids = torch.tensor([ids], device=device)
            logits = model(input_ids=input_ids, logits_to_keep=n_answer + 1).logits[0, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits, input_ids[0, -n_answer:])
            (loss / local_accumulate).backward()
            losses.append((task, loss.item()))
            window.append(loss.item())
            tokens += len(ids)
            if (j + 1) % local_accumulate and j + 1 < len(mine):
                continue
            if world > 1:  # average the adapters' gradients over the cards
                flat = torch.cat([p.grad.reshape(-1) for p in params])
                dist.all_reduce(flat)
                flat /= world
                offset = 0
                for p in params:
                    n = p.grad.numel()
                    p.grad.copy_(flat[offset:offset + n].view_as(p.grad))
                    offset += n
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            for group in optimizer.param_groups:
                group["lr"] = settings.lr * lr_factor(step, total, settings.warmup)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            (mean_loss,) = average([sum(window) / len(window)])
            window = []
            step += 1
            entry = {"step": step, "of": total, "epoch": epoch + 1, "loss": mean_loss,
                     "lr": optimizer.param_groups[0]["lr"], "grad_norm": norm, "examples": (j + 1) * world,
                     "seconds": round(time.time() - started, 1)}
            if lead:
                log.write(json.dumps(entry) + "\n")
                log.flush()
                if step % 20 == 1:
                    print(json.dumps(entry), flush=True)
    seconds = time.time() - started
    everyone = [losses]
    if world > 1:
        everyone = [None] * world
        dist.all_gather_object(everyone, losses)
        (tokens,) = (int(v * world) for v in average([float(tokens)]))
    peak = average([torch.cuda.max_memory_allocated(device) / 2**30])[0]
    if world > 1:  # nothing more is shared: the lead saves alone, the others are done
        dist.destroy_process_group()
    if not lead:
        return None
    log.close()
    adapter = adapter or out / "adapter"
    model.save_pretrained(adapter)

    def mean_of(task: str, epoch: int) -> float | None:
        values = [v for card in everyone for t, v in card[epoch * per_card:(epoch + 1) * per_card] if t == task]
        return sum(values) / len(values) if values else None

    summary = {"base": str(base), "data": str(data), "settings": asdict(settings), "cards": world,
               "examples": len(encoded), "left_out_too_long": too_long, "examples_per_epoch": per_card * world,
               "adapter": str(adapter), "steps": step, "tokens": tokens, "seconds": round(seconds),
               "trainable_parameters": trainable,
               "loss_first_epoch": {t: mean_of(t, 0) for t in ("compiler", "judge")},
               "loss_last_epoch": {t: mean_of(t, settings.epochs - 1) for t in ("compiler", "judge")},
               "peak_memory_gib_per_card": round(peak, 1), "gpu": torch.cuda.get_device_name(device),
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "peft": peft.__version__}}
    if merged is not None:
        del model, optimizer
        torch.cuda.empty_cache()
        summary["merged"] = str(merged)
        summary["merged_matrices"] = merge(base, adapter, merged)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    return summary


def lora_pairs(tensors: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """peft's adapter tensors by the checkpoint name of the weight they adapt: {name: {"A": a, "B": b}}."""
    pairs: dict[str, dict[str, Any]] = {}
    for key, value in tensors.items():
        module, part = key.removeprefix("base_model.model.").split(LORA)
        side = part.split(".")[0]
        if side not in ("A", "B") or part != f"{side}.weight":
            raise SystemExit(f"unexpected adapter tensor {key}")
        pairs.setdefault(f"{module}.weight", {})[side] = value
    if any(len(pair) != 2 for pair in pairs.values()):
        raise SystemExit("an adapted matrix lacks its A or its B")
    return pairs


def merge(base: Path, adapter: Path, merged: Path) -> int:
    """The taught model: the untaught checkpoint copied file for file, each adapted W replaced by
    W + (alpha / r) B A (computed in float32, stored in W's dtype). Returns how many matrices changed."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("use_dora") or config.get("use_rslora"):
        raise SystemExit("merge knows plain LoRA only")
    scale = config["lora_alpha"] / config["r"]
    pairs = lora_pairs(load_file(adapter / "adapter_model.safetensors"))
    merged.mkdir(parents=True)  # never over a taught model
    changed = 0
    for f in sorted(base.iterdir()):
        if not f.is_file():
            continue
        if f.suffix != ".safetensors":
            shutil.copy2(f, merged / f.name)  # config, tokenizer, chat template, index: the untaught's
            continue
        tensors = {}
        with safe_open(f, "pt") as s:
            metadata = s.metadata()
            for name in s.keys():
                w = s.get_tensor(name)
                if name in pairs:
                    delta = scale * (pairs[name]["B"].float() @ pairs[name]["A"].float())
                    if delta.shape != w.shape:
                        raise SystemExit(f"{name}: the adapter's {tuple(delta.shape)} is not the weight's {tuple(w.shape)}")
                    w = (w.float() + delta).to(w.dtype)
                    changed += 1
                tensors[name] = w
        save_file(tensors, merged / f.name, metadata=metadata)
    if changed != len(pairs):
        raise SystemExit(f"merged {changed} of {len(pairs)} adapted matrices: names differ from the checkpoint's")
    return changed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True, help="the untaught model's weights")
    parser.add_argument("--data", type=Path, help="a training set (dmgate.teach.dataset)")
    parser.add_argument("--out", type=Path, help="the log and the summary")
    parser.add_argument("--merged", type=Path, default=None, help="save the taught model here (merged weights)")
    parser.add_argument("--adapter", type=Path, default=None, help="save the adapter here (default: OUT/adapter)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N examples (a quick check)")
    parser.add_argument("--merge-only", action="store_true", help="no training: merge --adapter into --merged")
    for name, value in asdict(Settings()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args(argv)
    settings = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
    if args.merged is not None and args.merged.exists():
        raise SystemExit(f"{args.merged} exists: a taught model is never overwritten (choose another tag)")
    if args.merge_only:
        if args.adapter is None or args.merged is None:
            raise SystemExit("--merge-only needs --adapter and --merged")
        print(f"merged {merge(args.base, args.adapter, args.merged)} matrices into {args.merged}", file=sys.stderr)
        return
    if args.data is None or args.out is None:
        raise SystemExit("training needs --data and --out")
    summary = train(args.base, args.data, args.out, args.merged, settings, args.limit, args.adapter)
    if summary is not None:  # the lead process
        print(json.dumps({k: summary[k] for k in ("cards", "examples", "steps", "seconds", "loss_first_epoch",
                                                  "loss_last_epoch", "peak_memory_gib_per_card")}), file=sys.stderr)


if __name__ == "__main__":
    main()
