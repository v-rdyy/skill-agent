"""Plain LoRA training on the assistant's last message, with PyTorch and PEFT.

T4 GPUs have no bfloat16, so use dtype float16 there: the base stays in float16, the LoRA
weights train in float32, and the loss is scaled.
"""

import contextlib
import random
from dataclasses import dataclass
from pathlib import Path

from skillagent.config import build


@dataclass(frozen=True)
class Options:
    rank: int
    alpha: int
    dropout: float
    target_modules: list[str]
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    accumulate: int  # batches per optimizer step
    max_length: int  # longer examples are an error, never cut
    max_grad_norm: float
    gradient_checkpointing: bool
    dtype: str  # float16 on T4, float32 on CPU
    thinking: bool  # must match how the add-on will be run
    seed: int


def encode(tokenizer, messages: list[dict], thinking: bool) -> tuple[list[int], int]:
    """Token ids, and how many of them are prompt. The prompt is built exactly as the server
    builds it, so the add-on trains on what it will later see."""
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True,
                                           tokenize=False, enable_thinking=thinking)
    answer = messages[-1]["content"] + tokenizer.eos_token
    before = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    after = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return before + after, len(before)


def train(examples: list[dict], base, out_dir: Path, options: dict) -> dict:
    opt = build(Options, options, "recipe_options")
    if opt.dtype not in ("float16", "float32"):
        raise ValueError("dtype must be float16 or float32")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(opt.seed)
    local = Path(base.path).is_dir()
    where = {} if local else {"revision": base.version}
    tokenizer = AutoTokenizer.from_pretrained(base.path, **where)
    data = [encode(tokenizer, e["messages"], opt.thinking) for e in examples]
    if (longest := max(len(ids) for ids, _ in data)) > opt.max_length:
        raise ValueError(f"the longest example has {longest} tokens, max_length is "
                         f"{opt.max_length}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = opt.dtype == "float16"
    if half and device == "cpu":
        raise ValueError("float16 training needs a GPU")
    model = AutoModelForCausalLM.from_pretrained(
        base.path, dtype=getattr(torch, opt.dtype), **where).to(device)
    model.config.use_cache = False
    if opt.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=opt.rank, lora_alpha=opt.alpha, lora_dropout=opt.dropout,
        target_modules=opt.target_modules, task_type="CAUSAL_LM"))
    trained = [p for p in model.parameters() if p.requires_grad]
    for p in trained:
        p.data = p.data.float()
    optimizer = torch.optim.AdamW(trained, lr=opt.learning_rate,
                                  weight_decay=opt.weight_decay)
    scaler = torch.amp.GradScaler(device, enabled=half)

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rng, losses, steps = random.Random(opt.seed), [], 0
    model.train()
    for _ in range(opt.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        batches = [order[i:i + opt.batch_size] for i in range(0, len(order), opt.batch_size)]
        groups = [batches[i:i + opt.accumulate] for i in range(0, len(batches), opt.accumulate)]
        total = 0.0
        for group in groups:
            for batch in group:
                ids, labels, mask = _pad([data[i] for i in batch], pad, torch, device)
                cast = torch.autocast(device, torch.float16) if half else contextlib.nullcontext()
                with cast:
                    loss = answer_loss(model, ids, mask, labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"the loss became {loss.item()} at step {steps}")
                scaler.scale(loss / len(group)).backward()
                total += loss.item() * len(batch)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trained, opt.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
        losses.append(total / len(data))
    model.save_pretrained(out_dir)
    return {
        "optimizer_steps": steps, "loss_per_epoch": losses, "longest_example": longest,
        "trained_tokens": sum(len(ids) - n for ids, n in data) * opt.epochs,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "peak_memory_gb": (round(torch.cuda.max_memory_allocated() / 2**30, 2)
                           if device == "cuda" else None),
    }


def answer_loss(model, ids, mask, labels):
    """The usual loss, without computing scores for prompt tokens that do not count in it.

    Qwen3 has 151,936 possible tokens, so scores for a long prompt alone fill several GB.
    """
    from torch.nn.functional import cross_entropy

    first = int((labels != -100).any(dim=0).nonzero()[0])
    keep = labels.shape[1] - first + 1  # each token is predicted from the one before it
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep).logits[:, :-1]
    return cross_entropy(logits.float().flatten(0, 1), labels[:, first:].flatten(),
                         ignore_index=-100)


def _pad(rows, pad, torch, device):
    width = max(len(ids) for ids, _ in rows)
    ids = [r + [pad] * (width - len(r)) for r, _ in rows]
    mask = [[1] * len(r) + [0] * (width - len(r)) for r, _ in rows]
    labels = [[-100] * n + r[n:] + [-100] * (width - len(r)) for r, n in rows]
    return (torch.tensor(x, device=device) for x in (ids, labels, mask))
