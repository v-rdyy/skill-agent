import importlib.util
import json

import pytest

from skillagent.tasks import load_split
from skillagent.trainer import Base, TrainConfig, load_train_config, train
from skillagent.trainer.examples import LeakError, load_examples, placeholder_examples

HAS_TORCH = importlib.util.find_spec("torch") and importlib.util.find_spec("peft")
OPTIONS = dict(rank=4, alpha=8, dropout=0.0, target_modules=["q_proj", "v_proj", "down_proj"],
               learning_rate=0.05, weight_decay=0.0, epochs=30, batch_size=2, accumulate=2,
               max_length=400, max_grad_norm=1.0, gradient_checkpointing=True, dtype="float32",
               thinking=False, seed=0)


@pytest.fixture
def write(home, monkeypatch):
    monkeypatch.setattr("skillagent.trainer.examples.task_sets", lambda: ["medcalcbench"])

    def make(*rows):
        path = home / "examples.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path
    return make


def example(task_id="train0", question="train 0?", answer="ANSWER: 1"):
    return {"task_id": task_id, "messages": [{"role": "user", "content": question},
                                             {"role": "assistant", "content": answer}]}


def test_train_tasks_and_written_examples_are_accepted(write):
    assert len(load_examples(write(example(), example(None, "made up")))) == 2


@pytest.mark.parametrize("split", ["final", "dev"])
def test_held_out_tasks_cannot_reach_training(split, write):
    with pytest.raises(LeakError, match="not a train task"):
        load_examples(write(example(f"{split}0")))
    # Copied text is caught too, whatever the example claims to be.
    for task_id in ("train0", None):
        with pytest.raises(LeakError, match=f"text from a {split} task"):
            load_examples(write(example(task_id, f"Note:  {split.upper()}\n 3 and more")))
    with pytest.raises(LeakError):
        load_examples(write(example(None, "x", f"as in {split} 2")))


def test_a_leak_stops_training_before_the_recipe_runs(write, home):
    write(example("final0"))
    cfg = TrainConfig("a", "s0", "qwen3-a", "examples.jsonl", Base("m", "v", "nowhere"),
                      "lora_sft", OPTIONS)
    with pytest.raises(LeakError):
        train(cfg)
    assert not (home / "adapters").exists()


@pytest.mark.parametrize("bad", [
    {"messages": []}, {"task_id": None, "messages": [{"role": "user", "content": "x"}]},
    example(answer=" ")])
def test_malformed_examples_are_refused(bad, write):
    with pytest.raises(ValueError, match="example 1"):
        load_examples(write(bad))


def test_recipe_options_have_no_hidden_defaults(write):
    from skillagent.trainer.recipes import lora_sft

    with pytest.raises(ValueError, match="missing keys .'rank'."):
        lora_sft.train([], None, None, {k: v for k, v in OPTIONS.items() if k != "rank"})


@pytest.mark.data
def test_placeholder_examples_pass_the_real_leak_check(tmp_path):
    from pathlib import Path

    rows = placeholder_examples("medcalcbench", "medcalcbench_046", 8)
    path = tmp_path / "e.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert len(load_examples(path)) == 8
    final = load_split("medcalcbench", "final")[5].instance["question"]
    path.write_text(json.dumps(example(None, final)) + "\n")
    with pytest.raises(LeakError):
        load_examples(path)
    load_train_config(Path(__file__).parent.parent / "configs/example-train.yaml")


@pytest.mark.skipif(not HAS_TORCH, reason="needs the train extra")
def test_a_tiny_qwen3_learns_saves_and_loads(write, home):
    """The whole recipe on CPU, with a random model and the real Qwen3 tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    from skillagent.trainer.recipes.lora_sft import _pad, answer_loss, encode

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")
    torch.manual_seed(0)
    # The output layer is frozen. At its usual small scale a model this narrow cannot be
    # confident about any token, so the loss could not fall whatever the recipe did.
    Qwen3ForCausalLM(Qwen3Config(
        initializer_range=0.5, vocab_size=len(tokenizer), hidden_size=32,
        intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16)).save_pretrained(home / "m")
    tokenizer.save_pretrained(home / "m")

    ids, prompt = encode(tokenizer, example()["messages"], False)
    assert tokenizer.decode(ids[:prompt]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert tokenizer.decode(ids[prompt:]) == "ANSWER: 1<|im_end|>"

    write(*(example(f"train{i}", f"train {i}?", "ANSWER: 1" * (i + 1)) for i in range(5)))
    cfg = TrainConfig("a", "s0", "qwen3-a", "examples.jsonl",
                      Base("tiny", "v", str(home / "m")), "lora_sft", OPTIONS)
    out = train(cfg)
    card = json.loads((out / "card.json").read_text())
    losses = card["facts"]["loss_per_epoch"]
    assert losses[-1] < losses[0] / 2 and card["facts"]["optimizer_steps"] == 60
    assert card["example_count"] == 5 and card["skill_id"] == "s0"

    x = torch.tensor([ids])
    other = encode(tokenizer, example("t", "a longer question?", "B")["messages"], False)
    batch, labels, mask = _pad([(ids, prompt), other], 0, torch, "cpu")
    model = AutoModelForCausalLM.from_pretrained(home / "m")
    usual = model(input_ids=batch, attention_mask=mask, labels=labels).loss
    assert torch.allclose(answer_loss(model, batch, mask, labels), usual)

    plain = AutoModelForCausalLM.from_pretrained(home / "m")
    before = plain(x).logits
    after = PeftModel.from_pretrained(plain, out)(x).logits
    assert not torch.allclose(before, after)
    with pytest.raises(ValueError, match="already exists"):
        train(cfg)
    with pytest.raises(ValueError, match="longest example"):
        train(TrainConfig(**{**cfg.__dict__, "adapter_id": "b",
                             "recipe_options": OPTIONS | {"max_length": 5}}))
