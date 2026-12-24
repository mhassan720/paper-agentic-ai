"""LoRA fine-tuning (Section 5.2, Equation 14, and Section 6.2.4)."""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path

import numpy as np
import torch

from ..agents.backends import release_memory
from ..data.storage import write_json
from .losses import DigitVocabulary, Objective, batch_loss, collate, encode
from .targets import Example

log = logging.getLogger(__name__)


def finetune(cfg, agent: str, base: str, output: Path, training: list[Example],
             validation: list[Example], max_length: int) -> dict:
    """Train one adapter and keep the epoch with the lowest validation loss."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    t, lora = cfg.params.training, cfg.params.lora
    torch.manual_seed(cfg.params.base_seed)
    rng = np.random.default_rng(cfg.params.base_seed)
    dtype = getattr(torch, cfg.params.inference.dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    digits = DigitVocabulary(tokenizer)
    train = [encode(e, tokenizer, digits, max_length) for e in training]
    held_out = [encode(e, tokenizer, digits, max_length) for e in validation]

    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    if t.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=lora.rank, lora_alpha=lora.alpha, lora_dropout=lora.dropout,
        target_modules=list(lora.target_modules), task_type="CAUSAL_LM"))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(parameters, lr=t.learning_rate, weight_decay=t.weight_decay)
    updates = math.ceil(math.ceil(len(train) / t.batch_size) / t.gradient_accumulation) * t.epochs
    schedule = get_linear_schedule_with_warmup(optimiser, 0, updates)
    objective = Objective.for_agent(agent, t)

    def run(batch):
        with torch.autocast(device, dtype=dtype):
            return batch_loss(model, batch, objective)

    history, best = [], math.inf
    for epoch in range(1, t.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        steps = [order[i:i + t.batch_size] for i in range(0, len(order), t.batch_size)]
        running = []
        for step, rows in enumerate(steps, 1):
            loss, _ = run(collate([train[i] for i in rows], tokenizer.pad_token_id))
            (loss / t.gradient_accumulation).backward()
            running.append(float(loss.detach()))
            if step % t.gradient_accumulation == 0 or step == len(steps):
                torch.nn.utils.clip_grad_norm_(parameters, t.max_grad_norm)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad(set_to_none=True)
        model.eval()
        parts: dict[str, list[float]] = {}
        with torch.inference_mode():
            for start in range(0, len(held_out), t.batch_size):
                block = held_out[start:start + t.batch_size]
                loss, detail = run(collate(block, tokenizer.pad_token_id))
                for name, value in {"loss": float(loss), **detail}.items():
                    parts.setdefault(name, []).append(value * len(block))
        scores = {name: sum(values) / len(held_out) for name, values in parts.items()}
        history.append({"epoch": epoch, "training_loss": float(np.mean(running)), "validation": scores})
        log.info("%s epoch %d: training %.4f, validation %.4f", agent, epoch, history[-1]["training_loss"], scores["loss"])
        if scores["loss"] < best:
            best = scores["loss"]
            shutil.rmtree(output, ignore_errors=True)
            model.save_pretrained(output)
            write_json(output / "training.json", {"agent": agent, "base": base, "best_epoch": epoch,
                                                  "instances": len(train), "history": history})
    write_json(output / "training.json", {
        "agent": agent, "base": base, "instances": len(train), "history": history,
        "best_epoch": min(history, key=lambda h: h["validation"]["loss"])["epoch"]})
    del model, optimiser
    release_memory()
    return history[-1]
