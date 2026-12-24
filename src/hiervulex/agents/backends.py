"""Inference backends. Decoding is greedy, so an agent is a function of its input."""

from __future__ import annotations

import gc
import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .prompts import Prompt

log = logging.getLogger(__name__)

# The Llama templates write a date into the system message. Llama 3.1 uses this one unless told
# otherwise, Llama 3.2 the current day, which would change the prompts between two runs.
TEMPLATE_DATE = "26 Jul 2024"


@dataclass(frozen=True)
class ModelSpec:
    """A base model with an optional LoRA adapter."""

    base: str
    adapter: str | None = None

    @property
    def fingerprint(self) -> str:
        """Identity for the completion cache: base model plus adapter weights."""
        digest = hashlib.sha256(self.base.encode())
        if self.adapter:
            directory = Path(self.adapter)
            files = sorted(directory.glob("adapter_*"))
            if not files:
                raise FileNotFoundError(f"no LoRA adapter in {directory}; run `hiervulex train` first")
            for file in files:
                digest.update(file.read_bytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: int


class Backend(Protocol):
    def generate(self, spec: ModelSpec, prompts: Sequence[Prompt]) -> list[Completion]: ...
    def close(self) -> None: ...


def chat_text(tokenizer, prompt: Prompt) -> str:
    """The model's own chat format, followed by the forced start of the answer if there is one."""
    options = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False,
               "date_string": TEMPLATE_DATE}
    try:
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": prompt.system}, {"role": "user", "content": prompt.user}], **options)
        if prompt.system not in text:
            raise ValueError("system message dropped by the chat template")
    except Exception:                    # templates without a system role
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{prompt.system}\n\n{prompt.user}"}], **options)
    return text + prompt.prefix


def token_ids(tokenizer, prompt: Prompt) -> list[int]:
    # the chat template already contains the special tokens
    return tokenizer(chat_text(tokenizer, prompt), add_special_tokens=False)["input_ids"]


class VLLMBackend:
    """vLLM engine with continuous batching; adapters are swapped without reloading the base."""

    def __init__(self, params) -> None:
        self.params = params
        self.engine = self.tokenizer = self.loaded = None
        self.adapters: dict[str, int] = {}
        self.before_load = lambda: None      # frees the device from other models

    def _load(self, base: str) -> None:
        if self.loaded == base:
            return
        self.close()
        self.before_load()
        from vllm import LLM
        i = self.params.inference
        self.engine = LLM(
            model=base, dtype=i.dtype, max_num_seqs=i.max_batch_size, max_model_len=i.max_model_length,
            gpu_memory_utilization=i.gpu_memory_utilization, enable_lora=True, max_loras=1,
            max_lora_rank=self.params.lora.rank, seed=0)
        self.tokenizer, self.loaded = self.engine.get_tokenizer(), base

    def generate(self, spec: ModelSpec, prompts: Sequence[Prompt]) -> list[Completion]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        self._load(spec.base)
        request = None
        if spec.adapter:
            identifier = self.adapters.setdefault(spec.fingerprint, len(self.adapters) + 1)
            request = LoRARequest(f"adapter-{identifier}", identifier, spec.adapter)
        outputs = self.engine.generate(
            [{"prompt_token_ids": token_ids(self.tokenizer, p)} for p in prompts],
            SamplingParams(temperature=0.0, max_tokens=self.params.inference.max_new_tokens),
            lora_request=request, use_tqdm=False)
        return [Completion(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outputs]

    def close(self) -> None:
        if self.engine is None:
            return
        self.engine = self.tokenizer = self.loaded = None
        self.adapters = {}
        release_memory()


class TransformersBackend:
    """Reference backend for machines without vLLM; same prompts and greedy decoding."""

    def __init__(self, params) -> None:
        self.params = params
        self.model = self.tokenizer = self.loaded = None
        self.before_load = lambda: None

    def _load(self, spec: ModelSpec) -> None:
        if self.loaded == spec:
            return
        self.close()
        self.before_load()
        self.model, self.tokenizer = load_model(spec, self.params.inference.dtype)
        self.loaded = spec

    def generate(self, spec: ModelSpec, prompts: Sequence[Prompt]) -> list[Completion]:
        import torch
        self._load(spec)
        tokenizer, size = self.tokenizer, self.params.inference.max_batch_size
        completions = []
        for start in range(0, len(prompts), size):
            ids = [token_ids(tokenizer, p) for p in prompts[start:start + size]]
            batch = tokenizer.pad({"input_ids": ids}, padding=True, padding_side="left",
                                  return_tensors="pt").to(self.model.device)
            with torch.inference_mode():
                output = self.model.generate(
                    **batch, do_sample=False, temperature=None, top_p=None, top_k=None,
                    max_new_tokens=self.params.inference.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
            for row in output[:, batch["input_ids"].shape[1]:]:
                kept = [t for t in row.tolist() if t != tokenizer.pad_token_id]
                completions.append(Completion(tokenizer.decode(kept, skip_special_tokens=True), len(kept)))
        return completions

    def close(self) -> None:
        if self.model is None:
            return
        self.model = self.tokenizer = self.loaded = None
        release_memory()


def load_model(spec: ModelSpec, dtype: str, **options):
    """Base model with its adapter, in evaluation mode, and the tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(spec.base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(spec.base, dtype=getattr(torch, dtype), **options).to(device)
    if spec.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, spec.adapter)
    return model.eval(), tokenizer


def release_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def make_backend(params) -> Backend:
    backends = {"vllm": VLLMBackend, "transformers": TransformersBackend}
    name = params.inference.backend
    if name not in backends:
        raise ValueError(f"inference.backend must be one of {sorted(backends)}, not '{name}'")
    return backends[name](params)
