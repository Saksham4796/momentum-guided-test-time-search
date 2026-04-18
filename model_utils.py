from __future__ import annotations

import copy
from dataclasses import dataclass
import argparse
import sys
import warnings
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)


DEFAULT_STOP_STRINGS = ["</step>", "</final>"]
DEFAULT_SYSTEM_PROMPT = "You are a careful mathematical reasoning assistant. Follow the requested output format exactly."


@dataclass
class ModelBundle:
    model_name: str
    tokenizer: Any
    model: Any
    backend: str
    device: str
    dtype: str


@dataclass
class GenerationResult:
    text: str
    raw_text: str
    generated_tokens: int


@dataclass
class CachedGenerationResult:
    text: str
    raw_text: str
    generated_tokens: int
    cache: Any | None


class StopOnSubstrings(StoppingCriteria):
    def __init__(self, tokenizer: AutoTokenizer, prompt_length: int, stop_strings: list[str]) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.stop_strings = [item for item in stop_strings if item]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if not self.stop_strings:
            return False

        generated_ids = input_ids[0, self.prompt_length :]
        if generated_ids.numel() == 0:
            return False

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return any(stop in text for stop in self.stop_strings)


def resolve_transformers_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_transformers_dtype(device: str) -> torch.dtype:
    if device == "mps":
        return torch.float16
    return torch.float32


def _build_quantization_config(
    *,
    device: str,
    load_in_4bit: bool,
    load_in_8bit: bool,
) -> BitsAndBytesConfig | None:
    if not (load_in_4bit or load_in_8bit):
        return None

    if device == "mps":
        warnings.warn(
            "bitsandbytes quantization is not used on Apple Silicon MPS; falling back to non-quantized loading.",
            stacklevel=2,
        )
        return None

    try:
        return BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
        )
    except Exception as exc:  # pragma: no cover - depends on optional backend setup
        warnings.warn(
            f"Unable to enable bitsandbytes quantization ({exc}); falling back to non-quantized loading.",
            stacklevel=2,
        )
        return None


def resolve_backend(model_name: str, backend: str = "auto") -> str:
    if backend != "auto":
        return backend
    if model_name.lower().startswith("mlx-community/"):
        return "mlx"
    return "transformers"


def infer_backend_dtype(model_name: str, backend: str, transformers_dtype: torch.dtype | None = None) -> str:
    if backend == "mlx":
        lowered = model_name.lower()
        if "4bit" in lowered:
            return "4bit"
        if "8bit" in lowered:
            return "8bit"
        return "mlx"
    return str(transformers_dtype)


def _load_transformers_model(
    model_name: str,
    *,
    trust_remote_code: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> ModelBundle:
    device = resolve_transformers_device()
    dtype = resolve_transformers_dtype(device)
    quantization_config = _build_quantization_config(
        device=device,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "trust_remote_code": trust_remote_code,
        "dtype": dtype,
    }
    if quantization_config is not None:
        model_kwargs["quantization_config"] = quantization_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if quantization_config is None:
        model.to(device)

    model.eval()
    return ModelBundle(
        model_name=model_name,
        tokenizer=tokenizer,
        model=model,
        backend="transformers",
        device=device,
        dtype=infer_backend_dtype(model_name, "transformers", dtype),
    )


def _load_mlx_model(
    model_name: str,
    *,
    trust_remote_code: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> ModelBundle:
    if sys.platform != "darwin":
        raise RuntimeError("MLX models are only supported on macOS.")

    if load_in_4bit or load_in_8bit:
        warnings.warn(
            "The MLX backend ignores --load-in-4bit/--load-in-8bit flags; use a quantized MLX model repo instead.",
            stacklevel=2,
        )

    try:
        from mlx_lm import load as mlx_load
    except ImportError as exc:  # pragma: no cover - depends on optional backend setup
        raise RuntimeError(
            "mlx-lm is required for MLX model repos. Install it with `pip install mlx-lm`."
        ) from exc

    tokenizer_config: dict[str, Any] = {}
    if trust_remote_code:
        tokenizer_config["trust_remote_code"] = True

    load_kwargs: dict[str, Any] = {}
    if tokenizer_config:
        load_kwargs["tokenizer_config"] = tokenizer_config

    model, tokenizer = mlx_load(model_name, **load_kwargs)
    return ModelBundle(
        model_name=model_name,
        tokenizer=tokenizer,
        model=model,
        backend="mlx",
        device="apple_silicon",
        dtype=infer_backend_dtype(model_name, "mlx"),
    )


def load_model(
    model_name: str,
    *,
    backend: str = "auto",
    trust_remote_code: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
) -> ModelBundle:
    resolved_backend = resolve_backend(model_name, backend)
    if resolved_backend == "mlx":
        return _load_mlx_model(
            model_name,
            trust_remote_code=trust_remote_code,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
        )
    if resolved_backend == "transformers":
        return _load_transformers_model(
            model_name,
            trust_remote_code=trust_remote_code,
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
        )
    raise ValueError(f"Unsupported backend: {backend}")


def truncate_at_stop_strings(text: str, stop_strings: list[str] | None) -> str:
    if not stop_strings:
        return text.strip()

    stop_positions = [text.find(stop) for stop in stop_strings if stop and stop in text]
    if not stop_positions:
        return text.strip()

    return text[: min(stop_positions)].strip()


def _render_chat_template_output(bundle: ModelBundle, rendered: Any, fallback: str) -> str:
    if isinstance(rendered, str):
        return rendered
    if isinstance(rendered, list):
        try:
            return bundle.tokenizer.decode(rendered, skip_special_tokens=False)
        except Exception:
            return fallback
    return fallback


def apply_model_chat_template(
    bundle: ModelBundle,
    prompt: str,
    *,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> str:
    apply_chat_template = getattr(bundle.tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template):
        return prompt

    messages = [{"role": "user", "content": prompt}]
    if system_prompt:
        messages.insert(0, {"role": "system", "content": system_prompt})

    render_attempts = [
        lambda: bundle.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        ),
        lambda: bundle.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        ),
        lambda: bundle.tokenizer.apply_chat_template(
            conversation=messages,
            tokenize=False,
            add_generation_prompt=True,
        ),
        lambda: bundle.tokenizer.apply_chat_template(
            conversation=messages,
            add_generation_prompt=True,
        ),
    ]

    for render_attempt in render_attempts:
        try:
            rendered = render_attempt()
        except Exception:
            continue
        return _render_chat_template_output(bundle, rendered, prompt)
    return prompt


def count_text_tokens(bundle: ModelBundle, text: str) -> int:
    if not text:
        return 0

    encode = getattr(bundle.tokenizer, "encode", None)
    if callable(encode):
        try:
            encoded = encode(text)
            return len(encoded)
        except Exception:
            pass

    try:
        tokenized = bundle.tokenizer(text)
        if isinstance(tokenized, dict):
            input_ids = tokenized.get("input_ids")
            if input_ids is not None:
                return len(input_ids)
        if isinstance(tokenized, list):
            return len(tokenized)
    except Exception:
        pass

    return 0


def create_empty_cache(model: Any, max_kv_size: int | None = None) -> Any:
    try:
        from mlx_lm.models.cache import make_prompt_cache
    except ImportError as exc:  # pragma: no cover - depends on optional backend setup
        raise RuntimeError(
            "mlx-lm is required for MLX prompt-cache support. Install it with `pip install mlx-lm`."
        ) from exc

    return make_prompt_cache(model, max_kv_size=max_kv_size)


def _copy_mlx_tree(value: Any) -> Any:
    try:
        import mlx.core as mx
    except ImportError as exc:  # pragma: no cover - depends on optional backend setup
        raise RuntimeError("mlx is required for MLX cache cloning.") from exc

    if isinstance(value, tuple):
        return tuple(_copy_mlx_tree(item) for item in value)
    if isinstance(value, list):
        return [_copy_mlx_tree(item) for item in value]
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        return mx.array(value)
    return copy.deepcopy(value)


def _cache_entry_has_state(entry: Any) -> bool:
    return hasattr(entry, "state") and (
        getattr(entry, "keys", None) is not None or getattr(entry, "values", None) is not None
    )


def clone_cache(cache: Any | None) -> Any | None:
    if cache is None:
        return None

    try:
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache, QuantizedKVCache, RotatingKVCache
    except ImportError as exc:  # pragma: no cover - depends on optional backend setup
        raise RuntimeError(
            "mlx-lm and mlx are required for MLX prompt-cache cloning."
        ) from exc

    cloned_cache: list[Any] = []
    for entry in cache:
        if isinstance(entry, KVCache):
            cloned_entry = KVCache()
            cloned_entry.offset = entry.offset
            if entry.keys is not None:
                cloned_entry.keys = mx.array(entry.keys)
                cloned_entry.values = mx.array(entry.values)
        elif isinstance(entry, RotatingKVCache):
            cloned_entry = RotatingKVCache(max_size=entry.max_size, keep=entry.keep)
            cloned_entry.offset = entry.offset
            cloned_entry._idx = entry._idx
            if entry.keys is not None:
                cloned_entry.keys = mx.array(entry.keys)
                cloned_entry.values = mx.array(entry.values)
        elif isinstance(entry, QuantizedKVCache):
            cloned_entry = QuantizedKVCache(group_size=entry.group_size, bits=entry.bits)
            cloned_entry.offset = entry.offset
            if entry.keys is not None:
                cloned_entry.keys = _copy_mlx_tree(entry.keys)
                cloned_entry.values = _copy_mlx_tree(entry.values)
        else:  # pragma: no cover - depends on model-specific cache implementations
            cloned_entry = copy.deepcopy(entry)
        cloned_cache.append(cloned_entry)

    cache_states = [entry.state for entry in cloned_cache if _cache_entry_has_state(entry)]
    if cache_states:
        mx.eval(cache_states)
    return cloned_cache


def _encode_mlx_prompt(bundle: ModelBundle, prompt: str) -> Any:
    import mlx.core as mx

    encoded = bundle.tokenizer.encode(prompt)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, dict):
        encoded = encoded.get("input_ids", [])
    return mx.array(encoded)


def prefill_prompt_cache(
    bundle: ModelBundle,
    prompt: str,
    *,
    cache: Any | None = None,
    prefill_step_size: int = 2048,
) -> Any:
    if bundle.backend != "mlx":
        return cache

    import mlx.core as mx

    prompt_cache = cache if cache is not None else create_empty_cache(bundle.model)
    if not prompt:
        return prompt_cache

    prompt_tokens = _encode_mlx_prompt(bundle, prompt)
    if len(prompt_tokens) == 0:
        return prompt_cache

    processed = 0
    while processed < len(prompt_tokens):
        n_to_process = min(prefill_step_size, len(prompt_tokens) - processed)
        bundle.model(prompt_tokens[processed : processed + n_to_process][None], cache=prompt_cache)
        cache_states = [entry.state for entry in prompt_cache if _cache_entry_has_state(entry)]
        if cache_states:
            mx.eval(cache_states)
        processed += n_to_process
        if processed % 2048 == 0:
            mx.clear_cache()

    return prompt_cache


def generate_text_with_cache(
    bundle: ModelBundle,
    prompt: str,
    cache: Any | None,
    *,
    temperature: float = 0.2,
    max_new_tokens: int = 64,
    stop_strings: list[str] | None = None,
    top_p: float = 0.95,
) -> CachedGenerationResult:
    if bundle.backend != "mlx":
        generation = generate_text(
            bundle,
            prompt,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            stop_strings=stop_strings,
            top_p=top_p,
        )
        return CachedGenerationResult(
            text=generation.text,
            raw_text=generation.raw_text,
            generated_tokens=generation.generated_tokens,
            cache=cache,
        )

    try:
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:  # pragma: no cover - depends on optional backend setup
        raise RuntimeError(
            "mlx-lm is required for stateful MLX generation. Install it with `pip install mlx-lm`."
        ) from exc

    if not prompt:
        raise ValueError("Cached MLX generation requires a non-empty prompt continuation.")

    stop_strings = stop_strings or list(DEFAULT_STOP_STRINGS)
    prompt_cache = cache if cache is not None else create_empty_cache(bundle.model)
    prompt_tokens = _encode_mlx_prompt(bundle, prompt)
    sampler = make_sampler(temp=temperature, top_p=top_p)

    generated_token_ids: list[int] = []
    raw_text = ""
    for token, _logprobs in generate_step(
        prompt_tokens,
        bundle.model,
        max_tokens=max_new_tokens,
        sampler=sampler,
        prompt_cache=prompt_cache,
    ):
        generated_token_ids.append(int(token))
        raw_text = bundle.tokenizer.decode(generated_token_ids)
        if stop_strings and any(stop in raw_text for stop in stop_strings):
            break

    text = truncate_at_stop_strings(raw_text, stop_strings)
    return CachedGenerationResult(
        text=text,
        raw_text=raw_text,
        generated_tokens=len(generated_token_ids),
        cache=prompt_cache,
    )


def _generate_text_transformers(
    bundle: ModelBundle,
    model_input: str,
    *,
    temperature: float,
    max_new_tokens: int,
    stop_strings: list[str],
    top_p: float,
) -> GenerationResult:
    tokenized = bundle.tokenizer(model_input, return_tensors="pt")
    input_ids = tokenized["input_ids"].to(bundle.device)
    attention_mask = tokenized["attention_mask"].to(bundle.device)
    prompt_length = input_ids.shape[-1]

    stopping_criteria = StoppingCriteriaList(
        [StopOnSubstrings(bundle.tokenizer, prompt_length, stop_strings)]
    )

    do_sample = temperature > 0.0
    generation_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": bundle.tokenizer.pad_token_id,
        "eos_token_id": bundle.tokenizer.eos_token_id,
        "stopping_criteria": stopping_criteria,
        "use_cache": True,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    output_ids = bundle.model.generate(**generation_kwargs)
    generated_ids = output_ids[0, prompt_length:]
    raw_text = bundle.tokenizer.decode(generated_ids, skip_special_tokens=True)
    text = truncate_at_stop_strings(raw_text, stop_strings)

    return GenerationResult(
        text=text,
        raw_text=raw_text,
        generated_tokens=int(generated_ids.shape[-1]),
    )


def _generate_text_mlx(
    bundle: ModelBundle,
    model_input: str,
    *,
    temperature: float,
    max_new_tokens: int,
    stop_strings: list[str],
    top_p: float,
) -> GenerationResult:
    try:
        from mlx_lm import generate as mlx_generate
    except ImportError as exc:  # pragma: no cover - depends on optional backend setup
        raise RuntimeError(
            "mlx-lm is required for MLX generation. Install it with `pip install mlx-lm`."
        ) from exc

    generation_kwargs: dict[str, Any] = {
        "model": bundle.model,
        "tokenizer": bundle.tokenizer,
        "prompt": model_input,
        "max_tokens": max_new_tokens,
        "verbose": False,
    }
    if temperature > 0.0:
        try:
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:  # pragma: no cover - depends on optional backend setup
            raise RuntimeError(
                "mlx-lm.sample_utils is required for non-greedy MLX generation."
            ) from exc
        generation_kwargs["sampler"] = make_sampler(temp=temperature, top_p=top_p)

    raw_text = mlx_generate(**generation_kwargs).strip()
    if raw_text.startswith(model_input):
        raw_text = raw_text[len(model_input) :].lstrip()
    text = truncate_at_stop_strings(raw_text, stop_strings)
    return GenerationResult(
        text=text,
        raw_text=raw_text,
        generated_tokens=count_text_tokens(bundle, raw_text),
    )


@torch.inference_mode()
def generate_text(
    bundle: ModelBundle,
    prompt: str,
    *,
    temperature: float = 0.2,
    max_new_tokens: int = 64,
    stop_strings: list[str] | None = None,
    top_p: float = 0.95,
    system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
) -> GenerationResult:
    if stop_strings is None:
        stop_strings = list(DEFAULT_STOP_STRINGS)

    model_input = apply_model_chat_template(bundle, prompt, system_prompt=system_prompt)
    if bundle.backend == "mlx":
        return _generate_text_mlx(
            bundle,
            model_input,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            stop_strings=stop_strings,
            top_p=top_p,
        )
    return _generate_text_transformers(
        bundle,
        model_input,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        stop_strings=stop_strings,
        top_p=top_p,
    )


def describe_runtime(bundle: ModelBundle) -> str:
    if bundle.backend == "mlx":
        return f"model={bundle.model_name} backend=mlx device={bundle.device} dtype={bundle.dtype}"
    return (
        f"model={bundle.model_name} backend=transformers device={bundle.device} dtype={bundle.dtype} "
        f"mps_available={torch.backends.mps.is_available()}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a Transformers or MLX causal LM and sample a short completion.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--backend", choices=["auto", "transformers", "mlx"], default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--load-in-8bit", action="store_true")
    parser.add_argument("--prompt", default="What is 2 + 2?")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    bundle = load_model(
        args.model_name,
        backend=args.backend,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
    )
    print(describe_runtime(bundle))
    generation = generate_text(
        bundle,
        args.prompt,
        max_new_tokens=args.max_new_tokens,
        stop_strings=["\n"],
    )
    print(f"sample={generation.text}")


if __name__ == "__main__":
    main()
