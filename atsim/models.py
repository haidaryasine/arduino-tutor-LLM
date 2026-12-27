"""Model backends with a common interface: generate(messages) -> str.

HFModel        local Hugging Face model (default Qwen/Qwen3.5-4B), optional 4-bit, optional LoRA adapter
OpenAIChat     any OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM, Ollama /v1, LM Studio)

Qwen3.5 notes
- The small Qwen3.5 checkpoints are multimodal (image-text-to-text) and need a recent
  `transformers` (install from the main branch). `load_base` tries the multimodal auto
  classes first and falls back to AutoModelForCausalLM for text-only models (e.g. Qwen2.5).
- Thinking mode is ON by default in Qwen3.5 chat templates. The tutor experiments run with
  thinking OFF (`enable_thinking=False`): short hints, lower latency on a school server.
  Any <think>...</think> block that still appears is stripped and its length recorded.
"""
from __future__ import annotations

import json
import os
import re
import time

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def _dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16


def load_base(model_id=DEFAULT_MODEL, load_in_4bit=False, device_map="auto", for_training=False):
    """Return (tokenizer, model). Works for multimodal Qwen3.5 and text-only checkpoints."""
    import transformers
    from packaging import version
    from transformers import AutoConfig, AutoTokenizer
    dtype = _dtype()
    dkey = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"
    kw = {"device_map": device_map, dkey: dtype}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=for_training,
                                                       bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    if getattr(tok, "chat_template", None) is None:  # some multimodal repos keep the template on the processor
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id)
        tok.chat_template = getattr(proc, "chat_template", None)
    cfg = AutoConfig.from_pretrained(model_id)
    multimodal = hasattr(cfg, "vision_config")
    classes = (["AutoModelForMultimodalLM", "AutoModelForImageTextToText"] if multimodal else []) + ["AutoModelForCausalLM"]
    last_err = None
    for name in classes:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_id, **kw)
            return tok, model
        except (ValueError, KeyError) as e:  # class does not support this config
            last_err = e
    raise RuntimeError(f"could not load {model_id}; install transformers from the main branch "
                       f"(pip install -U git+https://github.com/huggingface/transformers). Last error: {last_err}")


def chat_text(tok, messages, add_generation_prompt=True, enable_thinking=False):
    """Apply the chat template; `enable_thinking` is ignored by templates that do not use it."""
    return tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False,
                                   enable_thinking=enable_thinking)


def lora_target_regex(model):
    """Regex selecting every Linear layer of the LANGUAGE model (attention, Gated DeltaNet
    projections and MLP), excluding the vision tower and the output head. Works across
    architectures, so the hybrid Qwen3.5 layers do not need hand-written names."""
    import torch.nn as nn
    leaves = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) or mod.__class__.__name__ in ("Linear4bit", "Linear8bitLt"):
            low = name.lower()
            if any(k in low for k in ("visual", "vision", "lm_head", "mtp", "merger", "patch_embed")):
                continue
            leaves.add(name.split(".")[-1])
    leaves = sorted(leaves)
    return r"^(?!.*(visual|vision|mtp|merger)).*\.(" + "|".join(map(re.escape, leaves)) + r")$", leaves


class HFModel:
    def __init__(self, model_id=DEFAULT_MODEL, load_in_4bit=False, adapter=None,
                 max_new_tokens=300, device_map="auto", enable_thinking=False):
        self.tok, self.model = load_base(model_id, load_in_4bit, device_map)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.enable_thinking = enable_thinking
        self.max_new_tokens = max_new_tokens if not enable_thinking else max(max_new_tokens, 2048)
        self.name = (model_id.split("/")[-1] + ("-4bit" if load_in_4bit else "") + ("-think" if enable_thinking else "")
                     + (f"+{os.path.basename(adapter.rstrip('/'))}" if adapter else ""))

    def generate(self, messages):
        import torch
        text = chat_text(self.tok, messages, enable_thinking=self.enable_thinking)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = out[0, enc["input_ids"].shape[1]:]
        self.last_latency = time.time() - t0
        self.last_tokens = int(new.shape[0])
        raw = self.tok.decode(new, skip_special_tokens=True)
        return strip_thinking(raw, self)


def strip_thinking(raw, holder=None):
    """Remove reasoning blocks so only the hint is scored."""
    thinking = "".join(THINK_RE.findall(raw))
    out = THINK_RE.sub("", raw)
    if "</think>" in out:  # template opened <think> in the prompt; only the close tag is generated
        thinking += out.split("</think>")[0]
        out = out.split("</think>", 1)[1]
    if holder is not None:
        holder.last_thinking_chars = len(thinking)
    return out.strip()


class OpenAIChat:
    def __init__(self, model, base_url=None, api_key=None, max_tokens=400, temperature=0.0, json_mode=False):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
                             api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model, self.max_tokens, self.temperature, self.json_mode = model, max_tokens, temperature, json_mode
        self.name = model.split("/")[-1]

    def generate(self, messages):
        kw = dict(model=self.model, messages=messages, max_tokens=self.max_tokens, temperature=self.temperature)
        if self.json_mode:
            kw["response_format"] = {"type": "json_object"}
        for attempt in range(6):
            try:
                t0 = time.time()
                r = self.client.chat.completions.create(**kw)
                self.last_latency = time.time() - t0
                self.last_tokens = getattr(r.usage, "completion_tokens", None)
                return (r.choices[0].message.content or "").strip()
            except Exception as e:  # rate limits (429), transient errors
                msg = str(e)
                if "response_format" in msg or "json" in msg.lower() and "support" in msg.lower():
                    kw.pop("response_format", None)  # provider without JSON mode: parse_json reads plain text
                    continue
                if attempt == 5 or ("per day" in msg.lower() or "PerDay" in msg):
                    raise  # a daily quota will not recover by waiting
                time.sleep(min(60, 5 * 2 ** attempt))


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        raise RuntimeError(f"Set {name}: in Colab, add it under Secrets (key icon) and allow notebook access")


def api_model(model, provider="gemini", **kw):
    """API back-end with the key read from env or Colab Secrets.
    provider: "gemini" (GEMINI_API_KEY, Google AI Studio) or "openai" (OPENAI_API_KEY)."""
    if provider == "gemini":
        return OpenAIChat(model, base_url=GEMINI_URL, api_key=_secret("GEMINI_API_KEY"), **kw)
    return OpenAIChat(model, api_key=_secret("OPENAI_API_KEY"), **kw)


def parse_json(text):
    """Extract the first JSON object from a model reply."""
    text = text.strip()
    if "```" in text:
        chunks = text.split("```")
        for c in chunks:
            c = c.strip()
            if c.startswith("json"):
                c = c[4:]
            if c.strip().startswith("{"):
                text = c
                break
    start, depth = text.find("{"), 0
    if start < 0:
        raise ValueError("no JSON object found")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON")
