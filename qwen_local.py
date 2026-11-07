"""Shared local Qwen inference; downloads weights into the project on first use."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "data/cache/huggingface"))
os.environ.setdefault("USE_TF", "0")
DEFAULT_QWEN_MODEL = os.getenv("QWEN_MODEL", "Qwen/Qwen2.5-3B-Instruct")
MODEL_CACHE = PROJECT_ROOT / "data/cache/models"


class LocalQwen:
    def __init__(self, model_name=DEFAULT_QWEN_MODEL, device=None, offline=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Loading {model_name} locally on {self.device}...", flush=True)
        options = dict(cache_dir=str(MODEL_CACHE), local_files_only=offline)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32 if self.device == "cpu" else torch.float16,
            **options,
        ).to(self.device).eval()

    def generate(self, prompt, max_new_tokens=512, labels=None):
        import torch

        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        length = inputs.input_ids.shape[1]
        limit = self.model.config.max_position_embeddings
        if length + max_new_tokens > limit:
            raise ValueError(f"Prompt plus output exceeds the model's {limit}-token context; reduce retrieval k.")
        options = {}
        if labels:
            # Restrict decoding to complete labels, replacing Gemini's enum schema.
            sequences = [self.tokenizer.encode(label, add_special_tokens=False) +
                         [self.tokenizer.eos_token_id] for label in labels]
            def allowed_tokens(batch_id, tokens):
                prefix = tokens[length:].tolist()
                return list({seq[len(prefix)] for seq in sequences
                             if len(seq) > len(prefix) and seq[:len(prefix)] == prefix})
            options["prefix_allowed_tokens_fn"] = allowed_tokens
            max_new_tokens = max(map(len, sequences))
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id, **options,
            )
        answer = self.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()
        if not answer:
            raise RuntimeError("Local Qwen returned an empty response")
        return answer


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_QWEN_MODEL)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    model = LocalQwen(args.model, args.device, args.offline)
    print(model.generate("Reply with exactly: Local Qwen is ready.", max_new_tokens=20))
