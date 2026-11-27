"""Run cross-paper retrieval, local Qwen sufficiency checks, and grounded answering."""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

from classifier import DEFAULT_QWEN_MODEL, SufficiencyClassifier
from generator import ABSTENTION, QwenAnswerGenerator
from retriever import DATA_PATH, SPLITS, HybridRetriever, print_results


def expand_query_with_qwen(
    classifier: SufficiencyClassifier,
    question: str,
    contexts: list[dict[str, Any]],
) -> str:
    classifier._load_model()
    evidence = "\n\n".join(
        str(item.get("content", ""))[:1200] for item in contexts
    )
    system_prompt = (
        "You are an assistant that expands research questions into concise search queries for retrieving "
        "relevant scientific literature. Add relevant technical terms and synonyms grounded in the evidence.\n"
        "Output ONLY the concise search query without quotes, explanations, or preamble."
    )
    user_prompt = (
        f"Original question:\n{question.strip()}\n\n"
        f"Previously retrieved evidence:\n{evidence or '(none)'}\n\n"
        "Expanded query:"
    )

    if classifier.backend == "ollama":
        import json
        import urllib.request
        ollama_host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        url = f"{ollama_host.rstrip('/')}/api/chat"
        payload = {
            "model": classifier.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 64},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        expanded = data.get("message", {}).get("content", "").strip()
        return expanded or question

    import torch
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(classifier._tokenizer, "apply_chat_template"):
        prompt_text = classifier._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt_text = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    inputs = classifier._tokenizer(prompt_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(classifier.device)
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(classifier.device)

    with torch.no_grad():
        output_ids = classifier._model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=classifier._tokenizer.pad_token_id,
            eos_token_id=classifier._tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][input_ids.shape[1]:]
    expanded = classifier._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return expanded or question


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="Question to answer")
    parser.add_argument("--paper-id", help="Optional paper ID that the question concerns")
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--initial-k", type=int, default=5)
    parser.add_argument("--round-k", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument(
        "--model",
        "--qwen-model",
        "--classifier-model",
        dest="model",
        default=DEFAULT_QWEN_MODEL,
        help="Local Qwen model name or path (default: Qwen/Qwen2.5-7B-Instruct or $QWEN_MODEL)",
    )
    parser.add_argument(
        "--gemini-model",
        default=None,
        help=argparse.SUPPRESS,  # Deprecated compatibility flag
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.initial_k < 1 or args.round_k < 1 or not 1 <= args.max_rounds <= 3:
        raise ValueError("initial-k and round-k must be positive; max-rounds must be 1-3")

    classifier = SufficiencyClassifier(
        model_name=args.model,
        device=args.device,
    )
    generator = QwenAnswerGenerator(classifier=classifier)
    retriever = HybridRetriever(DATA_PATH, split=args.split, device=args.device)
    contexts = []

    for round_number in range(1, args.max_rounds + 1):
        k = min(
            len(retriever.paragraphs),
            args.initial_k + args.round_k * (round_number - 1),
        )
        search_query = args.query
        if round_number == 3 and contexts:
            try:
                search_query = expand_query_with_qwen(
                    classifier,
                    args.query,
                    contexts,
                )
                print(f"Qwen-expanded retrieval query: {search_query}")
            except Exception as e:
                print(f"Query expansion skipped ({e}); using original query.")
                search_query = args.query

        contexts = retriever.retrieve(search_query, k=k, alpha=args.alpha)
        cross_paper_count = len({item["paper_id"] for item in contexts})
        print(
            f"\nRetrieval round {round_number}: selected {len(contexts)} top paragraphs "
            f"across {cross_paper_count} papers (k={k})"
        )
        print_results(contexts)
        print(f"Checking context sufficiency with Qwen ({classifier.model_name})...", flush=True)
        classification_started = time.perf_counter()
        classification = classifier.predict(
            args.query, contexts, target_paper_id=args.paper_id
        )
        print(
            f"Qwen classification completed in "
            f"{time.perf_counter() - classification_started:.1f}s"
        )
        state = classification["label"]
        print(f"Classifier state: {state}")

        if state == "SUFFICIENT":
            print("Generating an evidence-grounded answer with Qwen...", flush=True)
            answer_started = time.perf_counter()
            answer = generator.generate(args.query, contexts, args.paper_id)
            print(f"Qwen answer completed in {time.perf_counter() - answer_started:.1f}s")
            print("\nAnswer:")
            print(answer)
            return
        if state == "NOT SUFFICIENT":
            print(f"\nAnswer:\n{ABSTENTION}")
            return
        if state != "INCOMPLETE":
            raise RuntimeError(f"Unexpected classifier state: {state!r}")

    print(f"\nAnswer:\n{ABSTENTION}")


if __name__ == "__main__":
    main()
