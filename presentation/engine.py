#!/usr/bin/env python3
"""Shared engine for the benchmark and the live search console.

Five question-answering systems run over the SAME QASPER paragraph corpus, the SAME hybrid index
(BGE-small + BM25, used by every system except DPR) and the SAME local LLM (Qwen, loaded once):

  ours         Sufficiency-aware pipeline (main.py): hybrid retrieval, 3-way Qwen sufficiency classifier,
               re-retrieval k = 5 -> 10 -> 15 with Qwen query expansion in round 3, grounded answer or abstain.
  simple_rag   Retrieve-then-generate (Lewis et al., 2020): hybrid top-5 -> grounded answer; refusal only if the
               generator itself says there is not enough context.
  self_rag     Self-RAG inference procedure (Asai et al., 2024; github.com/AkariAsai/self-rag, run_short_form.py):
               retrieve-or-not decision, one candidate answer per retrieved passage, reflection scores
               ISREL / ISSUP / ISUSE from the critic's token probabilities, segment score
               w_rel*rel + w_sup*sup + w_use*use (repo defaults 1.0 / 1.0 / 0.5), best candidate wins.
               The fine-tuned selfrag_llama2 checkpoints are 7B/13B Llama-2 models; here the same Qwen plays
               generator and critic, prompted for each reflection token.
  suff_context Sufficient Context (Joren et al., ICLR 2025; github.com/hljoren/sufficientcontext): sufficient-context
               autorater on (question, context) + self-rated confidence P(True); selective generation combines the
               two signals (logistic regression fitted in benchmark_metrics.py; fixed rule in the live console).
  dpr          Dense Passage Retrieval (Karpukhin et al., 2020; github.com/facebookresearch/DPR): DPR question and
               context encoders retrieve the top-5 paragraphs, the DPR extractive reader selects the answer span.
               DPR has no abstention mechanism, so it always answers.

Every system returns the same record (see `Result`) and can stream events (retrieval hits, judgements,
answer tokens) through an `emit` callback, which the live console turns into the on-screen trace.
"""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "main.py").exists() else HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SYSTEMS = ("ours", "simple_rag", "self_rag", "suff_context", "dpr")
LABELS = {
    "ours": "Ours (sufficiency-aware)",
    "simple_rag": "Simple RAG",
    "self_rag": "Self-RAG",
    "suff_context": "Sufficient Context",
    "dpr": "DPR",
}
ABSTAIN_RE = re.compile(r"not enough context|cannot be answered|can ?not answer|no (relevant )?information|unanswerable"
                        r"|does not (contain|provide|mention)|insufficient (context|evidence|information)", re.I)
SELFRAG_W = {"rel": 1.0, "sup": 1.0, "use": 0.5}      # self-rag run_short_form.py defaults
SELFRAG_RETRIEVE_THRESHOLD = 0.2                         # self-rag adaptive retrieval threshold
Emit = Callable[[dict], None]


def _noop(_: dict) -> None:
    pass


def is_abstention(text: str) -> bool:
    return bool(ABSTAIN_RE.search(text or ""))


# --------------------------------------------------------------------------------------------- LLM wrapper
class LLM:
    """Thin wrapper over the pipeline's Qwen (transformers or ollama backend, as configured for main.py)."""

    def __init__(self, classifier):
        self.clf = classifier
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.clf.model_name

    def _prompt(self, system: str, user: str) -> str:
        self.clf._load_model()
        tok = self.clf._tokenizer
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if hasattr(tok, "apply_chat_template"):
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"

    def chat(self, system: str, user: str, max_new_tokens: int = 160, on_text: Callable[[str], None] | None = None) -> str:
        """Greedy generation; streams text pieces through on_text when given."""
        with self._lock:
            self.calls += 1
            if getattr(self.clf, "backend", "transformers") == "ollama":
                return self._chat_ollama(system, user, max_new_tokens, on_text)
            import torch
            from transformers import TextIteratorStreamer
            prompt = self._prompt(system, user)
            tok, model, dev = self.clf._tokenizer, self.clf._model, self.clf.device
            enc = tok(prompt, return_tensors="pt")
            kw = dict(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev),
                      max_new_tokens=max_new_tokens, do_sample=False,
                      pad_token_id=tok.pad_token_id or tok.eos_token_id, eos_token_id=tok.eos_token_id)
            if on_text is None:
                with torch.no_grad():
                    out = model.generate(**kw)
                return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            th = threading.Thread(target=lambda: _nograd(model.generate, streamer=streamer, **kw), daemon=True)
            th.start()
            parts = []
            for piece in streamer:
                if piece:
                    parts.append(piece)
                    on_text(piece)
            th.join()
            return "".join(parts).strip()

    def _chat_ollama(self, system, user, max_new_tokens, on_text):
        import json
        import urllib.request
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        body = {"model": self.clf.model_name, "stream": bool(on_text),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": 0.0, "num_predict": max_new_tokens}}
        req = urllib.request.Request(host + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            if not on_text:
                return json.loads(r.read().decode()).get("message", {}).get("content", "").strip()
            parts = []
            for line in r:
                if line.strip():
                    piece = json.loads(line).get("message", {}).get("content", "")
                    if piece:
                        parts.append(piece)
                        on_text(piece)
            return "".join(parts).strip()

    def option_probs(self, system: str, user: str, options: list[str]) -> dict[str, float]:
        """Probability of each option as the model's next answer, from the first-token logits (one forward pass).

        This is how Self-RAG reads its reflection tokens and how P(True) is computed in Sufficient Context:
        a soft score from the model's own distribution, not a parsed free-text answer."""
        with self._lock:
            self.calls += 1
            if getattr(self.clf, "backend", "transformers") == "ollama":
                text = self._chat_ollama(system, user, 8, None).lower()
                hit = [o for o in options if text.startswith(o.lower())] or [o for o in options if o.lower() in text]
                return {o: (1.0 if hit and o == hit[0] else 0.0) for o in options}
            import torch
            tok, model, dev = self.clf._tokenizer, self.clf._model, self.clf.device
            enc = tok(self._prompt(system, user), return_tensors="pt")
            with torch.no_grad():
                logits = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits[0, -1]
            lp = torch.log_softmax(logits.float(), dim=-1)
            first = {}
            for o in options:
                ids = tok.encode(o, add_special_tokens=False)
                first[o] = ids[0]
            if len(set(first.values())) < len(options):          # ambiguous first tokens: fall back to generation
                text = tok.decode(model.generate(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev),
                                                 max_new_tokens=6, do_sample=False)[0][enc["input_ids"].shape[1]:],
                                  skip_special_tokens=True).strip().lower()
                return {o: (1.0 if text.startswith(o.lower()) else 0.0) for o in options}
            raw = {o: math.exp(float(lp[i])) for o, i in first.items()}
            z = sum(raw.values()) or 1.0
            return {o: v / z for o, v in raw.items()}


def _nograd(fn, **kw):
    import torch
    with torch.no_grad():
        fn(**kw)


# --------------------------------------------------------------------------------------------- DPR
class DPR:
    """facebook/DPR: dual-encoder retrieval + extractive reader (HuggingFace ports of the official checkpoints)."""
    Q = os.environ.get("DPR_QUESTION_ENCODER", "facebook/dpr-question_encoder-single-nq-base")
    C = os.environ.get("DPR_CTX_ENCODER", "facebook/dpr-ctx_encoder-single-nq-base")
    R = os.environ.get("DPR_READER", "facebook/dpr-reader-single-nq-base")

    def __init__(self, paragraphs: list[dict], paper_indices: dict[str, list[int]], device: str = "cpu", cache: Path | None = None):
        import torch
        from transformers import (DPRContextEncoder, DPRContextEncoderTokenizerFast, DPRQuestionEncoder,
                                  DPRQuestionEncoderTokenizerFast, DPRReader, DPRReaderTokenizerFast)
        self.torch = torch
        self.dev = device if device in ("cpu", "cuda", "mps") else "cpu"
        self.qt = DPRQuestionEncoderTokenizerFast.from_pretrained(self.Q)
        self.qe = DPRQuestionEncoder.from_pretrained(self.Q).to(self.dev).eval()
        self.ct = DPRContextEncoderTokenizerFast.from_pretrained(self.C)
        self.ce = DPRContextEncoder.from_pretrained(self.C).to(self.dev).eval()
        self.rt = DPRReaderTokenizerFast.from_pretrained(self.R)
        self.rd = DPRReader.from_pretrained(self.R).to(self.dev).eval()
        self.paragraphs, self.paper_indices = paragraphs, paper_indices
        self.cache = cache
        self.emb = {}                       # global paragraph index -> vector (numpy), filled lazily
        if cache and cache.exists():
            import numpy as np
            d = np.load(cache)
            self.emb = {int(i): v for i, v in zip(d["idx"], d["vec"])}

    def save(self):
        if self.cache and self.emb:
            import numpy as np
            idx = sorted(self.emb)
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache, idx=np.asarray(idx), vec=np.stack([self.emb[i] for i in idx]))

    def _encode_ctx(self, idx: list[int]):
        todo = [i for i in idx if i not in self.emb]
        for s in range(0, len(todo), 32):
            b = todo[s:s + 32]
            enc = self.ct([self.paragraphs[i]["section"] or "" for i in b], [self.paragraphs[i]["content"] for i in b],
                          truncation=True, max_length=256, padding=True, return_tensors="pt").to(self.dev)
            with self.torch.no_grad():
                v = self.ce(**enc).pooler_output.float().cpu().numpy()
            for i, vec in zip(b, v):
                self.emb[i] = vec

    def retrieve(self, question: str, k: int = 5, paper_id: str | None = None) -> list[dict]:
        import numpy as np
        idx = self.paper_indices.get(str(paper_id), []) if paper_id else list(range(len(self.paragraphs)))
        self._encode_ctx(idx)
        enc = self.qt(question, return_tensors="pt", truncation=True, max_length=64).to(self.dev)
        with self.torch.no_grad():
            q = self.qe(**enc).pooler_output.float().cpu().numpy()[0]
        M = np.stack([self.emb[i] for i in idx])
        s = M @ q
        top = np.argsort(-s)[:k]
        return [{"rank": r + 1, **self.paragraphs[idx[j]], "score": float(s[j]), "dense_score": float(s[j]), "bm25_score": 0.0}
                for r, j in enumerate(top)]

    def read(self, question: str, ctx: list[dict], max_answer_len: int = 30) -> tuple[str, float, int]:
        """Best span over the retrieved passages: passage chosen by relevance logit, span by start+end logits."""
        cut = lambda t, n: " ".join(str(t).split()[:n])          # BERT reader: keep question + title + text well under 512 tokens
        enc = self.rt(questions=[cut(question, 40)] * len(ctx), titles=[cut(c["section"] or "", 12) for c in ctx],
                      texts=[cut(c["content"], 220) for c in ctx], padding=True, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.rd(**enc)
        rel = out.relevance_logits.float().cpu()
        best = (-1e9, "", 0.0, 0)
        for p in rel.argsort(descending=True)[:3].tolist():
            ids = enc["input_ids"][p].cpu().tolist()
            seps = [i for i, t in enumerate(ids) if t == self.rt.sep_token_id]
            start0 = seps[1] + 1 if len(seps) > 1 else 1             # passage text starts after question [SEP] title [SEP]
            st, en = out.start_logits[p].float().cpu(), out.end_logits[p].float().cpu()
            n = int(enc["attention_mask"][p].sum())
            for i in range(start0, n - 1):
                for j in range(i, min(i + max_answer_len, n - 1)):
                    sc = float(st[i] + en[j]) + float(rel[p])
                    if sc > best[0]:
                        best = (sc, self.rt.decode(ids[i:j + 1], skip_special_tokens=True), float(rel[p]), p)
        return best[1].strip(), best[2], best[3]


# --------------------------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, split: str = "test", device: str | None = None, with_dpr: bool = True, dpr_cache: Path | None = None):
        from classifier import SufficiencyClassifier
        from retriever import DATA_PATH, HybridRetriever
        self.retriever = HybridRetriever(DATA_PATH, split=split, device=device)
        self.clf = SufficiencyClassifier(device=device)
        self.llm = LLM(self.clf)
        self.split = split
        self.device = device or getattr(self.clf, "device", "cpu")
        self._dpr = None
        self._with_dpr = with_dpr
        self._dpr_cache = dpr_cache or (ROOT / "data" / "cache" / f"dpr_ctx_{split}.npz")

    @property
    def dpr(self) -> DPR:
        if self._dpr is None:
            if not self._with_dpr:
                raise RuntimeError("DPR disabled")
            self._dpr = DPR(self.retriever.paragraphs, self.retriever.paper_indices, self.device, self._dpr_cache)
        return self._dpr

    # ---- shared helpers
    def _hits(self, query, k, paper_id, alpha=0.7):
        return self.retriever.retrieve(query, k=k, alpha=alpha, paper_id=paper_id)

    @staticmethod
    def _view(hits):
        return [{"rank": h["rank"], "paper_id": h["paper_id"], "para_id": h["para_id"], "section": h["section"],
                 "score": round(h["score"], 4), "dense": round(h.get("dense_score", 0.0), 4), "bm25": round(h.get("bm25_score", 0.0), 3),
                 "text": h["content"]} for h in hits]

    def _answer(self, question, ctx, paper_id, emit: Emit, max_new_tokens):
        from generator import SYSTEM_PROMPT, build_prompt
        emit({"t": "gen_start"})
        return self.llm.chat(SYSTEM_PROMPT, build_prompt(question, ctx, paper_id), max_new_tokens,
                             on_text=(lambda s: emit({"t": "token", "text": s})) if emit is not _noop else None)

    # ---- systems
    def run(self, system: str, question: str, paper_id: str | None = None, emit: Emit = _noop, max_new_tokens: int = 160) -> dict:
        fn = {"ours": self.ours, "simple_rag": self.simple_rag, "self_rag": self.self_rag,
              "suff_context": self.suff_context, "dpr": self.dpr_qa}[system]
        c0, t0 = self.llm.calls, time.perf_counter()
        emit({"t": "start", "system": system, "label": LABELS[system], "question": question, "paper_id": paper_id, "llm": self.llm.name})
        r = fn(question, paper_id, emit, max_new_tokens)
        r.update(system=system, question=question, paper_id=paper_id, latency_s=round(time.perf_counter() - t0, 3),
                 llm_calls=self.llm.calls - c0)
        r["abstained"] = bool(r.get("abstained")) or (system != "dpr" and is_abstention(r.get("answer", "")))
        emit({"t": "done", "result": {k: v for k, v in r.items() if k != "contexts"}})
        return r

    def ours(self, q, pid, emit, mnt):
        from main import expand_query_with_qwen
        ctx, rounds, labels, query, fallbacks = [], [], [], q, 0
        for rnd in (1, 2, 3):
            k = 5 + 5 * (rnd - 1)
            if rnd == 3 and ctx:
                query = expand_query_with_qwen(self.clf, q, ctx)
                emit({"t": "expand", "query": query})
            ctx = self._hits(query, k, pid)
            rounds.append([h["para_id"] for h in ctx])
            emit({"t": "retrieve", "round": rnd, "k": k, "query": query, "hits": self._view(ctx)})
            self.llm.calls += 1
            try:
                lab = self.clf.predict(q, ctx, target_paper_id=pid)["label"]
            except RuntimeError:              # invalid free-text label: score the same prompt over the three labels
                from classifier import SYSTEM_PROMPT as CSYS, format_prompt
                pr = self.llm.option_probs(CSYS, format_prompt(q, ctx, pid), ["SUFFICIENT", "INCOMPLETE", "NOT SUFFICIENT"])
                lab = max(pr, key=pr.get)
                fallbacks += 1
            labels.append(lab)
            emit({"t": "judge", "kind": "sufficiency", "round": rnd, "label": lab})
            if lab == "SUFFICIENT":
                ans = self._answer(q, ctx, pid, emit, mnt)
                return dict(answer=ans, abstained=False, label=lab, labels=labels, rounds=rnd, retrieved=rounds, contexts=ctx,
                            label_fallback=fallbacks)
            if lab == "NOT SUFFICIENT":
                break
        from generator import ABSTENTION
        emit({"t": "token", "text": ABSTENTION})
        return dict(answer=ABSTENTION, abstained=True, label=labels[-1], labels=labels, rounds=len(rounds), retrieved=rounds, contexts=ctx,
                    label_fallback=fallbacks)

    def simple_rag(self, q, pid, emit, mnt):
        ctx = self._hits(q, 5, pid)
        emit({"t": "retrieve", "round": 1, "k": 5, "query": q, "hits": self._view(ctx)})
        ans = self._answer(q, ctx, pid, emit, mnt)
        return dict(answer=ans, abstained=is_abstention(ans), label="ANSWER", rounds=1, retrieved=[[h["para_id"] for h in ctx]], contexts=ctx)

    # Self-RAG reflection prompts: one per reflection token type, read as next-token probabilities.
    _CRITIC = "You are a strict critic for a research-paper question answering system. Reply with exactly one of the allowed words."

    def self_rag(self, q, pid, emit, mnt):
        p_ret = self.llm.option_probs(self._CRITIC, f"Question: {q}\n\nTo answer this question about a research paper, is it necessary to "
                                      "retrieve passages from the paper? Allowed: Yes, No", ["Yes", "No"])["Yes"]
        emit({"t": "judge", "kind": "retrieve_token", "label": "[Retrieval]" if p_ret > SELFRAG_RETRIEVE_THRESHOLD else "[No Retrieval]", "p": round(p_ret, 3)})
        if p_ret <= SELFRAG_RETRIEVE_THRESHOLD:
            ans = self._answer(q, [], pid, emit, mnt)
            return dict(answer=ans, abstained=is_abstention(ans), label="NO_RETRIEVAL", rounds=0, retrieved=[[]], contexts=[])
        ctx = self._hits(q, 5, pid)
        emit({"t": "retrieve", "round": 1, "k": 5, "query": q, "hits": self._view(ctx)})
        from generator import SYSTEM_PROMPT, build_prompt
        cands = []
        for h in ctx:
            y = self.llm.chat(SYSTEM_PROMPT, build_prompt(q, [h], pid), mnt)
            passage = f"[section: {h['section']}] {h['content']}"
            rel = self.llm.option_probs(self._CRITIC, f"Question: {q}\n\nPassage: {passage}\n\nIs the passage relevant to the question? "
                                        "Allowed: Relevant, Irrelevant", ["Relevant", "Irrelevant"])
            sup = self.llm.option_probs(self._CRITIC, f"Question: {q}\n\nPassage: {passage}\n\nAnswer: {y}\n\nIs the answer supported by the "
                                        "passage? Allowed: Fully, Partially, No", ["Fully", "Partially", "No"])
            use = self.llm.option_probs(self._CRITIC, f"Question: {q}\n\nAnswer: {y}\n\nRate how useful the answer is for the question on a "
                                        "scale of 1 to 5. Allowed: 1, 2, 3, 4, 5", ["1", "2", "3", "4", "5"])
            s_rel = rel["Relevant"]
            s_sup = sup["Fully"] + 0.5 * sup["Partially"]
            s_use = sum(w * use[str(i)] for i, w in zip(range(1, 6), (-1.0, -0.5, 0.0, 0.5, 1.0)))
            score = SELFRAG_W["rel"] * s_rel + SELFRAG_W["sup"] * s_sup + SELFRAG_W["use"] * s_use
            c = dict(para_id=h["para_id"], answer=y, isrel=round(s_rel, 3), issup=round(s_sup, 3), isuse=round(s_use, 3), score=round(score, 3))
            cands.append(c)
            emit({"t": "judge", "kind": "selfrag_candidate", **c, "section": h["section"]})
        best = max(cands, key=lambda c: c["score"])
        # Abstain when no candidate is judged both relevant and at least partially supported.
        ok = [c for c in cands if c["isrel"] > 0.5 and c["issup"] > 0.5]
        abst = not ok or is_abstention(best["answer"])
        from generator import ABSTENTION
        ans = ABSTENTION if abst else best["answer"]
        emit({"t": "token", "text": ans})
        return dict(answer=ans, abstained=abst, label="SUPPORTED" if ok else "UNSUPPORTED", rounds=1, retrieved=[[h["para_id"] for h in ctx]],
                    candidates=cands, best_para=best["para_id"], contexts=ctx)

    _AUTORATER = ("You are an expert evaluator. Decide whether the CONTEXT is sufficient to answer the QUESTION. The context is "
                  "sufficient if it contains all the information needed to give a definitive answer (even if that answer might be "
                  "wrong or the question is ambiguous). It is insufficient if any necessary information is missing or the context "
                  "is unrelated. Reply with exactly one word: Sufficient or Insufficient.")

    def suff_context(self, q, pid, emit, mnt):
        ctx = self._hits(q, 5, pid)
        emit({"t": "retrieve", "round": 1, "k": 5, "query": q, "hits": self._view(ctx)})
        joined = "\n\n".join(f"[{i}] {c['content']}" for i, c in enumerate(ctx, 1))
        p_suff = self.llm.option_probs(self._AUTORATER, f"QUESTION: {q}\n\nCONTEXT:\n{joined}\n\nSufficient or Insufficient?",
                                       ["Sufficient", "Insufficient"])["Sufficient"]
        emit({"t": "judge", "kind": "autorater", "label": "SUFFICIENT" if p_suff >= 0.5 else "INSUFFICIENT", "p": round(p_suff, 3)})
        ans = self._answer(q, ctx, pid, _noop, mnt)
        p_true = self.llm.option_probs("You check answers to questions about research papers. Reply with exactly one word: True or False.",
                                       f"Question: {q}\n\nContext:\n{joined}\n\nProposed answer: {ans}\n\nIs the proposed answer correct? "
                                       "True or False", ["True", "False"])["True"]
        emit({"t": "judge", "kind": "confidence", "p": round(p_true, 3)})
        # Live rule (benchmark_metrics.py refits this as a logistic regression on the benchmark sample):
        # generate when the autorater says sufficient, or when the model is confident in its answer.
        keep = (p_suff >= 0.5 or p_true >= 0.5) and not is_abstention(ans)
        from generator import ABSTENTION
        out = ans if keep else ABSTENTION
        emit({"t": "gen_start"})
        emit({"t": "token", "text": out})
        return dict(answer=out, draft=ans, abstained=not keep, label="SUFFICIENT" if p_suff >= 0.5 else "INSUFFICIENT", p_suff=round(p_suff, 4),
                    p_true=round(p_true, 4), rounds=1, retrieved=[[h["para_id"] for h in ctx]], contexts=ctx)

    def dpr_qa(self, q, pid, emit, mnt):
        ctx = self.dpr.retrieve(q, 5, pid)
        emit({"t": "retrieve", "round": 1, "k": 5, "query": q, "retriever": "DPR", "hits": self._view(ctx)})
        span, rel, p = self.dpr.read(q, ctx)
        emit({"t": "judge", "kind": "dpr_reader", "label": f"span from passage #{p + 1}", "p": round(rel, 3)})
        emit({"t": "gen_start"})
        emit({"t": "token", "text": span or "(no span)"})
        return dict(answer=span, abstained=False, label="ANSWER", rounds=1, retrieved=[[h["para_id"] for h in ctx]], reader_passage=p + 1, contexts=ctx)

    # ---- retrieval-only rankings (no LLM): used for Recall@k / MRR over every test question
    def ranking(self, retriever: str, question: str, paper_id: str | None, k: int = 15) -> list:
        if retriever == "dpr":
            return [h["para_id"] for h in self.dpr.retrieve(question, k, paper_id)]
        alpha = {"bm25": 0.0, "bge": 1.0, "hybrid": 0.7}[retriever]
        return [h["para_id"] for h in self.retriever.retrieve(question, k=k, alpha=alpha, paper_id=paper_id)]
