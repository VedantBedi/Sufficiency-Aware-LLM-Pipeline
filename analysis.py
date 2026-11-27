import time
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = FastAPI()

# Allow matrix.html to fetch data locally
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Qwen model locally
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" # Adjust to exact local path
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, 
    torch_dtype=torch.float16, 
    device_map="auto"
)

class QasperQuery(BaseModel):
    question: str
    passages: list[str]
    model_type: str  # "simple-rag", "self-rag", or "sufficiency-aware"

def generate_qwen_response(prompt: str, max_tokens: int = 512) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.0)
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

@app.post("/analyze")
def run_live_analysis(query: QasperQuery):
    start_time = time.time()
    context = "\n".join(query.passages)
    
    # 1. Simple RAG execution
    if query.model_type == "simple-rag":
        prompt = f"Context: {context}\nQuestion: {query.question}\nAnswer directly based on the context."
        answer = generate_qwen_response(prompt)
        status = "Answered"
        rounds = 1

    # 2. Sufficiency-Aware execution 
    elif query.model_type == "sufficiency-aware":
        # Classifier Prompt
        class_prompt = f"Context: {context}\nQuestion: {query.question}\nClassify evidence as SUFFICIENT, INSUFFICIENT, or DISTRIBUTED."
        classification = generate_qwen_response(class_prompt, max_tokens=10).strip().upper()
        
        if "DISTRIBUTED" in classification:
            # Simulate Round 2/3 retrieval & query expansion logic
            status = "Triggered Adaptive Retrieval (k=10/15)"
            answer = "Simulated expansion: Grounded answer after multiple rounds."
            rounds = 3
        elif "INSUFFICIENT" in classification:
            status = "Abstained"
            answer = "Not answerable from this paper."
            rounds = 1
        else:
            status = "Answered (SUFFICIENT)"
            gen_prompt = f"Context: {context}\nQuestion: {query.question}\nAnswer using only the retrieved paragraphs. If unsupported, say there is not enough context."
            answer = generate_qwen_response(gen_prompt)
            rounds = 1
            
    # Mocking standard test metrics for the dashboard output
    end_time = time.time()
    
    return {
        "model": query.model_type,
        "classification_status": status,
        "retrieval_rounds": rounds,
        "generated_answer": answer,
        "execution_time_seconds": round(end_time - start_time, 2),
        "baseline_metrics": {
            "answer_token_f1": 0.151 if query.model_type == "simple-rag" else 0.088,
            "exact_match": 0.043 if query.model_type == "simple-rag" else 0.040,
            "abstention_rate": 0.0 if query.model_type == "simple-rag" else 0.494,
            "evidence_recall": 0.597,
            "hybrid_alpha": 0.7
        }
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)