import os
from functools import cache
from pathlib import Path

import torch
import transformers.integrations.sdpa_attention as sdpa_attention
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sdpa_attention.use_gqa_in_sdpa = lambda *args: False

MODELS = {
    "qwen2.5-1.5b": ("Qwen2.5-1.5B-Instruct", False),
    "qwen2.5-7b": ("Qwen2.5-7B-Instruct", True),
}
MODEL = os.environ.get("QWEN_MODEL", "qwen2.5-1.5b")
MODEL_DIR = Path(__file__).parent / MODELS[MODEL][0]
CONTEXT_WINDOW = 32768
MAX_NEW_TOKENS = 512
NO_CONTEXT = "No context provided."
SYSTEM = (
    "You are a financial analyst. Answer the question using the company's financial documents. "
    "You may show brief working, then end with one final line in the form:\n"
    "Answer: <the number or short answer, with at most one sentence of reason>"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)


def prompt_ids(context, question):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)


def prompt_len(context, question):
    return prompt_ids(context, question)["input_ids"].shape[1]


def fit_context(texts, question, window=CONTEXT_WINDOW):
    limit = window - MAX_NEW_TOKENS
    budget = limit - prompt_len("", question)
    ids, ends = [], []
    for text in texts:
        ids += tokenizer(text + "\n\n", add_special_tokens=False)["input_ids"]
        ends.append(len(ids))
        if len(ids) >= budget:
            break
    ids = ids[:budget]
    context = tokenizer.decode(ids).strip()
    while prompt_len(context, question) > limit:
        ids = ids[:-16]
        context = tokenizer.decode(ids).strip()
    return context, sum(end <= len(ids) for end in ends)


@cache
def model():
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16) if MODELS[MODEL][1] else None
    return AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float16, device_map="cuda", attn_implementation="sdpa", quantization_config=quantization)


def generate(context, question, temperature=0.0, seed=0):
    m = model()
    inputs = prompt_ids(context, question).to(m.device)
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    torch.manual_seed(seed)
    output = m.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, top_p=1.0, top_k=0, repetition_penalty=1.0, **sampling)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
