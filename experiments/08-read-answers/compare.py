import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append("../07-pass-at-k")
from eval import SYSTEM, correctness_reward

MODELS = {"base": "Qwen/Qwen2.5-0.5B-Instruct",
          "trained": sys.argv[1]}
N_QUESTIONS = int(sys.argv[2]) if len(sys.argv) > 2 else 5

test = load_dataset("openai/gsm8k", "main", split="test").select(range(N_QUESTIONS))
answers = {}
for name, path in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path).eval()
    answers[name] = []
    for row in test:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        out = model.generate(**ids, do_sample=False, repetition_penalty=1.0, max_new_tokens=256)
        answers[name].append(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))

for i, row in enumerate(test):
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    print(f"\n{'=' * 80}\nQ{i + 1}: {row['question']}\ncorrect answer: {gold}")
    for name in MODELS:
        text = answers[name][i]
        r = correctness_reward([[{"content": text}]], [gold])[0]
        print(f"\n--- {name} ({'right' if r else 'wrong'}, {len(text.split())} words)\n{text}")
