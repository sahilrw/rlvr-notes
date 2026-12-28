import csv
import sys
import re

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from passk import pass_at_k

SYSTEM = ("Reason step by step inside <think> </think>. "
          "Then write the final answer on its own line as: Answer: <number>")
N = 16
KS = [1, 2, 4, 8, 16]


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """1.0 if the final number matches the gsm8k answer, else 0.0. answer: list of strings like "72"."""
    rewards = []
    for c, a in zip(completions, answer):
        text = c[0]["content"]
        if "Answer:" not in text:
            rewards.append(0.0)
            continue
        after = text.split("Answer:")[-1].replace(",", "").replace("$", "")
        m = re.search(r"-?\d+(\.\d+)?", after)
        if m is None:
            rewards.append(0.0)
            continue
        rewards.append(1.0 if float(m.group()) == float(a) else 0.0)
    return rewards


def count_correct(model, tok, question, answer) -> int:
    """generate N answers for one question, return how many are correct."""
    messages = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": question}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**ids, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                     repetition_penalty=1.0, max_new_tokens=256, num_return_sequences=N)
    texts = tok.batch_decode(out[:, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    completions = [[{"role": "assistant", "content": t}] for t in texts]
    rewards = correctness_reward(completions, [answer] * N)
    return int(sum(rewards))

def main(model_path, n_questions):
    dtype = torch.float16 if torch.cuda.is_available() else "auto"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    test = load_dataset("openai/gsm8k", "main", split="test").select(range(n_questions))

    totals = {k: 0.0 for k in KS}
    for row in test:
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        c = count_correct(model, tok, row["question"], answer)
        for k in KS:
            totals[k] += pass_at_k(N, c, k)
    averages = {k: totals[k] / len(test) for k in KS}
    print(model_path, averages)
    with open("passk_results.csv", "a", newline="") as f: 
        w = csv.writer(f)
        for k in KS:
            w.writerow([model_path, k, averages[k]])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
