import re

# the model is prompted to end with a line like "Answer: 42"
# completions arrive as chat messages: completion[0]["content"] is the text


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
