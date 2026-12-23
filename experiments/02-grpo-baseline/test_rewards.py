from rewards import correctness_reward


def c(text):
    return [{"role": "assistant", "content": text}]


def test_rewards():
    completions = [
        c("<think>48/2 = 24, 48 + 24 = 72</think>\nAnswer: 72"),
        c("<think>48 + 48 = 96</think>\nAnswer: 96"),
        c("<think>...</think>\nAnswer: 1,200"),
        c("<think>...</think>\nAnswer: $18"),
        c("<think>it's 72 i think</think>"),
        c("<think>...</think>\nAnswer: 72."),
        c("<think>...</think>\nAnswer: 72 apples"),
        c("<think>...</think>\nAnswer: 72.00"),
        c("<think>...</think>\nAnswer: 72\nhope that helps!"),
        c("<think>...</think>\nAnswer: seventy-two"),
    ]
    answers = ["72", "72", "1200", "18", "72", "72", "72", "72", "72", "72"]
    assert correctness_reward(completions, answers) == [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
