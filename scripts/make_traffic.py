"""Generate the synthetic toy traffic file used by `make eval` and `make chaos`.

Every line is one chat request with the labels the replay needs: `expected` answer, `difficulty`
(easy/hard), the `group` it belongs to (paraphrases share a group and an answer), the tenant key
and a time offset `t` in seconds. Popular groups repeat, so the cache has something to hit, and
easy questions differ by one word ("capital of France" vs "capital of Spain"), so a loose semantic
threshold produces measurable false hits.

    uv run --no-sync python scripts/make_traffic.py --out evals/traffic/toy.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

CAPITALS = {
    "France": "Paris", "Spain": "Madrid", "Italy": "Rome", "Germany": "Berlin",
    "Portugal": "Lisbon", "Japan": "Tokyo", "Kenya": "Nairobi", "Peru": "Lima",
    "Canada": "Ottawa", "Egypt": "Cairo", "Norway": "Oslo", "Chile": "Santiago",
    "Indonesia": "Jakarta", "Vietnam": "Hanoi", "Poland": "Warsaw", "Ghana": "Accra",
}  # fmt: skip

CAPITAL_TEMPLATES = [
    "What is the capital of {x}?",
    "what's the capital of {x}",
    "Name the capital city of {x}.",
    "Capital of {x}?",
]

SUMS = [(17, 25), (48, 37), (123, 456), (91, 9), (64, 36), (250, 175), (39, 44), (500, 501)]

SUM_TEMPLATES = [
    "What is {a} + {b}?",
    "what is {a} plus {b}",
    "Add {a} and {b}.",
    "Compute {a}+{b}",
]

HARD_TOPICS = [
    ("TCP slows down after packet loss", "how QUIC handles loss"),
    ("B-trees suit disk-based databases", "LSM trees"),
    ("gradient descent can get stuck on plateaus", "second-order methods"),
    ("consensus needs a majority quorum", "leaderless replication"),
    ("caches use LRU eviction", "LFU and ARC"),
    ("the CAP theorem forces a choice under partitions", "PACELC"),
    ("transformers need positional encodings", "recurrent networks"),
    ("garbage collectors pause programs", "reference counting"),
    ("hash tables degrade under collisions", "balanced search trees"),
    ("idempotency keys matter for payment APIs", "exactly-once delivery"),
    ("Bloom filters give false positives but no false negatives", "cuckoo filters"),
    ("database indexes slow down writes", "covering indexes"),
    ("batch normalization speeds up training", "layer normalization"),
    ("rate limiters use token buckets", "sliding window counters"),
    ("vector clocks detect concurrent updates", "hybrid logical clocks"),
    ("dropout reduces overfitting", "weight decay"),
]

HARD_TEMPLATES = [
    "Explain step by step why {topic}, then compare it with {other}. "
    "Cover the trade-offs, the failure modes, and when you would pick each in production.",
    "Can you walk me through why {topic}? I also need a comparison with {other}, including "
    "trade-offs, typical failure modes, and a recommendation for a production system.",
    "Please analyze why {topic} and contrast that with {other}. Give the trade-offs, how each "
    "one fails, and which one you would choose for a production service and why.",
]

TENANTS = [("demo-key-team-a", 0.45), ("demo-key-team-b", 0.45), ("demo-key-team-c", 0.10)]


def build_groups() -> list[dict]:
    groups = []
    for country, capital in CAPITALS.items():
        groups.append(
            {
                "group": f"capital-{country.lower()}",
                "difficulty": "easy",
                "expected": capital,
                "prompts": [t.format(x=country) for t in CAPITAL_TEMPLATES],
            }
        )
    for a, b in SUMS:
        groups.append(
            {
                "group": f"sum-{a}-{b}",
                "difficulty": "easy",
                "expected": str(a + b),
                "prompts": [t.format(a=a, b=b) for t in SUM_TEMPLATES],
            }
        )
    for i, (topic, other) in enumerate(HARD_TOPICS):
        groups.append(
            {
                "group": f"hard-{i:02d}",
                "difficulty": "hard",
                "expected": f"essay-{i:02d}",
                "prompts": [t.format(topic=topic, other=other) for t in HARD_TEMPLATES],
            }
        )
    return groups


def generate(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = build_groups()
    rng.shuffle(groups)
    # Zipf-like popularity: a few groups are asked often, most rarely.
    weights = [1 / (rank + 1) ** 0.9 for rank in range(len(groups))]
    keys, key_weights = zip(*TENANTS, strict=True)
    lines, t = [], 0.0
    for i in range(n):
        g = rng.choices(groups, weights)[0]
        variant = 0 if rng.random() < 0.5 else rng.randrange(len(g["prompts"]))
        t += round(rng.uniform(0.2, 0.8), 3)
        lines.append(
            {
                "id": f"r{i:04d}",
                "t": round(t, 3),
                "api_key": rng.choices(keys, key_weights)[0],
                "group": g["group"],
                "difficulty": g["difficulty"],
                "expected": g["expected"],
                "variant": variant,
                "messages": [{"role": "user", "content": g["prompts"][variant]}],
            }
        )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("evals/traffic/toy.jsonl"))
    parser.add_argument("-n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    lines = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(line) + "\n" for line in lines))
    hard = sum(line["difficulty"] == "hard" for line in lines)
    print(f"wrote {len(lines)} requests ({hard} hard) to {args.out}")


if __name__ == "__main__":
    main()
