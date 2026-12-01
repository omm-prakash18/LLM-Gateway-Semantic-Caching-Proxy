"""Training data for the complexity router.

Label semantics: 0 = a small (8B-class) model answers this as well as a frontier model;
                 1 = it needs a stronger model.

Production labels come from traffic: sample prompts, answer with both tiers, and have a judge
decide whether the small answer is as good (see ARCHITECTURE.md, "Semantic router"). Export them as
JSONL lines ``{"prompt": "...", "label": 0|1}`` (or ``"messages": [...]`` instead of ``prompt``)
and pass ``--data``.

Until such data exists, ``synthetic_examples`` generates a seed set from templates. Every example
carries its template id as ``group`` so evaluation can hold out whole templates: test prompts then
come from phrasings the model has never seen, which measures generalization instead of template
memorization.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

COUNTRIES = ["France", "Japan", "Brazil", "Kenya", "Canada", "India", "Norway", "Peru", "Egypt", "Vietnam"]
TERMS = ["photosynthesis", "inflation", "latency", "a mutex", "an API", "entropy", "a hash map", "GDP",
         "a vaccine", "machine learning"]
PHRASES = ["good morning", "thank you very much", "where is the station", "I love coffee",
           "see you tomorrow", "how much does it cost"]
LANGS = ["Spanish", "French", "German", "Japanese", "Italian", "Hindi"]
REVIEWS = ["The battery died after two days.", "Absolutely love it, works perfectly!",
           "Delivery was late but the product is fine.", "Worst purchase I have made this year.",
           "Great value for the price."]
TOPICS = ["a URL shortener", "a ride-sharing backend", "a real-time chat system", "a payment ledger",
          "a news feed", "a video transcoding pipeline", "a distributed rate limiter", "a search engine"]
LANGS_CODE = ["Python", "Go", "Rust", "TypeScript", "Java"]
BUGS = [
    "```python\ndef avg(xs):\n    return sum(xs) / len(xs)\n\nprint(avg([]))\n```",
    "```go\nfor i := 0; i < len(items); i++ {\n    go func() { process(items[i]) }()\n}\n```",
    "```js\nconst total = items.reduce((a, b) => a + b.price);\n```",
    "```sql\nSELECT user_id, COUNT(*) FROM orders WHERE created_at > NOW() - 7 GROUP BY 1;\n```",
]
PAIRS = [("PostgreSQL", "MongoDB"), ("Kafka", "RabbitMQ"), ("REST", "gRPC"), ("monoliths", "microservices"),
         ("TCP", "QUIC"), ("B-trees", "LSM trees")]

SIMPLE_TEMPLATES = [
    "What is the capital of {country}?",
    "capital of {country}?",
    "Define {term}.",
    "What does {term} mean? One sentence please.",
    "Translate '{phrase}' into {lang}.",
    "How do you say '{phrase}' in {lang}?",
    "Is this review positive or negative: \"{review}\"",
    "Classify the sentiment of: {review}",
    "Convert {n} kilometers to miles.",
    "What is {a} plus {b}?",
    "Fix the grammar: 'he go to school every days'",
    "Give me a synonym for 'happy'.",
    "Extract the email address from: 'Contact jane.doe@example.com for details.'",
    "Who wrote Romeo and Juliet?",
    "What year did World War II end?",
    "Rephrase this more politely: 'send me the file now'",
    "Spell 'necessary' backwards.",
    "Yes or no: is {country} in Europe?",
    "What is the abbreviation for kilogram?",
    "Summarize this sentence in five words: '{review}'",
    "hi! how are you today?",
    "What's the boiling point of water in Fahrenheit?",
]

COMPLEX_TEMPLATES = [
    "Design {topic} that handles 100k requests per second. Explain the data model, the scaling "
    "strategy, failure modes, and the trade-offs you would make.",
    "Compare {x} and {y} in depth for a write-heavy workload. Analyze consistency, latency, "
    "operational cost and failure recovery, then recommend one with justification.",
    "Debug this code and explain step by step why it fails, then propose a fix:\n{bug}",
    "Implement an LRU cache in {lang_code} with O(1) get and put, include tests and explain the "
    "complexity of each operation.",
    "Prove that the square root of 2 is irrational, and explain each step of the proof.",
    "A train leaves at 9:40 going 72 km/h and another leaves at 10:15 going 90 km/h on the same "
    "track. When and where does the second catch up? Show your reasoning.",
    "Write a detailed migration plan to move {topic} from a single region to multi-region "
    "active-active, including rollout steps, risks and how to validate each phase.",
    "Analyze the time and space complexity of quicksort versus mergesort and explain when each "
    "is preferable in practice, including cache behavior.",
    "Refactor this into idiomatic {lang_code}, explain every change and the reasoning behind it:\n{bug}",
    "Evaluate the trade-offs between eventual and strong consistency for {topic}. Give concrete "
    "failure scenarios for each.",
    "Derive the gradient of the softmax cross-entropy loss with respect to the logits and explain "
    "why it simplifies so nicely.",
    "I have a memory leak in a long-running {lang_code} service. Walk me through a systematic plan "
    "to diagnose it, which tools to use, and how to confirm the fix.",
    "Critique this architecture: clients write to {x}, a cron job copies data to {y} every hour, "
    "and analytics read from {y}. What breaks at scale and what would you change?",
    "Explain why {x} might outperform {y} for {topic}, and design an experiment to verify it.",
    "Plan a 12-week curriculum to take a junior engineer to building {topic} in production. "
    "Include milestones, projects and how to assess progress.",
    "Given a matrix of 10^6 x 10^6 sparse entries, estimate memory for CSR vs dense storage and "
    "recommend an algorithm to multiply it by a vector on a GPU.",
    "Investigate this incident: p99 latency of {topic} jumped from 80 ms to 2 s after a deploy, "
    "CPU is flat and error rate is unchanged. List hypotheses ranked by likelihood and how to test each.",
    "Write a concurrent web crawler in {lang_code} with politeness limits, deduplication and "
    "graceful shutdown. Explain the concurrency model.",
    "Calculate the probability of at least two people sharing a birthday in a group of {n} and "
    "explain the derivation.",
    "Optimize this query for a 2 TB table and explain how the planner will execute it before and "
    "after your change:\n{bug}",
    "Reason through whether it's better to rent or buy a home given 6% rates, 3% appreciation and "
    "a 7-year horizon. State your assumptions.",
    "Architect the authentication system for {topic} supporting SSO, MFA and API keys; explain "
    "threat models and token lifecycles.",
]


@dataclass(frozen=True)
class Example:
    prompt: str
    label: int
    group: str


def _fill(template: str, rng: random.Random) -> str:
    x, y = rng.choice(PAIRS)
    return template.format(
        country=rng.choice(COUNTRIES), term=rng.choice(TERMS), phrase=rng.choice(PHRASES),
        lang=rng.choice(LANGS), review=rng.choice(REVIEWS), n=rng.randint(2, 500),
        a=rng.randint(1, 999), b=rng.randint(1, 999), topic=rng.choice(TOPICS),
        lang_code=rng.choice(LANGS_CODE), bug=rng.choice(BUGS), x=x, y=y,
    )


def synthetic_examples(per_template: int = 30, seed: int = 7) -> list[Example]:
    rng = random.Random(seed)
    out: list[Example] = []
    for label, templates in ((0, SIMPLE_TEMPLATES), (1, COMPLEX_TEMPLATES)):
        for i, template in enumerate(templates):
            group = f"{'s' if label == 0 else 'c'}{i}"
            seen: set[str] = set()
            for _ in range(per_template * 3):
                text = _fill(template, rng)
                if text not in seen:
                    seen.add(text)
                    out.append(Example(text, label, group))
                if len(seen) >= per_template:
                    break
    rng.shuffle(out)
    return out


def load_jsonl(path: str | Path) -> list[Example]:
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = row.get("prompt") or row["messages"][-1]["content"]
        out.append(Example(prompt, int(row["label"]), str(row.get("group", i))))
    return out


def split_by_group(
    examples: list[Example], test_fraction: float = 0.25, seed: int = 11
) -> tuple[list[Example], list[Example]]:
    """Hold out whole groups (templates), stratified by label."""
    rng = random.Random(seed)
    test_groups: set[str] = set()
    for label in (0, 1):
        groups = sorted({e.group for e in examples if e.label == label})
        rng.shuffle(groups)
        test_groups.update(groups[: max(1, round(len(groups) * test_fraction))])
    train = [e for e in examples if e.group not in test_groups]
    test = [e for e in examples if e.group in test_groups]
    return train, test
