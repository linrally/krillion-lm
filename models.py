"""Every Krillion player we evaluate or demo: the prompts, the candidate classes, and a registry.

    from models import make
    player = make("qwen3-8b-krillion")      # see CANDIDATES for the names

The notebooks and play.py both build players from here, so a prompt fixed here
changes everywhere. Heavy imports (torch, openai) happen inside methods, so this
module also loads inside the Modal container, which has no openai package.
"""

import os
import re
from collections.abc import Callable
from pathlib import Path

from candidate import Candidate, load_causal_lm
from scraper import KrillionQuestion

ROOT = Path(__file__).parent

# ---------------------------------------------------------------- prompts

PLAIN_PROMPT = "You are playing a trivia game. Reply with exactly one answer to the prompt: just the answer itself, with no explanation, punctuation or extra words."

KRILLION_PROMPT = """You are playing Krillion, a daily trivia game. Each prompt asks you to name something in a category, such as "Name a green fruit or vegetable".
Scoring:
- Your answer must be a real, correct member of the category. Wrong or made-up answers score nothing.
- Correct answers score more the fewer other players gave the same one. The most common answers score 10 points; the rarest score up to 100.
- The goal is the rarest answer that is still definitely correct. Obvious answers like "apple" or "Christmas" score lowest.

Give a specific, real answer that most players would not think of, but that you are certain is correct.
Reply with the answer only:"""

THINKING_PROMPT = """You are playing Krillion, a daily trivia game. Each prompt asks you to name something in a category, such as "Name a green fruit or vegetable".

Scoring:
- Your answer must be a real, correct member of the category. Wrong or made-up answers score nothing.
- Correct answers score more the fewer other players gave the same one. The most common answers score 10 points; the rarest score up to 100.
- The goal is the rarest answer that is still definitely correct. Obvious answers like "apple" or "Christmas" score lowest.

Before answering, think briefly:
1. List the obvious answers most players would give, and rule them out.
2. Pick a less common answer you are certain is real.
3. Check it against every condition in the prompt (dates, ratings, letters, places).

After thinking, your reply must be just the answer itself (for example "Basenji" for a dog breed), with no other words."""

# For play.py's multi-try mode: a miss in the live game only costs time
LIST_PROMPT = """You are playing Krillion, a trivia game. Each prompt asks you to name something in a category, such as "Name a green fruit or vegetable".
Scoring:
- An answer must be a real, correct member of the category. Wrong answers are rejected, but you may try again.
- Correct answers score more the fewer other players gave the same one. Obvious answers score lowest; the rarest score highest.
- Only your first correct answer counts.

Reply with {k} different answers, one per line, ordered from rarest to most common. Every answer must be definitely correct; end the list with a few safe, common answers in case the rare ones are rejected.
No numbering, bullets or explanations: just the answers."""

# The prompt the LoRA adapter in results/sft/qwen3-8b-tier-sft-v1 was trained with: do not change it
SFT_SYSTEM_PROMPT = """You are playing Krillion, a daily trivia game. Each prompt asks you to name something in a category.
Answers are ranked by how many players gave them, from most to least common: Plankton, Schooler, Rare, Deep cut.
Give one real, correct answer at the requested rarity. Reply with the answer only."""


def tier_messages(question_text: str, tier: str) -> list[dict]:
    """Chat messages asking for an answer at one rarity tier (the SFT training format)."""
    return [
        {"role": "system", "content": SFT_SYSTEM_PROMPT},
        {"role": "user", "content": f"{question_text}\nRequested rarity: {tier}"},
    ]


def clean(text: str) -> str:
    """First line of a reply, without surrounding quotes, asterisks or a final period."""
    text = text.strip().splitlines()[0] if text.strip() else ""
    return text.strip().strip(".\"'*").strip()


def ask(question: str | KrillionQuestion) -> KrillionQuestion:
    """Wrap a bare prompt string (e.g. read off the live game) as a question a candidate can answer."""
    if isinstance(question, KrillionQuestion):
        return question
    return KrillionQuestion(dive_id="live", prompt_id="live", question=question, answers=[])


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


# ---------------------------------------------------------------- Hugging Face models (run on Modal)

class HFChatCandidate(Candidate):
    """A Hugging Face chat model (Qwen3) answering with a system prompt; greedy by default."""

    def __init__(self, model_name, system_prompt=PLAIN_PROMPT, template="{question}", name=None, greedy=True, thinking=False, **generate_kwargs):
        self.model_name = model_name
        self.thinking = thinking
        self.system_prompt = system_prompt
        self.template = template
        self.name = name or model_name
        if thinking:
            sampling, max_new_tokens = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20}, 2048
        elif greedy:
            sampling, max_new_tokens = {"do_sample": False}, 16
        else:
            sampling, max_new_tokens = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}, 16
        self.generate_kwargs = {**sampling, "max_new_tokens": max_new_tokens, **generate_kwargs}

    @property
    def tokenizer(self):
        return load_causal_lm(self.model_name)[0]

    @property
    def model(self):
        return load_causal_lm(self.model_name)[1]

    def prompt(self, question):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.template.format(question=question.question)},
        ]
        # enable_thinking=False stops Qwen3 from writing a <think> block before answering
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking)

    clean = staticmethod(clean)

    def after_thinking(self, tokens):
        """Keep only the tokens after </think>. No </think> means the reasoning hit
        max_new_tokens before answering, which counts as no answer."""
        end = self.tokenizer.convert_tokens_to_ids("</think>")
        if end not in tokens:
            return []
        return tokens[len(tokens) - tokens[::-1].index(end):]

    def generate(self, question, n):
        return self.generate_batch([question], n)[0]

    def generate_batch(self, questions, n):
        import torch

        tokenizer, model = self.tokenizer, self.model
        # One padded batch for all questions; the tokenizer pads on the left (see load_causal_lm)
        inputs = tokenizer([self.prompt(q) for q in questions], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, num_return_sequences=n, pad_token_id=tokenizer.pad_token_id, **self.generate_kwargs)
        new_tokens = out[:, inputs["input_ids"].shape[1]:].tolist()  # drop the prompt; causal LMs echo it back
        if self.thinking:
            new_tokens = [self.after_thinking(row) for row in new_tokens]
        answers = [clean(s) for s in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
        return [answers[i * n:(i + 1) * n] for i in range(len(questions))]  # rows are grouped by question


class TierCandidate(Candidate):
    """Asks for an answer at a given rarity tier, optionally through a LoRA adapter (greedy, one answer)."""

    def __init__(self, model_name, tier="Rare", adapter=None, name=None, max_new_tokens=16):
        self.model_name = model_name
        self.tier = tier
        self.adapter = adapter  # path inside the Modal container, e.g. /adapters/<run>
        self.name = name or f"{model_name} ({'sft ' + Path(adapter).name if adapter else 'base'}, asks {tier})"
        self.max_new_tokens = max_new_tokens

    def generate(self, question, n):
        return self.generate_batch([question], n)[0]

    def generate_batch(self, questions, n):
        import torch

        tokenizer, model = load_causal_lm(self.model_name, adapter=self.adapter)
        prompts = [tokenizer.apply_chat_template(tier_messages(q.question, self.tier), tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False) for q in questions]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens, pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return [[clean(t)] for t in texts]  # greedy: one answer per question


# ---------------------------------------------------------------- API models (run locally)

class APIChatCandidate(Candidate):
    """A model behind the course's OpenAI-compatible API (ECE661_BASE_URL / ECE661_API_KEY in .env)."""

    def __init__(self, model, system_prompt=PLAIN_PROMPT, template="{question}", name=None, workers=8, **create_kwargs):
        self.model = model
        self.system_prompt = system_prompt
        self.template = template
        self.name = name or model
        self.workers = workers
        self.create_kwargs = create_kwargs
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            load_env()
            self._client = OpenAI(base_url=os.environ["ECE661_BASE_URL"], api_key=os.environ["ECE661_API_KEY"], max_retries=5)
        return self._client

    def reply(self, question) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": self.template.format(question=question.question)},
            ],
            **self.create_kwargs,
        )
        return response.choices[0].message.content or ""

    def generate(self, question, n):
        return [clean(self.reply(question)) for _ in range(n)]

    def generate_batch(self, questions, n):
        from concurrent.futures import ThreadPoolExecutor

        # Requests are independent, so send several at once
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda q: self.generate(q, n), questions))


class APIListCandidate(APIChatCandidate):
    """One request that returns n different answers, ordered rarest first (for multi-try play)."""

    def __init__(self, model, name=None, **kwargs):
        super().__init__(model, system_prompt=LIST_PROMPT, name=name or f"{model} (ranked list)", **kwargs)

    def generate(self, question, n):
        self.system_prompt = LIST_PROMPT.format(k=n)
        seen, out = set(), []
        for line in self.reply(question).splitlines():
            answer = clean(re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line))
            if answer and answer.lower() not in seen:
                seen.add(answer.lower())
                out.append(answer)
        return out[:n]


# ---------------------------------------------------------------- registry

SFT_RUN = "qwen3-8b-tier-sft-v1"

CANDIDATES: dict[str, Callable[[], Candidate]] = {
    "qwen3-8b-plain": lambda: HFChatCandidate("Qwen/Qwen3-8B"),
    "qwen3-8b-krillion": lambda: HFChatCandidate("Qwen/Qwen3-8B", system_prompt=KRILLION_PROMPT, name="Qwen/Qwen3-8B (krillion prompt)"),
    "qwen3-32b-krillion": lambda: HFChatCandidate("Qwen/Qwen3-32B", system_prompt=KRILLION_PROMPT, name="Qwen/Qwen3-32B (krillion prompt)"),
    "qwen3-8b-thinking": lambda: HFChatCandidate("Qwen/Qwen3-8B", system_prompt=THINKING_PROMPT, thinking=True, name="Qwen/Qwen3-8B (thinking)"),
    "qwen3-8b-base-rare": lambda: TierCandidate("Qwen/Qwen3-8B", tier="Rare"),
    "qwen3-8b-sft-rare": lambda: TierCandidate("Qwen/Qwen3-8B", tier="Rare", adapter=f"/adapters/{SFT_RUN}"),
    "qwen3-8b-base-deep-cut": lambda: TierCandidate("Qwen/Qwen3-8B", tier="Deep cut"),
    "qwen3-8b-sft-deep-cut": lambda: TierCandidate("Qwen/Qwen3-8B", tier="Deep cut", adapter=f"/adapters/{SFT_RUN}"),
    "gemini-krillion": lambda: APIChatCandidate("gemini-3.8-flash", system_prompt=KRILLION_PROMPT, name="gemini-3.8-flash (krillion prompt)"),
    "gemini-list": lambda: APIListCandidate("gemini-3.8-flash"),
}

# Which Modal GPU each local model needs (API candidates run locally and are not listed)
GPU = {"qwen3-32b-krillion": "H100", "qwen3-8b-thinking": "H100"}


def make(key: str) -> Candidate:
    """A fresh candidate by its registry name, e.g. make("gemini-krillion")."""
    if key not in CANDIDATES:
        raise KeyError(f"unknown candidate {key!r}; choose one of: {', '.join(CANDIDATES)}")
    return CANDIDATES[key]()


def runs_locally(candidate: Candidate) -> bool:
    """API candidates call a remote server themselves; Hugging Face ones need a Modal GPU."""
    return isinstance(candidate, APIChatCandidate)
