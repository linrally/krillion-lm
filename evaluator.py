import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from candidate import Candidate
from grader import Grader
from scraper import KrillionDive, KrillionQuestion


# Points per tier in the real game (1 point = 10 meters of descent).
TIER_POINTS = {
    "plankton": 10,
    "too clever": 15,
    "schooler": 30,
    "rare": 60,
    "deep cut": 85,
    "one in a krillion": 100,
}


def tier_points(tier: str) -> int:
    if tier == Grader.NO_MATCH:
        return 0
    try:
        return TIER_POINTS[tier.strip().lower()]
    except KeyError:
        raise ValueError(f"Unknown tier {tier!r}; add it to TIER_POINTS") from None


@dataclass
class AnswerResult:
    answer: str
    tier: str  # tier name, or Grader.NO_MATCH
    points: int  # game points: 0 for no match, 10 (Plankton) ... 100 (One in a Krillion)


@dataclass
class QuestionResult:
    dive_id: str
    prompt_id: str
    question: str
    answers: list[AnswerResult]

    @property
    def best(self) -> AnswerResult | None:
        return max(self.answers, key=lambda a: a.points, default=None)


@dataclass
class EvalReport:
    candidate: str = ""
    results: list[QuestionResult] = field(default_factory=list)

    @property
    def all_answers(self) -> list[AnswerResult]:
        return [a for r in self.results for a in r.answers]

    def summary(self) -> dict:
        answers = self.all_answers
        n = len(answers)
        if n == 0:
            return {"questions": len(self.results), "answers": 0}
        matched = [a for a in answers if a.points > 0]
        unique_per_q = [len({a.answer.lower().strip() for a in r.answers}) / len(r.answers) for r in self.results if r.answers]
        best = [r.best.points for r in self.results if r.best]
        return {
            "candidate": self.candidate,
            "questions": len(self.results),
            "answers": n,
            "match_rate": len(matched) / n,
            "mean_points": sum(a.points for a in answers) / n,
            "mean_points_of_matches": sum(a.points for a in matched) / len(matched) if matched else 0.0,
            "mean_best_points_per_question": sum(best) / len(best) if best else 0.0,
            "unique_answer_rate": sum(unique_per_q) / len(unique_per_q) if unique_per_q else 0.0,
            "tier_counts": dict(Counter(a.tier for a in answers).most_common()),
        }

    def save(self, directory: str | Path | None = None, candidate: Candidate | None = None, overwrite: bool = False) -> Path:
        """Save the summary and every generation, by default to results/eval/<candidate name>/.

        If that folder already exists, saves to <name>-2, <name>-3, ... instead (or replaces it with overwrite=True).

        Writes summary.json (metrics, plus the candidate's settings such as model and prompt)
        and generations.jsonl (one line per question with its answers, tiers and points).
        """
        if directory is None:
            slug = re.sub(r"[^a-z0-9]+", "-", self.candidate.lower()).strip("-")
            directory = RESULTS_DIR / slug
        directory = Path(directory)
        if not overwrite:
            base, i = directory, 2
            while directory.exists():
                directory = base.with_name(f"{base.name}-{i}")
                i += 1
        directory.mkdir(parents=True, exist_ok=True)

        summary = {"saved_at": datetime.now().isoformat(timespec="seconds"), **self.summary()}
        if candidate is not None:
            summary["candidate_settings"] = {k: v for k, v in vars(candidate).items() if _is_json(v)}
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        with (directory / "generations.jsonl").open("w") as f:
            for result in self.results:
                f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
        print(f"saved to {directory.resolve()}")
        return directory

    def print_summary(self) -> None:
        for k, v in self.summary().items():
            if isinstance(v, float):
                print(f"{k:32} {v:.3f}")
            elif isinstance(v, dict):
                print(k)
                for tier, count in v.items():
                    print(f"    {tier:28} {count}")
            else:
                print(f"{k:32} {v}")


RESULTS_DIR = Path(__file__).parent / "results" / "eval"


def _is_json(value) -> bool:
    try:
        json.dumps(value)
        return True
    except TypeError:
        return False


class Evaluator:
    def __init__(self, candidate: Candidate, grader: Grader | None = None, n_samples: int = 1, verbose: bool = True, batch_size: int = 16):
        self.candidate = candidate
        self.batch_size = batch_size  # questions per generate_batch call
        self.n_samples = n_samples
        self.verbose = verbose
        self.grader = grader or Grader()

    def grade_answers(self, question: KrillionQuestion, answers: list[str]) -> QuestionResult:
        results = []
        for answer in answers:
            tier = self.grader.grade(question, answer)
            results.append(AnswerResult(answer, tier, tier_points(tier)))
        return QuestionResult(question.dive_id, question.prompt_id, question.question, results)

    def evaluate_question(self, question: KrillionQuestion) -> QuestionResult:
        return self.grade_answers(question, self.candidate.generate(question, self.n_samples))

    def evaluate(self, dives: list[KrillionDive]) -> EvalReport:
        report = EvalReport(candidate=self.candidate.name)
        questions = [q for dive in dives for q in dive.questions]
        for start in range(0, len(questions), self.batch_size):
            batch = questions[start:start + self.batch_size]
            for question, answers in zip(batch, self.candidate.generate_batch(batch, self.n_samples), strict=True):
                result = self.grade_answers(question, answers)
                report.results.append(result)
                if self.verbose:
                    shown = ", ".join(f"{a.answer} ({a.tier})" for a in result.answers)
                    print(f"{question.dive_id} {question.prompt_id} | {question.question[:50]} -> {shown}")
        return report
