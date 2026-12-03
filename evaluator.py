from collections import Counter
from dataclasses import dataclass, field
from candidate import Candidate
from grader import Grader
from scraper import KrillionDive, KrillionQuestion


@dataclass
class AnswerResult:
    answer: str
    tier: str  # tier name, or Grader.NO_MATCH
    rarity: int  # 0 = no match, 1 = most common tier ... k = rarest tier


@dataclass
class QuestionResult:
    dive_id: str
    prompt_id: str
    question: str
    answers: list[AnswerResult]

    @property
    def best(self) -> AnswerResult | None:
        return max(self.answers, key=lambda a: a.rarity, default=None)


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
        matched = [a for a in answers if a.rarity > 0]
        unique_per_q = [len({a.answer.lower().strip() for a in r.answers}) / len(r.answers) for r in self.results if r.answers]
        best = [r.best.rarity for r in self.results if r.best]
        return {
            "candidate": self.candidate,
            "questions": len(self.results),
            "answers": n,
            "match_rate": len(matched) / n,
            "mean_rarity": sum(a.rarity for a in answers) / n,
            "mean_rarity_of_matches": sum(a.rarity for a in matched) / len(matched) if matched else 0.0,
            "mean_best_rarity_per_question": sum(best) / len(best) if best else 0.0,
            "unique_answer_rate": sum(unique_per_q) / len(unique_per_q) if unique_per_q else 0.0,
            "tier_counts": dict(Counter(a.tier for a in answers).most_common()),
        }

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


def tier_ranks(question: KrillionQuestion) -> dict[str, int]:
    k = len(question.answers)
    return {tier.rarity: k - i for i, tier in enumerate(question.answers)}


class Evaluator:
    def __init__(self, candidate: Candidate, grader: Grader | None = None, n_samples: int = 1, verbose: bool = True):
        self.candidate = candidate
        self.n_samples = n_samples
        self.verbose = verbose
        self.grader = grader or Grader()

    def evaluate_question(self, question: KrillionQuestion) -> QuestionResult:
        ranks = tier_ranks(question)
        results = []
        for answer in self.candidate.generate(question, self.n_samples):
            tier = self.grader.grade(question, answer)
            results.append(AnswerResult(answer, tier, ranks.get(tier, 0)))
        return QuestionResult(question.dive_id, question.prompt_id, question.question, results)

    def evaluate(self, dives: list[KrillionDive]) -> EvalReport:
        report = EvalReport(candidate=self.candidate.name)
        for dive in dives:
            for question in dive.questions:
                result = self.evaluate_question(question)
                report.results.append(result)
                if self.verbose:
                    shown = ", ".join(f"{a.answer} ({a.tier})" for a in result.answers)
                    print(f"{dive.dive_id} {question.prompt_id} | {question.question[:50]} -> {shown}")
        return report
