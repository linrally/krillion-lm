import argparse
import json
import random
import time
from dataclasses import asdict, replace
from datetime import date, timedelta
from pathlib import Path

from scraper import KrillionAnswerTier, KrillionDive, KrillionQuestion, Scraper

DEFAULT_PATH = Path(__file__).parent / "data" / "eval_dives.json"


def date_range(start: date, end: date) -> list[str]:
    return [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]


def scrape_dives(dive_ids: list[str], delay: float = 1.0) -> list[KrillionDive]:
    scraper = Scraper()
    dives = []
    for i, dive_id in enumerate(dive_ids):
        try:
            dive = scraper.get_all(dive_id)
        except Exception as e:  # missing page or unexpected HTML
            print(f"[{i + 1}/{len(dive_ids)}] {dive_id}: skipped ({type(e).__name__}: {e})")
            dive = None
        if dive is not None:
            if dive.questions:
                dives.append(dive)
                print(f"[{i + 1}/{len(dive_ids)}] {dive_id}: {len(dive.questions)} questions")
            else:
                print(f"[{i + 1}/{len(dive_ids)}] {dive_id}: skipped (no answer list on page; recent dives get theirs a few days later)")
        if i < len(dive_ids) - 1:
            time.sleep(delay)  # be polite to the site
    return dives


def sample_tiers(dives: list[KrillionDive], per_tier: int, seed: int = 0) -> list[KrillionDive]:
    """Keep at most per_tier answers per tier, chosen uniformly at random (not alphabetically)."""
    rng = random.Random(seed)
    return [
        replace(dive, questions=[
            replace(q, answers=[
                replace(t, valid_answers=sorted(rng.sample(t.valid_answers, min(per_tier, len(t.valid_answers)))))
                for t in q.answers
            ])
            for q in dive.questions
        ])
        for dive in dives
    ]


def save_dives(dives: list[KrillionDive], path: Path = DEFAULT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(d) for d in dives], indent=1, ensure_ascii=False))


def load_dives(path: Path | str = DEFAULT_PATH) -> list[KrillionDive]:
    raw = json.loads(Path(path).read_text())
    return [
        KrillionDive(
            dive_id=d["dive_id"],
            questions=[
                KrillionQuestion(
                    dive_id=q["dive_id"],
                    prompt_id=q["prompt_id"],
                    question=q["question"],
                    answers=[KrillionAnswerTier(**t) for t in q["answers"]],
                )
                for q in d["questions"]
            ],
        )
        for d in raw
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=date.fromisoformat, help="first dive date (YYYY-MM-DD)")
    parser.add_argument("--end", type=date.fromisoformat, default=date.today(), help="last dive date, default today")
    parser.add_argument("--days", type=int, help="number of days ending at --end (instead of --start)")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--per-tier", type=int, help="keep at most this many answers per tier, sampled uniformly (default: keep all)")
    parser.add_argument("--seed", type=int, default=0, help="random seed for --per-tier")
    args = parser.parse_args()

    if (args.start is None) == (args.days is None):
        parser.error("give exactly one of --start or --days")
    start = args.start or args.end - timedelta(days=args.days - 1)

    dives = scrape_dives(date_range(start, args.end), delay=args.delay)
    if args.per_tier is not None:
        dives = sample_tiers(dives, args.per_tier, args.seed)
    save_dives(dives, args.out)
    print(f"Saved {len(dives)} dives ({sum(len(d.questions) for d in dives)} questions) to {args.out}")


if __name__ == "__main__":
    main()
