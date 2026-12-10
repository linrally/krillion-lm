"""Candidate validity/rarity scoring for fixed Krillion answer lists."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from grader import Grader
from scraper import KrillionAnswerTier, KrillionQuestion
from shared_experiments import DEFAULT, SCORES, load_examples, read, write

NO_MATCH = "No match"
TIERS = tuple(tier for tier in SCORES if tier != NO_MATCH)
MAX_RARITY = max(SCORES[tier] for tier in TIERS)


@dataclass(frozen=True)
class ScoredCandidate:
    answer: str
    validity_probability: float
    rarity_score: float
    overall_score: float
    predicted_tier: str | None = None
    evidence: str = "model"


class CandidateRanker(Protocol):
    def rank(
        self, question: KrillionQuestion, candidates: list[str], validity_weight: float = 0.5
    ) -> list[ScoredCandidate]: ...


def _normalized_answer(answer: str) -> str:
    return Grader.normalize(answer)


def _combined_score(validity: float, rarity: float, validity_weight: float) -> float:
    if not 0.0 <= validity_weight <= 1.0:
        raise ValueError("validity_weight must be between 0 and 1")
    return validity_weight * validity + (1.0 - validity_weight) * rarity


class AnswerBankBaseline:
    """Reference baseline: known bank matches outrank unmatched candidates."""

    def __init__(self, grader: Grader | None = None):
        self.grader = grader or Grader()

    def rank(
        self, question: KrillionQuestion, candidates: list[str], validity_weight: float = 0.5
    ) -> list[ScoredCandidate]:
        ranked = []
        for index, answer in enumerate(candidates):
            tier = self.grader.grade(question, answer)
            is_match = tier != Grader.NO_MATCH
            rarity = SCORES.get(tier, 0) / MAX_RARITY if is_match else 0.0
            ranked.append(
                (
                    index,
                    ScoredCandidate(
                        answer=answer,
                        validity_probability=float(is_match),
                        rarity_score=rarity,
                        overall_score=_combined_score(
                            float(is_match), rarity, validity_weight
                        ),
                        predicted_tier=tier if is_match else None,
                        evidence="answer_bank_match" if is_match else "not_in_answer_bank",
                    ),
                )
            )
        return [
            item
            for _, item in sorted(
                ranked, key=lambda pair: (-pair[1].overall_score, pair[0])
            )
        ]


def _stable_example_id(question_id: str, answer: str) -> str:
    digest = hashlib.sha256(_normalized_answer(answer).encode("utf-8")).hexdigest()[:12]
    return f"{question_id}::{digest}"


def _read_annotations(path: Path | None, question_ids: set[str]) -> list[dict]:
    if path is None:
        return []
    annotations = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid annotation JSON on line {line_number}") from exc
        required = {"question_id", "question", "answer", "is_valid"}
        if not required.issubset(row):
            raise ValueError(
                f"Annotation line {line_number} must include {sorted(required)}"
            )
        if row["question_id"] not in question_ids:
            raise ValueError(
                f"Annotation line {line_number} is not from the training split"
            )
        if not isinstance(row["question"], str) or not isinstance(row["answer"], str):
            raise ValueError(
                f"Annotation line {line_number}: question and answer must be strings"
            )
        if not row["answer"].strip():
            raise ValueError(f"Annotation line {line_number}: answer cannot be empty")
        if not isinstance(row["is_valid"], bool):
            raise ValueError(f"Annotation line {line_number}: is_valid must be boolean")
        tier = row.get("tier")
        if tier is not None and tier not in TIERS:
            raise ValueError(f"Annotation line {line_number}: unsupported tier {tier!r}")
        if not row["is_valid"] and tier is not None:
            raise ValueError(
                f"Annotation line {line_number}: invalid answers cannot have a tier"
            )
        annotations.append(
            {
                "id": _stable_example_id(row["question_id"], row["answer"]),
                "question_id": row["question_id"],
                "question": row["question"],
                "answer": row["answer"].strip(),
                "is_valid": row["is_valid"],
                "tier": tier,
                "label_source": "human_annotation",
                "sample_weight": 1.0,
            }
        )
    return annotations


def build_ranker_dataset(
    output_dir: str | Path,
    data_dir: str | Path = DEFAULT,
    annotations_path: str | Path | None = None,
    negatives_per_positive: int = 1,
    seed: int = 42,
    validation_fraction: float = 0.1,
) -> dict[str, int]:
    """Build question-grouped train/validation JSONL from training data only.

    Cross-question answer swaps are intentionally low-weight weak negatives.
    Human labels can be supplied to replace those noisy labels or add examples.
    """
    if negatives_per_positive < 0:
        raise ValueError("negatives_per_positive cannot be negative")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)

    source_examples = load_examples("train", data_dir)
    if not source_examples:
        raise ValueError("The training split contains no ranker examples")
    positives_by_question: dict[str, list[dict]] = {}
    positive_keys: set[tuple[str, str]] = set()
    questions: dict[str, str] = {}
    for row in source_examples:
        question_id = row["id"]
        answer = row["target_answer"].strip()
        key = (question_id, _normalized_answer(answer))
        questions[question_id] = row["question"]
        if key in positive_keys:
            continue
        positive_keys.add(key)
        positives_by_question.setdefault(question_id, []).append(
            {
                "id": _stable_example_id(question_id, answer),
                "question_id": question_id,
                "question": row["question"],
                "answer": answer,
                "is_valid": True,
                "tier": row["target_tier"],
                "label_source": "training_answer_bank",
                "sample_weight": 1.0,
            }
        )

    question_ids = set(positives_by_question)
    if len(question_ids) < 2:
        raise ValueError("At least two training questions are required for grouped validation")
    rows_by_key = {
        (row["question_id"], _normalized_answer(row["answer"])): row
        for rows in positives_by_question.values()
        for row in rows
    }
    annotations = _read_annotations(
        Path(annotations_path) if annotations_path is not None else None, question_ids
    )
    for row in annotations:
        key = (row["question_id"], _normalized_answer(row["answer"]))
        existing = rows_by_key.get(key)
        if row["question"].strip().casefold() != questions[row["question_id"]].strip().casefold():
            raise ValueError(f"Annotation question does not match training data: {key[0]}")
        if existing and existing["is_valid"] != row["is_valid"]:
            raise ValueError(f"Annotation conflicts with training answer bank: {key[0]}")
        if existing and existing["tier"] != row["tier"]:
            if row["tier"] is None:
                row["tier"] = existing["tier"]
            else:
                raise ValueError(f"Annotation tier conflicts with training answer bank: {key[0]}")
        rows_by_key[key] = row

    rng = random.Random(seed)
    source_answers = [
        row
        for rows in positives_by_question.values()
        for row in rows
    ]
    weak_negatives: dict[tuple[str, str], dict] = {}
    for question_id, positives in positives_by_question.items():
        existing_answers = {
            answer_key
            for candidate_id, answer_key in rows_by_key
            if candidate_id == question_id
        }
        for _ in positives:
            for _ in range(negatives_per_positive):
                for _ in range(50):
                    source = rng.choice(source_answers)
                    answer_key = _normalized_answer(source["answer"])
                    if (
                        source["question_id"] != question_id
                        and answer_key not in existing_answers
                    ):
                        key = (question_id, answer_key)
                        if key not in rows_by_key and key not in weak_negatives:
                            weak_negatives[key] = {
                                "id": _stable_example_id(question_id, source["answer"]),
                                "question_id": question_id,
                                "question": questions[question_id],
                                "answer": source["answer"],
                                "is_valid": False,
                                "tier": None,
                                "label_source": "synthetic_question_mismatch",
                                "sample_weight": 0.1,
                            }
                        break

    all_rows = list(rows_by_key.values()) + list(weak_negatives.values())
    ordered_question_ids = sorted(
        question_ids,
        key=lambda question_id: hashlib.sha256(
            f"{seed}:{question_id}".encode("utf-8")
        ).digest(),
    )
    validation_count = max(1, round(len(ordered_question_ids) * validation_fraction))
    if len(ordered_question_ids) > 1:
        validation_count = min(validation_count, len(ordered_question_ids) - 1)
    validation_ids = set(ordered_question_ids[:validation_count])
    train_rows = [row for row in all_rows if row["question_id"] not in validation_ids]
    validation_rows = [
        row for row in all_rows if row["question_id"] in validation_ids
    ]
    output.mkdir(parents=True)
    for name, rows in (("train.jsonl", train_rows), ("validation.jsonl", validation_rows)):
        with (output / name).open("w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "source_split": "train",
        "source_examples": len(source_examples),
        "question_count": len(question_ids),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "weak_negative_count": len(weak_negatives),
        "human_annotation_count": len(annotations),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "score_scale": SCORES,
    }
    write(output / "manifest.json", manifest)
    return {
        "questions": len(question_ids),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "weak_negatives": len(weak_negatives),
        "human_annotations": len(annotations),
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _new_cross_encoder(torch, auto_model, model_name: str, tier_count: int):
    class CrossEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = auto_model.from_pretrained(model_name)
            hidden_size = self.encoder.config.hidden_size
            encoder_parameters = inspect.signature(self.encoder.forward).parameters
            self.accepts_token_type_ids = (
                "token_type_ids" in encoder_parameters
                or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in encoder_parameters.values()
                )
            )
            self.dropout = torch.nn.Dropout(0.1)
            self.validity_head = torch.nn.Linear(hidden_size, 1)
            self.rarity_head = torch.nn.Linear(hidden_size, tier_count)

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            encoder_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if token_type_ids is not None and self.accepts_token_type_ids:
                encoder_inputs["token_type_ids"] = token_type_ids
            output = self.encoder(**encoder_inputs)
            pooled = self.dropout(output.last_hidden_state[:, 0])
            return self.validity_head(pooled).squeeze(-1), self.rarity_head(pooled)

    return CrossEncoder()


def train_bert_cross_encoder(
    dataset_dir: str | Path,
    output_dir: str | Path,
    model_name: str = "bert-base-uncased",
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    seed: int = 42,
    device: str = "auto",
) -> dict:
    """Fine-tune a BERT cross-encoder with validity and tier prediction heads."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoTokenizer

    if epochs < 1 or batch_size < 1 or max_length < 2:
        raise ValueError("epochs, batch_size, and max_length must be positive")
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    dataset_path = Path(dataset_dir)
    train_rows = _read_jsonl(dataset_path / "train.jsonl")
    validation_rows = _read_jsonl(dataset_path / "validation.jsonl")
    if not train_rows or not validation_rows:
        raise ValueError("Ranker train and validation files must both be non-empty")
    tier_ids = {tier: index for index, tier in enumerate(TIERS)}

    class PairDataset(Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index: int):
            return self.rows[index]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = _new_cross_encoder(torch, AutoModel, model_name, len(TIERS))
    selected_device = torch.device("mps")
    print(f"Training on {selected_device}")
    model.to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)

    def collate(rows: list[dict]):
        encoded = tokenizer(
            [row["question"] for row in rows],
            [row["answer"] for row in rows],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        validity = torch.tensor([float(row["is_valid"]) for row in rows])
        rarity = torch.tensor(
            [
                tier_ids[row["tier"]]
                if row["is_valid"] and row.get("tier") in tier_ids
                else -100
                for row in rows
            ],
            dtype=torch.long,
        )
        weights = torch.tensor([float(row["sample_weight"]) for row in rows])
        return encoded, validity, rarity, weights

    train_loader = DataLoader(
        PairDataset(train_rows),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate,
    )
    validation_loader = DataLoader(
        PairDataset(validation_rows), batch_size=batch_size, collate_fn=collate
    )

    def epoch(loader: DataLoader, training: bool) -> dict[str, float]:
        model.train(training)
        loss_total = torch.zeros((), device=selected_device)
        batch_count = 0
        validity_correct_weight = torch.zeros((), device=selected_device)
        validity_total_weight = torch.zeros((), device=selected_device)
        tier_correct_weight = torch.zeros((), device=selected_device)
        tier_total_weight = torch.zeros((), device=selected_device)
        for encoded, validity, rarity, weights in loader:
            encoded = {key: value.to(selected_device) for key, value in encoded.items()}
            validity = validity.to(selected_device)
            rarity = rarity.to(selected_device)
            weights = weights.to(selected_device)
            with torch.set_grad_enabled(training):
                validity_logits, rarity_logits = model(**encoded)
                valid_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    validity_logits, validity, reduction="none"
                )
                valid_loss = (valid_loss * weights).sum() / weights.sum().clamp_min(1)
                tier_mask = rarity >= 0
                if tier_mask.any():
                    tier_loss = torch.nn.functional.cross_entropy(
                        rarity_logits[tier_mask], rarity[tier_mask], reduction="none"
                    )
                    tier_weights = weights[tier_mask]
                    tier_loss = (tier_loss * tier_weights).sum() / tier_weights.sum().clamp_min(1)
                else:
                    tier_loss = rarity_logits.sum() * 0.0
                loss = valid_loss + tier_loss
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

            validity_predictions = validity_logits.detach() >= 0
            validity_correct_weight += (
                (validity_predictions == validity.bool()).to(weights.dtype) * weights
            ).sum()
            validity_total_weight += weights.sum()
            tier_mask = rarity >= 0
            if tier_mask.any():
                tier_predictions = rarity_logits.detach()[tier_mask].argmax(dim=-1)
                tier_correct_weight += (
                    (tier_predictions == rarity[tier_mask]).to(weights.dtype)
                    * weights[tier_mask]
                ).sum()
                tier_total_weight += weights[tier_mask].sum()
            loss_total = loss_total + loss.detach()
            batch_count += 1
        return {
            "loss": float((loss_total / max(batch_count, 1)).cpu()),
            "validity_accuracy": float(
                (
                    validity_correct_weight
                    / validity_total_weight.clamp_min(torch.finfo(weights.dtype).tiny)
                ).cpu()
            ),
            "tier_accuracy": float(
                (
                    tier_correct_weight
                    / tier_total_weight.clamp_min(torch.finfo(weights.dtype).tiny)
                ).cpu()
            ),
        }

    best_validation_loss = float("inf")
    best_epoch = 0
    output.mkdir(parents=True)
    for epoch_number in range(1, epochs + 1):
        training_metrics = epoch(train_loader, training=True)
        validation_metrics = epoch(validation_loader, training=False)
        validation_loss = validation_metrics["loss"]
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch_number
            model.encoder.save_pretrained(output / "encoder")
            tokenizer.save_pretrained(output / "encoder")
            torch.save(
                {
                    "validity_head": model.validity_head.state_dict(),
                    "rarity_head": model.rarity_head.state_dict(),
                    "dropout_probability": 0.1,
                },
                output / "heads.pt",
            )
    metadata = {
        "model_name": model_name,
        "tiers": list(TIERS),
        "scores": SCORES,
        "max_length": max_length,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "device": str(selected_device),
        "training_examples": len(train_rows),
        "validation_examples": len(validation_rows),
    }
    write(output / "config.json", metadata)
    return metadata


class BertCrossEncoderRanker:
    def __init__(self, model_dir: str | Path, device: str = "auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_dir = Path(model_dir)
        config = read(self.model_dir / "config.json")
        if config["scores"] != SCORES or tuple(config["tiers"]) != TIERS:
            raise ValueError("Ranker model uses a different project tier scale")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir / "encoder")
        self.model = _new_cross_encoder(
            torch, AutoModel, str(self.model_dir / "encoder"), len(TIERS)
        )
        weights = torch.load(
            self.model_dir / "heads.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.model.validity_head.load_state_dict(weights["validity_head"])
        self.model.rarity_head.load_state_dict(weights["rarity_head"])
        self.max_length = int(config["max_length"])
        self.device = torch.device("mps")
        self.model.to(self.device)
        self.model.eval()

    def rank(
        self, question: KrillionQuestion, candidates: list[str], validity_weight: float = 0.5
    ) -> list[ScoredCandidate]:
        if not 0.0 <= validity_weight <= 1.0:
            raise ValueError("validity_weight must be between 0 and 1")
        if not candidates:
            return []
        torch = self.torch
        encoded = self.tokenizer(
            [question.question] * len(candidates),
            candidates,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            validity_logits, rarity_logits = self.model(**encoded)
            validity = torch.sigmoid(validity_logits).cpu().tolist()
            tier_probabilities = torch.softmax(rarity_logits, dim=-1).cpu().tolist()
        ranked = []
        for index, answer in enumerate(candidates):
            rarity = sum(
                tier_probabilities[index][tier_ids] * SCORES[tier] / MAX_RARITY
                for tier_ids, tier in enumerate(TIERS)
            )
            predicted_tier = TIERS[
                max(range(len(TIERS)), key=lambda tier_id: tier_probabilities[index][tier_id])
            ]
            ranked.append(
                (
                    index,
                    ScoredCandidate(
                        answer=answer,
                        validity_probability=validity[index],
                        rarity_score=rarity,
                        overall_score=_combined_score(
                            validity[index], rarity, validity_weight
                        ),
                        predicted_tier=predicted_tier,
                    ),
                )
            )
        return [
            item
            for _, item in sorted(
                ranked, key=lambda pair: (-pair[1].overall_score, pair[0])
            )
        ]


def evaluate_saved_predictions(
    predictions_path: str | Path,
    ranker: CandidateRanker,
    data_dir: str | Path = DEFAULT,
    validity_weight: float = 0.5,
    output_path: str | Path | None = None,
) -> dict:
    """Compare reranking with the saved first answer and answer-bank oracle."""
    path = Path(predictions_path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    references = {
        row["id"]: row
        for row in read(Path(data_dir) / "dev_references.json")
    }
    if not rows or len(rows) != len(references) or {row["id"] for row in rows} != set(references):
        raise ValueError("Saved predictions must cover the dev split exactly")

    grader = Grader()
    evaluated = []
    for row in rows:
        reference = references[row["id"]]
        candidates = row.get("answers")
        if not isinstance(candidates, list) or not candidates or any(
            not isinstance(answer, str) for answer in candidates
        ):
            raise ValueError(f"Invalid candidate list for {row['id']}")
        question = KrillionQuestion(
            reference["date"],
            reference["prompt_id"],
            reference["question"],
            [
                KrillionAnswerTier(tier, answers)
                for tier, answers in reference["answers"].items()
            ],
        )
        ranked = ranker.rank(question, candidates, validity_weight)
        if len(ranked) != len(candidates):
            raise ValueError(f"Ranker changed candidate count for {row['id']}")
        grades = {answer: grader.grade(question, answer) for answer in candidates}
        first_answer, selected = candidates[0], ranked[0].answer
        first_score = SCORES.get(grades[first_answer], 0)
        selected_score = SCORES.get(grades[selected], 0)
        oracle_score = max(SCORES.get(grader.grade(question, answer), 0) for answer in candidates)
        evaluated.append(
            {
                "id": row["id"],
                "first_answer": first_answer,
                "first_tier": grades[first_answer],
                "first_project_score": first_score,
                "selected_answer": selected,
                "selected_tier": grades[selected],
                "selected_project_score": selected_score,
                "oracle_best_project_score": oracle_score,
                "ranked_candidates": [asdict(candidate) for candidate in ranked],
            }
        )
    count = len(evaluated)
    summary = {
        "questions": count,
        "first_answer_match_rate": sum(row["first_tier"] != NO_MATCH for row in evaluated) / count,
        "selected_match_rate": sum(row["selected_tier"] != NO_MATCH for row in evaluated) / count,
        "first_mean_project_score": sum(row["first_project_score"] for row in evaluated) / count,
        "selected_mean_project_score": sum(row["selected_project_score"] for row in evaluated) / count,
        "oracle_best_mean_project_score": sum(row["oracle_best_project_score"] for row in evaluated) / count,
        "validity_weight": validity_weight,
    }
    result = {"summary": summary, "questions": evaluated}
    if output_path is not None:
        destination = Path(output_path)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write(destination, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="build grouped ranker examples")
    prepare.add_argument("--data-dir", type=Path, default=DEFAULT)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--annotations", type=Path)
    prepare.add_argument("--negatives-per-positive", type=int, default=1)
    prepare.add_argument("--validation-fraction", type=float, default=0.1)
    train = commands.add_parser("train", help="fine-tune BERT cross-encoder")
    train.add_argument("--dataset-dir", type=Path, required=True)
    train.add_argument("--output-dir", type=Path, required=True)
    train.add_argument("--model-name", default="bert-base-uncased")
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    evaluate = commands.add_parser("evaluate", help="rerank a saved dev prediction file")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--data-dir", type=Path, default=DEFAULT)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--model-dir", type=Path)
    evaluate.add_argument("--validity-weight", type=float, default=0.5)
    evaluate.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    if args.command == "prepare":
        result = build_ranker_dataset(
            args.output_dir,
            data_dir=args.data_dir,
            annotations_path=args.annotations,
            negatives_per_positive=args.negatives_per_positive,
            validation_fraction=args.validation_fraction,
        )
    elif args.command == "train":
        result = train_bert_cross_encoder(
            args.dataset_dir,
            args.output_dir,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
        )
    else:
        ranker = (
            BertCrossEncoderRanker(args.model_dir, device=args.device)
            if args.model_dir
            else AnswerBankBaseline()
        )
        result = evaluate_saved_predictions(
            args.predictions,
            ranker,
            data_dir=args.data_dir,
            validity_weight=args.validity_weight,
            output_path=args.output,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
