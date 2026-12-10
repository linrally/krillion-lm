import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from candidate_ranker import (
    AnswerBankBaseline,
    _new_cross_encoder,
    _select_device,
    build_ranker_dataset,
    evaluate_saved_predictions,
)
from grader import Grader
from scraper import KrillionAnswerTier, KrillionQuestion
from shared_experiments import write


class FakeTensor:
    def __getitem__(self, _index):
        return self

    def squeeze(self, _dimension):
        return self


class FakeModule:
    def __init__(self, *_args, **_kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class FakeLayer(FakeModule):
    def forward(self, _tensor):
        return FakeTensor()


class FakeTorch:
    class nn:
        Module = FakeModule
        Dropout = FakeLayer
        Linear = FakeLayer


class CandidateRankerTests(unittest.TestCase):
    def test_device_selection_uses_mps_when_cuda_is_unavailable(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            device=lambda name: name,
        )
        self.assertEqual(_select_device(torch), "mps")

    def test_device_selection_allows_explicit_cpu(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: True),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
            device=lambda name: name,
        )
        self.assertEqual(_select_device(torch, "cpu"), "cpu")

    def test_device_selection_rejects_unavailable_explicit_mps(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            device=lambda name: name,
        )
        with self.assertRaisesRegex(RuntimeError, "MPS was requested"):
            _select_device(torch, "mps")

    def test_auto_device_selection_does_not_fall_back_to_cpu(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            device=lambda name: name,
        )
        with self.assertRaisesRegex(RuntimeError, "No supported accelerator"):
            _select_device(torch)

    def test_cross_encoder_accepts_token_type_ids_and_passes_them_to_bert(self):
        token_types = object()

        class FakeEncoder(FakeModule):
            config = SimpleNamespace(hidden_size=4)

            def forward(self, input_ids, attention_mask, token_type_ids=None):
                self.received_token_type_ids = token_type_ids
                return SimpleNamespace(last_hidden_state=FakeTensor())

        encoder = FakeEncoder()

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(_model_name):
                return encoder

        model = _new_cross_encoder(FakeTorch, FakeAutoModel, "test-bert", 6)
        model(input_ids=object(), attention_mask=object(), token_type_ids=token_types)

        self.assertIs(encoder.received_token_type_ids, token_types)

    def test_baseline_ranks_known_rare_answers_ahead_of_unknowns(self):
        question = KrillionQuestion(
            "2026-11-01",
            "prompt-p1",
            "Name an animal",
            [
                KrillionAnswerTier("Plankton", ["cat"]),
                KrillionAnswerTier("Deep cut", ["quokka"]),
            ],
        )
        ranked = AnswerBankBaseline(Grader()).rank(
            question, ["unknown", "cat", "quokka"]
        )
        self.assertEqual([row.answer for row in ranked], ["quokka", "cat", "unknown"])
        self.assertEqual(ranked[0].validity_probability, 1.0)
        self.assertEqual(ranked[-1].validity_probability, 0.0)
        self.assertEqual(ranked[0].rarity_score, 4 / 5)

    def test_dataset_uses_training_only_and_splits_by_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data"
            source.mkdir()
            write(
                source / "train_examples.json",
                [
                    {
                        "id": f"train-{question}",
                        "question": f"Question {question}",
                        "target_tier": "Deep cut",
                        "target_answer": f"positive {question}",
                    }
                    for question in range(1, 5)
                ],
            )
            write(source / "dev_examples.json", [])
            write(source / "test_examples.json", [])
            output = root / "ranker"
            summary = build_ranker_dataset(
                output, data_dir=source, negatives_per_positive=1, seed=5
            )

            train_rows = [
                json.loads(line)
                for line in (output / "train.jsonl").read_text().splitlines()
            ]
            validation_rows = [
                json.loads(line)
                for line in (output / "validation.jsonl").read_text().splitlines()
            ]
            train_questions = {row["question_id"] for row in train_rows}
            validation_questions = {row["question_id"] for row in validation_rows}
            self.assertTrue(train_questions.isdisjoint(validation_questions))
            self.assertEqual(summary["questions"], 4)
            self.assertTrue(any(row["is_valid"] for row in train_rows + validation_rows))
            weak = [
                row
                for row in train_rows + validation_rows
                if row["label_source"] == "synthetic_question_mismatch"
            ]
            self.assertTrue(weak)
            self.assertTrue(all(row["sample_weight"] == 0.1 for row in weak))

    def test_dataset_accepts_reviewed_train_labels_but_rejects_dev_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "data"
            source.mkdir()
            write(
                source / "train_examples.json",
                [
                    {
                        "id": f"train-{question}",
                        "question": f"Question {question}",
                        "target_tier": "Deep cut",
                        "target_answer": f"positive {question}",
                    }
                    for question in (1, 2)
                ],
            )
            train_annotations = root / "train-annotations.jsonl"
            train_annotations.write_text(
                json.dumps(
                    {
                        "question_id": "train-1",
                        "question": "Question 1",
                        "answer": "reviewed answer",
                        "is_valid": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            build_ranker_dataset(
                root / "ranker", data_dir=source, annotations_path=train_annotations
            )
            rows = [
                json.loads(line)
                for name in ("train.jsonl", "validation.jsonl")
                for line in (root / "ranker" / name).read_text().splitlines()
            ]
            reviewed = next(row for row in rows if row["answer"] == "reviewed answer")
            self.assertTrue(reviewed["is_valid"])
            self.assertIsNone(reviewed["tier"])
            self.assertEqual(reviewed["label_source"], "human_annotation")

            dev_annotations = root / "dev-annotations.jsonl"
            dev_annotations.write_text(
                json.dumps(
                    {
                        "question_id": "dev-1",
                        "question": "Question dev",
                        "answer": "dev answer",
                        "is_valid": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not from the training split"):
                build_ranker_dataset(
                    root / "other-ranker",
                    data_dir=source,
                    annotations_path=dev_annotations,
                )

    def test_evaluate_saved_predictions_compares_first_selected_and_oracle(self):
        class PickRare:
            def rank(self, question, candidates, validity_weight=0.5):
                return AnswerBankBaseline().rank(question, candidates, validity_weight)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(
                root / "dev_references.json",
                [
                    {
                        "id": "dev-1",
                        "date": "2026-11-01",
                        "prompt_id": "prompt-p1",
                        "question": "Name an animal",
                        "answers": {
                            "Plankton": ["cat"],
                            "Deep cut": ["quokka"],
                        },
                    }
                ],
            )
            predictions = root / "predictions.jsonl"
            predictions.write_text(
                json.dumps({"id": "dev-1", "answers": ["cat", "quokka", "unknown"]})
                + "\n",
                encoding="utf-8",
            )
            result = evaluate_saved_predictions(predictions, PickRare(), data_dir=root)
            summary = result["summary"]
            self.assertEqual(summary["first_mean_project_score"], 1)
            self.assertEqual(summary["selected_mean_project_score"], 4)
            self.assertEqual(summary["oracle_best_mean_project_score"], 4)


if __name__ == "__main__":
    unittest.main()
