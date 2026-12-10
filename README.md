# krillion-lm

The repo is the authoritative copy of the experiment. Colab provides the GPU;
Google Drive is working storage and backup for new training runs.

## Project layout

| Location | Responsibility |
|---|---|
| `notebooks/train_flan.ipynb` | Single FLAN training implementation, settings, plots, reloads, and development evaluation |
| `shared_experiments/` | Shared data preparation, prompts, prediction saving, and grading orchestration |
| `data/` | Raw sources and frozen `processed/v1` splits, tracked with Git LFS |
| `grader.py`, `evaluator.py` | Rally's original matching and evaluation code |
| `results/<experiment>/` | Completed adapters, training records, predictions, and scores |
| `tests/` | Local checks that require no GPU or model downloads |

`notebooks/exploration.ipynb` and `notebooks/eval.ipynb` preserve the original
exploration and preliminary FLAN baseline. Use `train_flan.ipynb` for the current
A/B/C experiment. The duplicate `train_flan.py` CLI has been retired.

## Use the completed experiment in Colab

1. Select **Runtime ? Change runtime type ? T4 GPU**.
2. Make a checkout of the intended repo revision available in the runtime. GitHub
   notebook access does not automatically clone/authenticate terminal Git.
3. Install Git LFS and run `git lfs pull` in the checkout. Both data and saved
   adapters must be actual payloads, not small LFS pointer files.
4. Open `notebooks/train_flan.ipynb` from the same revision and run its cells.
   The notebook installs its Colab dependencies; each run records actual versions.
5. Leave `MODE = "evaluate"` and `EXPERIMENT_NAME = "flan-abc-full-v1"` to use the
   completed repo adapters. Training cells skip automatically; Drive is not needed.
6. Set `RUN_DEVELOPMENT_EVALUATION = True` in the last evaluation cell when ready
   to generate and score answers. Saved predictions and grading reports go under
   `results/flan-abc-full-v1/dev-v1/`. Use a fresh evaluation name for a new run.

The base FLAN model downloads from Hugging Face at the exact recorded revision.
It is not stored in this repo. The notebook checks dataset hashes and imported
artifact hashes before loading the completed adapters. It never automatically
loads test answer references; freeze the protocol before final test evaluation.

If cloning a private repo is inconvenient, an ignored `krillion-colab.zip` can
transport a snapshot of the same checkout, including data and saved adapters.
Upload it through Colab's runtime Files sidebar. The notebook can extract it from
`/content/krillion-colab.zip`. Open/upload the notebook separately. ZIPs are not
versioned project sources; rebuild them after code changes rather than reusing
stale snapshots. Future runs record source-file hashes even without Git metadata.

## Train a new experiment

In the notebook choose `MODE = "smoke"` for a two-step check, or `MODE = "train"`
for a full experiment. Choose a new experiment name. Full Colab runs save to
`MyDrive/krillion/<experiment>/`; local runs use ignored `runs/`.

| Stage | Starts from | Training examples | Full optimizer steps |
|---|---|---|---:|
| A | Untuned FLAN-T5-base | All tiers | 1,000 |
| B | A's saved adapter | Deep cut only | 300 |
| C | The same A adapter | All tiers | 300 |

B/C independently reset optimizer/scheduler state and match additional training
compute, not epochs. Default effective batch size is 16, learning rate is 1e-4,
and LoRA uses rank 16, alpha 32, dropout 0.05 on q/v. All stages validate on the
same Deep cut development examples. Final adapters are compared without early
stopping. The notebook shows data passes, truncation, and loss plots.

Completed stages save their adapters at the end. Existing output directories are
never overwritten and interrupted training cannot resume. Save/commit code edits
before training: future configs record the repo revision and source hashes, but
browser-only notebook edits do not update the checkout's notebook file.

## Bring completed runs back into the repo

Copy the completed experiment directory from Drive to `results/<experiment>/`.
Keep the following together in each `A/`, `B/`, and `C/` directory:

```text
adapter_model.safetensors
adapter_config.json
tokenizer.json
tokenizer_config.json
run_config.json
metrics.json
loss_history.json
```

Also copy development prediction/grade directories and comparison summaries, if
produced. Preserve original configs and hashes; old Drive paths describe their
provenance and do not need rewriting. Exclude `training_args.bin`, caches, base
FLAN weights, and redundant generated model cards. Commit small records normally;
`.gitattributes` puts adapter weights and tokenizer payloads in Git LFS. Confirm
Git LFS is installed before staging/pushing. Leave Drive as backup after import.

The completed `results/flan-abc-full-v1/` bundle is already imported and reloadable
with the recorded Hugging Face base checkpoint. Its `import_manifest.json` lists
source hashes and omitted files. Development predictions and strict-grader reports
are imported under `results/flan-abc-full-v1/dev-v1/`, including `comparison.json`
and an import manifest verifying checkpoint/dataset hashes and 98-question
coverage for all four models. These are development results, not held-out test
results. Loss is not validity or rarity; compare saved generated answers using
the shared grader.

## Shared dataset and scoring

Use the existing `data/processed/v1/` artifacts. If absent, prepare once with
`python -m shared_experiments prepare`; preparation refuses to overwrite a version.
Training uses sampled answers before November (756 questions). Development uses
November 1?14 (98 questions); test uses November 15?30 (112 questions). Repeated
normalized question text belongs only to the latest split. Related paraphrases
can remain, and sampled answers appear alphabetically biased.

`load_examples("train")` and `load_examples("dev")` return question-plus-tier
inputs and targets. Models implement `name` and `generate(request, n, seed)`;
requests contain no reference answers. The notebook has the concrete FLAN adapter.
`generate_predictions` saves outputs independently of `grade_predictions`, so
Rally can regrade without regenerating answers.

Scores use fixed Plankton=1 through One in a Krillion=5. Too clever is recorded
as a listed match with rarity zero, a project convention rather than game rules.
Best-of-five is an oracle metric. Match failures can reflect aliases or missing
entries rather than factual invalidity. The preliminary notebook already examined
November questions; this test split is held out from fine-tuning, not pristine.

## Candidate ranker

The ranker is a separate post-generation step; it does not change the FLAN
generator or its saved prediction format. Prepare question-grouped examples from
the training split, then fine-tune the two-head BERT cross-encoder:

```bash
python candidate_ranker.py prepare --output-dir runs/ranker-data-v1
python candidate_ranker.py train --dataset-dir runs/ranker-data-v1 --output-dir runs/ranker-bert-v1
python candidate_ranker.py evaluate \
  --predictions results/flan-abc-full-v1/dev-v1/untuned/predictions.jsonl \
  --model-dir runs/ranker-bert-v1 \
  --output runs/ranker-bert-v1/untuned-dev.json
```

The prepared data uses known training answers as positive validity/tier labels.
It also creates low-weight cross-question answer swaps as weak negatives; they
can be valid by coincidence, so do not treat them as ground truth. Add reviewed
training-only candidates as JSONL annotations with `question_id`, `question`,
`answer`, and boolean `is_valid`; include `tier` for a valid answer when known.
See `data/ranker_annotations.example.jsonl` for a two-row example.
The builder rejects annotations from dev/test questions and keeps every
question wholly in either train or validation.
Training defaults to `--device auto`, which selects CUDA when available,
otherwise Apple MPS when available; it errors instead of silently falling back
to CPU if neither accelerator is available. Use `--device cpu` only when you
explicitly want CPU execution, or `--device cuda` / `--device mps` to select an
accelerator directly; evaluation accepts the same option. It prints
train/validation loss and weighted validity/tier accuracy after each epoch.

The baseline is an answer-bank reference: it puts listed, rarer answers first.
It uses the evaluation answer bank and is therefore an oracle ceiling, not a
deployable comparison. Compare the learned ranker to the saved first-answer
order, and inspect its selected-answer match rate and project score alongside
the answer-bank best-of-five oracle. Unmatched answers remain uncertain rather
than proven invalid. The BERT head predicts validity separately from tier;
its validity probability and expected normalized rarity are combined with a
configurable validity weight (default 0.5). No validity threshold is applied.
The initial sigmoid outputs are not calibrated probabilities; assess calibration
on reviewed examples before relying on them as probabilities or choosing a
validity threshold.

## Local checks and package management

Run `python -m unittest discover -s tests -v` for offline checks. GPU training and
adapter reloads are exercised by the notebook smoke mode. The notebook's Colab
setup uses the runtime's CUDA Torch; recorded package versions document each run.

For the project's existing uv workflow:

```bash
uv sync
uv run something.py
uv run --with jupyter jupyter lab
uv add numpy
```

Document teammate contributions and all LLM assistance in the required final
submission. Include training configurations, metrics, and selected answer-error
examples when presenting the experiment.
