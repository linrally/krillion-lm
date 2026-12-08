# krillion-lm

## FLAN A/B/C LoRA training (Colab)

Select a Colab GPU runtime, clone this repository, and install dependencies with
`pip install -e .` using a Python version supported by pyproject.toml. Materialize
the Git LFS data before use. Use the existing processed v1 dataset, or prepare it
once with `python -m shared_experiments prepare`. Mount Google Drive and put run
outputs there so Colab disconnects do not delete completed adapters.

```bash
python train_flan.py --stage A --output-dir /content/drive/MyDrive/krillion/flan-A
python train_flan.py --stage B --parent-adapter /content/drive/MyDrive/krillion/flan-A --output-dir /content/drive/MyDrive/krillion/flan-B
python train_flan.py --stage C --parent-adapter /content/drive/MyDrive/krillion/flan-A --output-dir /content/drive/MyDrive/krillion/flan-C
```

A trains all tiers for 1,000 optimizer steps. B/C independently load A and train
300 more steps, with fresh optimizers: B uses Deep cut only; C uses all tiers.
All runs validate on the same Deep cut development examples. Final adapters are
compared, without early stopping or best-checkpoint selection. No test answers
are used. LoRA targets q/v with rank 16, alpha 32, dropout .05. Effective batch
size is 16; if memory is tight use `--batch-size 2 --gradient-accumulation 8`
consistently for B/C. Output directories must be new; resume is not implemented.

For a GPU smoke test, run A with `--steps 2 --limit-examples 16`, then branch B/C
from that smoke adapter with the same flags and separate output directories.
Inspect that only LoRA parameters are trainable. Do not use smoke checkpoints
in the final experiment. Full GPU training has to be verified in Colab.

Reload a saved run for your existing ExperimentCandidate adapter:

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from peft import PeftModel
from shared_experiments import read
from pathlib import Path

run = Path('/content/drive/MyDrive/krillion/flan-A')
config = read(run / 'run_config.json')
base = AutoModelForSeq2SeqLM.from_pretrained(
    config['base_model'], revision=config['base_revision'])
model = PeftModel.from_pretrained(base, run).to('cuda').eval()
tokenizer = AutoTokenizer.from_pretrained(run)
```

Use the shared request input_text and seed inside your generation adapter.
Evaluate untuned/A/B/C with identical Deep cut prompts and decoding settings.
Each run saves configuration, parent/dataset hashes, loss history, validation
metrics, tokenizer and final adapter. No selector or candidate-pool code is added.

## Shared experiments

Run `python -m shared_experiments prepare` once to freeze `data/processed/v1`.
Preparation refuses to overwrite existing data. Train uses sampled answers before
November; dev uses November 1–14 (98 questions), test November 15–30 (112).
Repeated normalized question text is assigned to the latest split. Related
paraphrases can remain. Samples appear alphabetically biased; empty rarity tiers
cannot supply targets. See the generated manifest and cleaning report.

```python
from shared_experiments import load_examples, generate_predictions, grade_predictions
from grader import Grader

train = load_examples('train')
dev = load_examples('dev')
# Train your model on input_text -> target_answer. Select settings on dev only.
# candidate = YourAdapter(...)
# path = generate_predictions(candidate, 'dev', 'runs/my-model-dev', metadata={
#     'checkpoint': 'your checkpoint', 'status': 'tuned',
#     'training': {}, 'generation': {}, 'software_versions': {}, 'hardware': '...'
# })
# grade_predictions(path, Grader(), output_dir='runs/my-model-dev/strict')
```

Adapters expose `name` and `generate(request, n, seed) -> list[str]`. Requests
contain question, target_tier, input_text, date, prompt_id and id, never answer
keys. Honor the supplied seed in your framework and return exactly n strings.
Both owners use the shared prompt, Deep cut target and five answers (defaults).
Save checkpoint, training/decoding settings, versions and compute in metadata.
Model-specific training/tokenization remains the owner's responsibility.

CLI: `python -m shared_experiments generate --candidate my_module:factory
--split dev --output runs/example` (enter on one line). The factory takes no
arguments. Regrade with `python -m shared_experiments grade --predictions
runs/example/predictions.jsonl --output runs/example/strict`; add `--fuzzy` for
Rally's fuzzy grader. Output directories must be new. Failed generation retains
partial predictions but cannot be scored. No automatic resume is provided.

Scores are fixed from Plankton=1 to One in a Krillion=5. Too clever is recorded
as a listed match with rarity zero, a project convention rather than game rules.
Best-of-five is an oracle metric. Freeze configurations before test evaluation;
the preliminary notebook already inspected November data. Record all LLM use
and teammate contributions in the required submission document.

## Install UV (once)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Sync packages
```bash
uv sync
```

## Run python file

```bash
uv run something.py
```

## Run Jupyter Notebook

```bash
cd notebooks
uv run --with jupyter jupyter lab
```

## Add package to UV
```bash
uv add numpy
```
