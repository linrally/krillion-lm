# krillion-lm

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
