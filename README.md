# krillion-lm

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
