"""Run any Candidate's generate() on a Modal GPU. Use Candidate.on_modal() rather than this module directly."""
from contextlib import ExitStack
from dataclasses import replace

import modal

from candidate import Candidate
from scraper import KrillionQuestion

app = modal.App("krillion-candidates")

image = (
    # Python must match the local version: Modal sends candidates defined in a notebook as pickled code
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("torch", "transformers>=5.24.1", "accelerate", "peft", "requests", "beautifulsoup4")
    .add_local_python_source("candidate", "models", "scraper")
)

# Model weights are downloaded once into this volume and reused by later runs
hf_cache = modal.Volume.from_name("krillion-hf-cache", create_if_missing=True)

# LoRA adapters trained on Modal (notebooks/sft.ipynb); candidates load them from /adapters/<run>
ADAPTERS_DIR = "/adapters"
adapters = modal.Volume.from_name("krillion-adapters", create_if_missing=True)


@app.cls(image=image, gpu="L4", volumes={"/root/.cache/huggingface": hf_cache, ADAPTERS_DIR: adapters}, timeout=60 * 60, scaledown_window=5 * 60)
class CandidateRunner:
    @modal.method()
    def generate_batch(self, candidate: Candidate, questions: list[KrillionQuestion], n: int) -> list[list[str]]:
        return candidate.generate_batch(questions, n)


class ModalCandidate(Candidate):
    def __init__(self, candidate: Candidate, gpu: str = "L4", timeout: int = 60 * 60, verbose: bool = False):
        self.candidate = candidate
        self.verbose = verbose
        self.name = candidate.name
        self.gpu = gpu
        self.timeout = timeout
        self._stack: ExitStack | None = None
        self._runner = None

    def __enter__(self) -> "ModalCandidate":
        self._stack = ExitStack()
        if self.verbose:  # image builds, container logs, download progress bars
            self._stack.enter_context(modal.enable_output())
        print(f"Running {self.name} on Modal ({self.gpu}); the first run builds the image and downloads the model, which takes a few minutes")
        self._stack.enter_context(app.run())
        self._runner = CandidateRunner.with_options(gpu=self.gpu, timeout=self.timeout)()
        return self

    def __exit__(self, *exc) -> None:
        self._runner = None
        self._stack.close()

    def generate(self, question: KrillionQuestion, n: int) -> list[str]:
        return self.generate_batch([question], n)[0]

    def generate_batch(self, questions: list[KrillionQuestion], n: int) -> list[list[str]]:
        if self._runner is None:
            raise RuntimeError("Use it in a with block: `with candidate.on_modal() as remote: ...`")
        # Candidates should not see the answers, and the answer lists can be large
        stripped = [replace(q, answers=[]) for q in questions]
        return self._runner.generate_batch.remote(self.candidate, stripped, n)

    def __repr__(self) -> str:
        return f"ModalCandidate(name={self.name!r}, gpu={self.gpu!r})"
