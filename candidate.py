from abc import ABC, abstractmethod
from functools import cache

from scraper import KrillionQuestion


class Candidate(ABC):
    name: str = "candidate"

    @abstractmethod
    def generate(self, question: KrillionQuestion, n: int) -> list[str]: ...

    def generate_batch(self, questions: list[KrillionQuestion], n: int) -> list[list[str]]:
        """n answers for each question. Override to generate in parallel (e.g. one padded GPU batch)."""
        return [self.generate(q, n) for q in questions]

    def on_modal(self, gpu: str = "L4", timeout: int = 60 * 60, verbose: bool = False) -> "Candidate":
        """Return a copy of this candidate whose generate() runs on a Modal GPU.

        Use it as a context manager, which starts and stops the Modal app:

            with candidate.on_modal(gpu="L4") as remote:
                report = Evaluator(remote, grader).evaluate(dives)

        The candidate is pickled and sent to Modal, so keep heavy state (model
        weights) out of its attributes: load it lazily, e.g. with load_causal_lm().
        Pass verbose=True to see Modal's build output and the container's logs.
        """
        from modal_runner import ModalCandidate  # imported here so modal stays optional

        return ModalCandidate(self, gpu=gpu, timeout=timeout, verbose=verbose)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def default_device() -> str:
    import torch

    # MPS (Apple GPU) crashes with this PyTorch on macOS 14, so it is not used
    return "cuda" if torch.cuda.is_available() else "cpu"


@cache
def load_causal_lm(model_name: str, device: str | None = None, adapter: str | None = None):
    """Load (once per process) a Hugging Face causal LM and its tokenizer, optionally with a LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or default_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"  # batched generation: prompts must end where generation starts
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model
