from abc import ABC, abstractmethod

from scraper import KrillionQuestion


class Candidate(ABC):
    name: str = "candidate"

    @abstractmethod
    def generate(self, question: KrillionQuestion, n: int) -> list[str]: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"

