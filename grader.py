import difflib

from scraper import KrillionQuestion


QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


class Grader:
    NO_MATCH = "No match"

    def __init__(self, use_fuzzy: bool = False, fuzzy_cutoff: float = 0.9):
        self.use_fuzzy = use_fuzzy
        self.fuzzy_cutoff = fuzzy_cutoff
        self._indexes: dict[tuple[str, str], dict[str, str]] = {}

    @staticmethod
    def normalize(text: str) -> str:
        text = text.translate(QUOTES)
        return " ".join(text.lower().split())

    def index(self, question: KrillionQuestion) -> dict[str, str]:
        key = (question.dive_id, question.prompt_id)
        if key not in self._indexes:
            index = {}
            for tier in question.answers:
                for valid in tier.valid_answers:
                    # first tier listed wins if an answer appears in more than one
                    index.setdefault(self.normalize(valid), tier.rarity)
            self._indexes[key] = index
        return self._indexes[key]

    def grade(self, question: KrillionQuestion, answer: str) -> str:
        index = self.index(question)
        a = self.normalize(answer)
        if a in index:
            return index[a]
        if self.use_fuzzy:
            close = difflib.get_close_matches(a, index.keys(), n=1, cutoff=self.fuzzy_cutoff)
            if close:
                return index[close[0]]
        return self.NO_MATCH
