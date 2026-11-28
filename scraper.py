import requests
from dataclasses import dataclass
from bs4 import BeautifulSoup
import sys

@dataclass
class KrillionAnswerTier:
   rarity: str 
   valid_answers: list[str]

@dataclass
class KrillionQuestion:
    dive_id: str
    prompt_id: str
    question: str
    answers: list[KrillionAnswerTier]

@dataclass
class KrillionDive:
    dive_id: str
    questions: list[KrillionQuestion]

class Scraper:
    def __init__(self):
        self.base_url = "https://krilliongame.com/krillion-answers"

    def fetch_bs4(self, dive_id):
        url = f"{self.base_url}/{dive_id}/"
        response = requests.get(url)
        soup = BeautifulSoup(response.text, "html.parser")
        return soup

    def get_question_from_prompt_section(self, section):
        question = section.select_one("h2 > span:nth-child(2)")
        question_text = question.get_text(strip=True)

        return question_text

    def get_answers_from_prompt_section(self, section):
        answer_full = section.select_one("div > details > div")

        answers = []
        for answer_tier in answer_full.select(":scope > div"):
            answer_tier_title = answer_tier.select_one("h3")

            answer_tier_title_text = str(answer_tier_title.contents[0]).strip()

            valid_answers = []
            answer_tier_list = answer_tier.select("ul > li")
            for answer in answer_tier_list:
                text = str(answer.contents[0]).strip()
                valid_answers.append(text)
            
            answer = KrillionAnswerTier(answer_tier_title_text, valid_answers)
            answers.append(answer)

        return answers

    def get_one(self, dive_id, prompt_id) -> KrillionQuestion:
        soup = self.fetch_bs4(dive_id)

        section = soup.select_one(f"#{prompt_id}.answer-block")

        question_text = self.get_question_from_prompt_section(section)
        answers = self.get_answers_from_prompt_section(section)

        return KrillionQuestion(dive_id, prompt_id, question_text, answers)


    def get_all(self, dive_id) -> KrillionDive:
        soup = self.fetch_bs4(dive_id)

        questions = []
        sections = soup.select(".answer-block")
        for section in sections:
            prompt_id = str(section.get("id"))

            question_text = self.get_question_from_prompt_section(section)
            answers = self.get_answers_from_prompt_section(section)

            question = KrillionQuestion(dive_id, prompt_id, question_text, answers)
            questions.append((question))

        return KrillionDive(dive_id, questions) 

if __name__ == "__main__":
    scraper = Scraper()

    if len(sys.argv) > 1:
        dive_id = sys.argv[1]  
        if len(sys.argv) > 2:
            prompt_id = sys.argv[2]
            question = scraper.get_one(dive_id, prompt_id)
            print(question)
            sys.exit()
        else:
            dive = scraper.get_all(dive_id)
            print(dive)
    else:
        print(f"Usage: python {sys.argv[0]} <dive_id> [prompt_id]")
        sys.exit(2)


