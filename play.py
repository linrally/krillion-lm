"""Demo: an LLM plays Krillion (krillion.io) in a real browser.

Plays the Unlimited ("endless dive") mode, so the daily dive is left alone.
The player is any candidate from models.py, so the demo can use exactly what was evaluated:

    uv run --with playwright python play.py                              # gemini-list: 10 tries, rarest first
    uv run --with playwright python play.py --model gemini-krillion      # one shot, the evaluated Gemini setup
    uv run --with playwright python play.py --model qwen3-8b-krillion    # a Qwen model on a Modal GPU
    uv run --with playwright python play.py --list                       # every candidate name

List candidates ("-list") try up to --k answers, since a miss in the live game only
costs time; the others give one answer per prompt, as in the evaluation.
Hugging Face models run on Modal (allow a few minutes for the first answer while the
GPU starts and the weights load). API models need ECE661_BASE_URL and ECE661_API_KEY in .env.

One-time setup: uvx --from playwright playwright install chromium
"""

import argparse
import itertools
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from playwright.sync_api import Page, sync_playwright

from candidate import Candidate
from models import CANDIDATES, GPU, APIListCandidate, ask, make, runs_locally

URL = "https://krillion.io/unlimited/classic"

@contextmanager
def spinner(message: str):
    """Show an animated spinner and elapsed seconds on one terminal line until the block finishes."""
    done = threading.Event()
    start = time.time()

    def spin():
        for frame in itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
            if done.wait(0.1):
                break
            sys.stdout.write(f"\r  {frame} {message} {time.time() - start:.1f}s")
            sys.stdout.flush()
        sys.stdout.write("\r\033[K")  # clear the spinner line
        sys.stdout.flush()

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def score(page: Page) -> str:
    """The number shown in the SCORE panel."""
    return page.evaluate(
        """() => {
            const label = [...document.querySelectorAll('body *')].find(e => e.children.length === 0 && e.textContent.trim() === 'SCORE');
            const panel = label && label.parentElement;
            return panel ? panel.innerText.replace('SCORE', '').trim() : '?';
        }"""
    )


def call_model(player: Candidate, question: str, k: int) -> list[str]:
    """Ask the player in a worker thread. Playwright's sync API runs an event loop on the
    main thread, and Modal warns about blocking calls made from inside one."""
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(player.generate_batch, [ask(question)], k).result()[0]


def with_rejections(prompt: str, rejected: list[str]) -> str:
    """The prompt, plus the answers the game already rejected, so the model gives new ones."""
    if not rejected:
        return prompt
    return f"{prompt}\n(Already tried and rejected, so give a different answer: {', '.join(rejected)})"


def play_prompt(page: Page, player: Candidate, k: int, max_rounds: int) -> dict:
    """Play one prompt until a hit, the timer ends, or the model runs out of new answers.

    Each round asks the model for up to k answers. After a miss the next round tells it
    which answers were rejected; a round with no new answers ends the prompt.
    Returns what happened, for the end-of-dive summary.
    """
    box = page.locator("input.ds-input")
    prompt = page.locator(".prompt").first.inner_text().strip()
    count = page.locator(".ds-prompt-count").first.inner_text().strip()
    print(f"\n{'─' * 60}\n{count}: {prompt}")
    result = {"prompt": prompt, "hit": None, "tries": 0, "model_seconds": 0.0}
    tried: list[str] = []
    for round_ in range(1, max_rounds + 1):
        t0 = time.time()
        label = f"asking {player.name}…" if round_ == 1 else f"asking again (round {round_}, {len(tried)} rejected)…"
        with spinner(label):
            answers = call_model(player, with_rejections(prompt, tried), k)
        result["model_seconds"] += time.time() - t0
        seen = {t.lower() for t in tried}
        new = [a for a in dict.fromkeys(answers) if a and a.lower() not in seen]
        print(f"  model replied in {time.time() - t0:.1f}s: {', '.join(answers) or '(nothing)'}")
        if not new:
            print("  no new answers; giving up on this prompt")
            break
        for answer in new:
            if not box.is_visible():
                print("  input closed (timer ran out?)")
                return result
            result["tries"] += 1
            print(f"  try {result['tries']}: {answer} … ", end="", flush=True)
            box.fill(answer)
            box.press("Enter")
            tried.append(answer)
            # A hit removes the input box; a miss leaves it there
            try:
                box.wait_for(state="hidden", timeout=1500)
            except Exception:
                print("miss")
                continue
            page.wait_for_timeout(800)  # let the score panel update
            print(f"HIT  (score now {score(page)})")
            result["hit"] = answer
            return result
    else:
        print(f"  no hit after {max_rounds} rounds")
    # Without this the main loop would see the open input box and start the prompt over
    print("  waiting for the timer…")
    try:
        box.wait_for(state="hidden", timeout=180_000)
    except Exception:
        pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gemini-list", help="a candidate name from models.py (see --list)")
    parser.add_argument("--k", type=int, default=10, help="answers to try per prompt, for list candidates")
    parser.add_argument("--gpu", help="Modal GPU for Hugging Face models (default: L4, or H100 for the big ones)")
    parser.add_argument("--rounds", type=int, default=5, help="times to re-ask the model after misses, per prompt")
    parser.add_argument("--list", action="store_true", help="print the candidate names and exit")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--slow", type=int, default=150, help="ms between browser actions, so it can be watched")
    args = parser.parse_args()

    if args.list:
        print("\n".join(CANDIDATES))
        return
    candidate = make(args.model)
    k = args.k if isinstance(candidate, APIListCandidate) else 1
    where = "locally via the API" if runs_locally(candidate) else f"on Modal ({args.gpu or GPU.get(args.model, 'L4')})"
    print(f"Player: {candidate.name} · {k} answer{'s' * (k != 1)} per prompt · runs {where} · {'headless' if args.headless else 'visible browser'}")
    results = []
    with ExitStack() as stack:
        player = candidate if runs_locally(candidate) else stack.enter_context(candidate.on_modal(gpu=args.gpu or GPU.get(args.model, "L4")))
        # Load the model before the game starts, so the first prompt's timer isn't spent waiting for a GPU
        t0 = time.time()
        with spinner("loading the model (a Modal GPU can take a few minutes)…" if not runs_locally(candidate) else "checking the API…"):
            warmup = call_model(player, "Name a fruit", k)
        print(f"Model ready in {time.time() - t0:.1f}s (test answer for 'Name a fruit': {', '.join(warmup) or '(nothing)'})")

        p = stack.enter_context(sync_playwright())
        print("Opening browser…")
        browser = p.chromium.launch(headless=args.headless, slow_mo=args.slow)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        print(f"Loading {URL}")
        page.goto(URL, wait_until="load")
        page.locator("button.ds-begin-btn").click(force=True)  # the button pulses, so it never counts as "stable"
        print("Dive started")

        box = page.locator("input.ds-input")
        descend = page.get_by_role("button", name=re.compile("DESCEND", re.I))
        surface = page.get_by_role("button", name=re.compile("SURFACE", re.I))
        idle_since = time.time()
        while time.time() - idle_since < 40:
            if box.is_visible():
                results.append(play_prompt(page, player, k, args.rounds))
                idle_since = time.time()
            elif descend.is_visible():
                print(f"  descending… score so far: {score(page)}")
                descend.click(force=True)
                idle_since = time.time()
            elif surface.first.is_visible():
                print(f"  surfacing… score: {score(page)}")
                surface.first.click(force=True)
                page.wait_for_timeout(3000)  # let the results screen appear
                break
            page.wait_for_timeout(300)

        hits = [r for r in results if r["hit"]]
        print(f"\n{'═' * 60}\nDive over. Final score: {score(page)}")
        print(f"  prompts played: {len(results)} · answered: {len(hits)} · missed: {len(results) - len(hits)}")
        if hits:
            print(f"  first-try hits: {sum(r['tries'] == 1 for r in hits)} · average tries per hit: {sum(r['tries'] for r in hits) / len(hits):.1f}")
        if results:
            print(f"  average model time: {sum(r['model_seconds'] for r in results) / len(results):.1f}s")
        for r in results:
            outcome = f"{r['hit']} (try {r['tries']})" if r["hit"] else f"no hit ({r['tries']} tries)"
            print(f"    {r['prompt'][:45]:45}  {outcome}")
        page.screenshot(path="krillion_final.png")
        print("Saved krillion_final.png")
        if not args.headless:
            input("Press Enter to close the browser…")
        browser.close()


if __name__ == "__main__":
    main()
