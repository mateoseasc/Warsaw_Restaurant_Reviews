"""Run the whole analysis, from the frozen raw data to the notebook, with one command.

Starts from the raw files in data/raw/ (gosom search + Apify reviews, collected 13 Nov 2026).
The collection steps are NOT re-run: they cost money, need API keys and Google changes its
reviews every day, so a new run would give a different data set. The same goes for the
Gemini reference labels (data/processed/llm_labels.csv): they are frozen, like hand labels.

    gosom (Docker)          -> data/raw/gosom_polish_2026-11-13.json     (not re-run)
    collect_reviews.py      -> data/raw/apify_reviews_2026-11-13.json    (not re-run)
    label_with_llm.py       -> data/processed/llm_labels.csv             (not re-run)

Usage:
    python pipeline.py                     # all steps
    python pipeline.py --from find_topics  # resume from one step
    python pipeline.py --notebook          # all steps, then re-run notebooks/analysis.ipynb
"""
import argparse
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

STEPS = [
    "select_restaurants",  # gosom places -> 52 restaurants
    "clean_reviews",       # Apify reviews -> 3,519 reviews with text
    "split_sentences",     # reviews -> 11,212 sentences
    "lemmatize_words",     # sentences -> lemmas (only for topic labels)
    "embed_sentences",     # sentences -> MiniLM vectors
    "find_topics",         # vectors -> 64 BERTopic topics
    "map_aspects",         # topics -> 5 aspects (hand mapping)
    "score_sentiment",     # sentences -> XLM-R sentiment
]


def run_notebook():
    # the notebook kernel starts "python" from PATH: put this environment first
    env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                    "--execute", "--inplace", "analysis.ipynb"],
                   cwd=ROOT / "notebooks", env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="start", choices=STEPS, default=STEPS[0], help="first step to run")
    parser.add_argument("--notebook", action="store_true", help="re-run the notebook at the end")
    args = parser.parse_args()

    for step in STEPS[STEPS.index(args.start):]:
        print(f"\n=== {step} ===")
        start = time.time()
        importlib.import_module(step).main()
        print(f"--- {step} done in {time.time() - start:.0f} s")

    if args.notebook:
        print("\n=== notebook ===")
        run_notebook()


if __name__ == "__main__":
    main()
