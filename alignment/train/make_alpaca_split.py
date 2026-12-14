"""
Hold out test prompts from the Alpaca comparison data.

comparison_data_v2.json has no split field, so get_alpaca_comparison returns the same prompts for training and testing.
This writes comparison_data_v2_split.json: the same rows with a split field. The test split is 2,000 random prompts, as
many as UltraFeedback's test_prefs, out of those that form a preference pair. get_alpaca_comparison_split reads it.

Run from alignment/: python train/make_alpaca_split.py
"""

import json
import random
from pathlib import Path

N_TEST = 2000
SEED = 0


def forms_pair(row):
    """The rule of get_alpaca_comparison: at least two scored responses that are not all tied."""
    scores = [
        r["score"]
        for r in row["responses_and_scores"]
        if isinstance(r.get("response"), str)
        and isinstance(r.get("score"), (int, float))
    ]
    return len(scores) >= 2 and max(scores) > min(scores)


def main():
    data_dir = Path(__file__).resolve().parent / "data"
    with open(data_dir / "comparison_data_v2.json", encoding="utf-8") as f:
        rows = json.load(f)

    pairs = [i for i, row in enumerate(rows) if forms_pair(row)]
    test = set(random.Random(SEED).sample(pairs, N_TEST))
    for i, row in enumerate(rows):
        row["split"] = "test" if i in test else "train"

    path = data_dir / "comparison_data_v2_split.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f"{len(pairs)} pairs: {len(pairs) - N_TEST} train, {N_TEST} test -> {path}")


if __name__ == "__main__":
    main()
