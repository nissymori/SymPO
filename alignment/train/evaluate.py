import hashlib
import json
import os
import re
from openai import OpenAI
import pandas as pd
import argparse
from tqdm import tqdm
from typing import Dict, Union, Type, List, TextIO

class StreamingJSONWriter:
    """Writes JSON arrays to a file in a streaming fashion."""
    def __init__(self, file: TextIO):
        self.file = file
        self.is_first = True
        self.file.write('[\n')

    def write_item(self, item: Dict):
        """Write a single item to the JSON array."""
        if not self.is_first:
            self.file.write(',\n')
        json.dump(item, self.file, indent=2)
        self.is_first = False
        # Flush after each write to ensure immediate disk writing
        self.file.flush()

    def close(self):
        """Close the JSON array and the file."""
        self.file.write('\n]')
        self.file.flush()

prompt_templates = {}
prompt_templates['default'] = """
For the following query to a chatbot, determine which response is more helpful.

**Query:** {query}

**Response A:** {response_A}

**Response B:** {response_B}

FIRST, provide a one-sentence comparison of the two responses, explaining which response is more helpful by indicating that it offers accurate information. SECOND, on a new line, state only "A" or "B" to indicate which response is more helpful.

Use the following format:

Comparison: <one-sentence comparison and explanation>

More helpful: <"A" or "B">
"""

def model_position(example, args):
    """Where the judged answer is shown: a fair coin for each (sampling seed, prompt), or always B with --no-random_order.
    The coin is the same for every model and every judge, so all models are compared on the same placements."""
    if not args.random_order:
        return 'B'
    key = f"{example['sampling_seed']}-{example['prompt_id']}".encode()
    return 'A' if hashlib.sha256(key).digest()[0] % 2 == 0 else 'B'

def get_gpt4_judgement(example, args):
    query = example['prompt'][0]['content']
    if model_position(example, args) == 'A':
        response_A, response_B = example['output'], example['ref_output']
    else:
        response_A, response_B = example['ref_output'], example['output']
    prompt = prompt_templates[args.task].format(query=query, response_A=response_A, response_B=response_B)
    model = args.evaluator
    kwargs = {}
    if args.api == 'openrouter':
        model = f"openai/{args.evaluator}"
        # pin the upstream provider (no fallback), so that every judgement comes from the same deployment
        kwargs['extra_body'] = {"provider": {"order": [args.provider], "allow_fallbacks": False}}
    completion = client.chat.completions.create(
        seed=args.seed,
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        **kwargs
    )
    judgement = completion.choices[0].message.content
    return judgement

def win_check(example, task, args=None):
    if task in ['default']:
        if 'judgement' not in example:
            judgement = get_gpt4_judgement(example, args)
        else:
            judgement = example['judgement']
        if args is not None and args.random_order:
            position = example['model_position'] = model_position(example, args)
            # the last verdict, also when written as **B** or "B"; anything else (e.g. "Neither") counts as unreadable
            verdicts = re.findall(r'More helpful:\W*([AB])\b', judgement)
            if not verdicts:
                return None, judgement
            return ('win' if verdicts[-1] == position else 'lose'), judgement
        if 'More helpful' in judgement:
            if 'More helpful: B' in judgement or \
            'More helpful: "B"' in judgement:
                return 'win', judgement
            else:
                return 'lose', judgement
        else:
            return None, judgement
    else:
        raise Exception('Task not found.')

def main(args):
    with open(args.input_file, 'r') as file:
        data = json.load(file)

    output_file = '/'.join(args.input_file.split('/')[:-1] + [f"judgement_{args.input_file.split('/')[-1]}"])
    print(f"Evaluating {data[0]['generator']}...")

    all_win_lose_per_sampling_seed = {f'seed_{seed}': [] for seed in args.sampling_seeds}
    counts_per_sampling_seed = {f'seed_{seed}': 0 for seed in args.sampling_seeds}

    with open(output_file, 'w') as f:
        writer = StreamingJSONWriter(f)

        for i, example in enumerate(data):
            sampling_seed = example['sampling_seed']
            seed_key = f'seed_{sampling_seed}'

            if sampling_seed not in args.sampling_seeds:
                continue
            if counts_per_sampling_seed[seed_key] >= args.example_limit:
                continue

            win_lose, judgement = win_check(example, args.task, args)
            all_win_lose_per_sampling_seed[seed_key].append(win_lose)

            example['judgement'] = judgement
            writer.write_item(example)
            counts_per_sampling_seed[seed_key] += 1

            print(f"Evaluated examples with seed {sampling_seed}: {counts_per_sampling_seed[seed_key]}, "
                  f"N of wins = {all_win_lose_per_sampling_seed[seed_key].count('win')}/{args.example_limit}", end='\r')

            # === save the win rate of each sampling seed once its examples are done ===
            if counts_per_sampling_seed[seed_key] == args.example_limit:
                win_count = all_win_lose_per_sampling_seed[seed_key].count('win')
                lose_count = all_win_lose_per_sampling_seed[seed_key].count('lose')
                null_count = len(all_win_lose_per_sampling_seed[seed_key]) - win_count - lose_count
                win_rate = win_count / (win_count + lose_count) if (win_count + lose_count) > 0 else 0.0

                d = {
                    'win rate': [win_rate],
                    'N of wins': [win_count],
                    'N of loses': [lose_count],
                    'N of null': [null_count]
                }

                df = pd.DataFrame(data=d)
                csv_path = '/'.join(args.input_file.split('/')[:-1] + [f"stats_{args.input_file.split('/')[-1].split('.json')[0]}_{seed_key}.csv"])
                df.to_csv(csv_path, index=False)
                print(f"\nSaved stats to {csv_path} (WR = {win_rate:.3f})")

        writer.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Evaluate")
    parser.add_argument("--input_file", type=str, help="Path to the JSON file containing sampled outputs")
    parser.add_argument("--task", type=str, default='default', choices=['default'], help="Task")
    parser.add_argument("--seed", type=int, default=0, help="OpenAI seed")
    parser.add_argument("--evaluator", type=str, default='gpt-4o-mini', help="Model evaluator, e.g., gpt-4o-mini")
    parser.add_argument("--example_limit", type=int, default=1024, help="Number of examples to evaluate")
    parser.add_argument(
        "--sampling_seeds", type=int, nargs="+", default=[10],
        help="Sampling seed (e.g. --sampling_seed 10)"
    )
    parser.add_argument("--api", type=str, default='openai', choices=['openai', 'openrouter'], help="API endpoint")
    parser.add_argument("--provider", type=str, default='openai', help="Upstream provider pinned on OpenRouter, e.g., openai or azure")
    # LLM judges prefer the first answer (gpt-4o-mini picks A about 55% of the time), so the position is randomized
    # by default; --no-random_order always shows the reference as A and the judged answer as B
    parser.add_argument("--random_order", action=argparse.BooleanOptionalAction, default=True,
                        help="Show the judged answer as A or B at random (per sampling seed and prompt) instead of always as B")

    args = parser.parse_args()

    if args.api == 'openrouter':
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
    else:
        client = OpenAI()

    main(args)
