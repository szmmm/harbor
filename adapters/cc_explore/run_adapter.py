"""Generate the cc-explore five-task Harbor pilot."""

import argparse
from pathlib import Path

from adapter import HERE, generate

if __name__ == "__main__":
    datasets = HERE.parent.parent / "datasets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=datasets / "ddb-explore")
    parser.add_argument(
        "--prompts", type=Path, default=datasets / "ddb-explore.prompts.jsonl"
    )
    parser.add_argument("--out", type=Path, default=datasets / "cc-explore-5")
    args = parser.parse_args()
    generate(args.source, args.prompts, args.out)
    print(args.out)
