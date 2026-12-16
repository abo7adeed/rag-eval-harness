"""Command line entry point: download, evaluate, draw figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import download_squad, load_squad
from .evaluate import DEFAULT_CONFIGS, evaluate_all, write_results
from .figures import error_split, recall_curve

DEFAULT_DATA = Path("data/raw/dev-v1.1.json")
DEFAULT_OUT = Path("results")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("evaluate", help="run every configuration and write results/metrics.json")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run.add_argument("--limit", type=int, default=0, help="score only the first N questions")
    run.add_argument("--no-download", action="store_true", help="fail instead of downloading the data")
    run.add_argument("--no-figures", action="store_true")
    run.add_argument(
        "--oracle-sample",
        type=int,
        default=2000,
        help="questions used for the reader-only ceiling run (0 for all)",
    )

    fetch = sub.add_parser("download", help="fetch the SQuAD dev set into data/raw")
    fetch.add_argument("--data", type=Path, default=DEFAULT_DATA)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "download":
        path = download_squad(args.data)
        print(f"data ready: {path} ({path.stat().st_size / 1e6:.2f} MB)")
        return 0

    if not args.data.exists():
        if args.no_download:
            print(f"missing {args.data}; run `python -m rag_eval.cli download` first", file=sys.stderr)
            return 2
        download_squad(args.data)
    paragraphs, queries = load_squad(args.data)
    if args.limit:
        queries = queries[: args.limit]
    payload = evaluate_all(paragraphs, queries, DEFAULT_CONFIGS, oracle_sample=args.oracle_sample)
    path = write_results(payload, args.out)
    print(f"wrote {path}")
    for name, block in payload["configs"].items():
        m = block["metrics"]
        print(
            f"{name:12s} recall@1={m['recall@1']:.3f} recall@10={m['recall@10']:.3f} "
            f"mrr@10={m['mrr@10']:.3f} f1={m['f1']:.3f}"
        )
    print(f"oracle reader f1={payload['oracle_reader']['f1']:.3f}")
    if not args.no_figures:
        print(recall_curve(payload, args.out / "figures" / "recall-at-k.png"))
        print(error_split(payload, args.out / "figures" / "answer-f1.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
