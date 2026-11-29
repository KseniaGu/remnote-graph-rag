"""Run a reviewed evaluation suite with its specialized executor."""

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=["retrieval", "offline", "live", "judge"],
        help="Prepared retrieval, saved runtime replay, controlled live, or saved-input judging.",
    )
    args = list(sys.argv[1:] if argv is None else argv)
    suite = parser.parse_args(args[:1]).suite
    if suite == "retrieval":
        from scripts.evaluate_retrieval_pipeline import main as run_retrieval

        return run_retrieval(args[1:])
    from scripts.evaluate_runtime_workflow import main as run_runtime

    return run_runtime(args)


if __name__ == "__main__":
    if __package__ is None:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
