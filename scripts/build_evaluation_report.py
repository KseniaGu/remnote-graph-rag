"""Build an offline report from one or two explicit saved evaluation runs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.evaluation.saved_run_report import write_report  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", nargs="+", type=Path, help="Run directory or manifest.json."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--declaration", type=Path, help="Explicit comparison declaration JSON."
    )
    args = parser.parse_args(argv)
    try:
        write_report(args.runs, args.output_dir, declaration_path=args.declaration)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"Report failed: {exc}", file=sys.stderr)
        return 2
    print(f"Report written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
