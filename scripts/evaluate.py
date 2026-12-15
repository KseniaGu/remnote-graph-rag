"""Run a reviewed evaluation suite with its specialized executor."""

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=["retrieval", "offline", "live", "judge", "tasks"],
        help="Prepared retrieval, runtime replay, controlled live, judging, or scripted tasks.",
    )
    args = list(sys.argv[1:] if argv is None else argv)
    suite = parser.parse_args(args[:1]).suite
    if suite == "retrieval":
        from scripts.evaluate_retrieval_pipeline import main as run_retrieval

        return run_retrieval(args[1:])
    if suite == "tasks":
        import json
        from pathlib import Path

        from backend.evaluation.evaluation_reporting import allocate_run_dir
        from backend.evaluation.task_benchmark import read_task_run, run_task_benchmark

        task_parser = argparse.ArgumentParser(prog="evaluate.py tasks")
        paths = task_parser.add_mutually_exclusive_group()
        paths.add_argument("--output-dir", type=Path)
        paths.add_argument("--read-run", type=Path)
        task_args = task_parser.parse_args(args[1:])
        try:
            if task_args.read_run:
                result = read_task_run(task_args.read_run)
            else:
                output = task_args.output_dir or allocate_run_dir("task_benchmark")
                result = run_task_benchmark(output)
        except FileExistsError:
            task_parser.exit(
                2, "Task output already exists. Use --read-run to reread it.\n"
            )
        except (OSError, ValueError, RuntimeError) as exc:
            task_parser.exit(2, f"Task evaluation failed ({type(exc).__name__}).\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    from scripts.evaluate_runtime_workflow import main as run_runtime

    return run_runtime(args)


if __name__ == "__main__":
    if __package__ is None:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
