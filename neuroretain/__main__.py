"""Command-line entry point."""
import argparse
from pathlib import Path
from .config import load
from .engine import run


def main():
    parser = argparse.ArgumentParser(prog="python -m neuroretain")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("train")
    p.add_argument("config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--name")
    p.add_argument("--root", default="runs")
    p.add_argument("--stop-after", type=int)
    p = subs.add_parser("prepare")
    p.add_argument("config")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p = subs.add_parser("resume")
    p.add_argument("checkpoint")
    p = subs.add_parser("sweep")
    p.add_argument("study")
    p.add_argument("--root", default="runs")
    p.add_argument("--dry-run", action="store_true")
    p = subs.add_parser("plot")
    p.add_argument("path", type=Path)
    p = subs.add_parser("compare")
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("comparison"))
    args = parser.parse_args()
    if args.command == "train":
        print(run(load(args.config, args.set), args.root, args.name, stop_after=args.stop_after))
    elif args.command == "prepare":
        import os
        from .data import make_stream
        cfg = load(args.config, args.set)
        cfg["data_dir"] = os.getenv("NEURORETAIN_DATA", cfg["data_dir"])
        stream = make_stream(cfg)
        print("Column order", stream.order)
        for i, task in enumerate(stream.tasks):
            print("Task", i + 1, "columns", task, "train", len(stream.train(i)),
                  "validation", len(stream.val(i)), "test", len(stream.test(i)))
    elif args.command == "resume":
        print(run(resume=args.checkpoint))
    elif args.command == "sweep":
        from .study import sweep
        sweep(args.study, args.root, args.dry_run)
    elif args.command == "plot":
        from .plots import plot_run
        plot_run(args.path)
    elif args.command == "compare":
        from .plots import plot_comparison
        plot_comparison(args.paths, args.out)


if __name__ == "__main__":
    main()
