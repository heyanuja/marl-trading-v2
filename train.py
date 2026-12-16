"""Train both seats, run paired evaluations and build a portable research demo."""

import argparse
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

from src.benchmark import benchmark, check_runs
from src.experiment import SEATS, Experiment, Training
from src.visualization.visualize import build_demo


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--updates", type=int, default=120, help="additional PPO updates per seed (default 120)"
    )
    parser.add_argument("--seeds", type=int, nargs="+", help="independent training seeds (default 7)")
    parser.add_argument(
        "--control", action="store_true", help="also train matched models without the rule prior"
    )
    parser.add_argument("--paths", type=int, default=128, help="test paths per scenario")
    parser.add_argument("--test-seed", type=int, default=20261216)
    parser.add_argument(
        "--from-run", type=Path, help="resume a completed directory, or evaluate it with --updates 0"
    )
    parser.add_argument("--out", type=Path, help="new output directory (default runs/<timestamp>)")
    parser.add_argument("--train-only", action="store_true", help="only write checkpoints")
    args = parser.parse_args()
    if args.updates < 0 or args.paths < 1 or args.test_seed < 0:
        parser.error("Use nonnegative updates and test seed, and at least one test path")
    if args.from_run and (args.seeds or args.control):
        parser.error("--from-run inherits the training seeds and controls from the source")
    if args.seeds and (
        len(set(args.seeds)) != len(args.seeds) or not all(0 <= x < 2**32 for x in args.seeds)
    ):
        parser.error("Use distinct, unsigned 32-bit training seeds")
    if args.out is None:
        args.out = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.out.exists():
        parser.error(f"Output path already exists. Choose a new --out directory: {args.out}")
    return args


def initialize(args):
    if args.from_run:
        source = args.from_run
        meta = json.loads((source / "checkpoints.json").read_text())
        runs = [Experiment.load(source / f"seed-{s}.pt") for s in meta["seeds"]]
        direct = (
            [Experiment.load(source / f"direct-{s}.pt") for s in meta["seeds"]] if meta["control"] else None
        )
    else:
        configs = [Training(seed=s) for s in (args.seeds or [7])]
        runs = [Experiment(cfg) for cfg in configs]
        direct = None
        if args.control:
            direct = [Experiment(replace(cfg, ppo=replace(cfg.ppo, prior_scale=0.0))) for cfg in configs]
    check_runs(runs, direct)
    return runs, direct


def main():
    args = arguments()
    torch.set_num_threads(1)
    runs, direct = initialize(args)
    args.out.mkdir(parents=True)
    print(f"Writing to {args.out.resolve()}", flush=True)
    for name, group in [("seed", runs), ("direct", direct or [])]:
        for run in group:
            tag = f"{name}-{run.config.seed}"
            for update in range(1, args.updates + 1):
                row = run.train_step()
                if update == 1 or update % 40 == 0 or update == args.updates:
                    growth, defensive = row["returns"][:2]
                    print(
                        f"{tag} · update {row['update']} · train {growth:+.2%} / {defensive:+.2%}", flush=True
                    )
            run.save(args.out / f"{tag}.pt")
    meta = {"seeds": [run.config.seed for run in runs], "control": direct is not None}
    (args.out / "checkpoints.json").write_text(json.dumps(meta) + "\n")
    if args.train_only:
        return

    print(f"Testing {args.paths} new paths per scenario…", flush=True)
    report = benchmark(runs, args.paths, args.test_seed, direct=direct, raw_path=args.out / "trials.csv.gz")
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Scenario  " + "".join(f"{seat:>16}" for seat in SEATS))
    for scenario, result in report["scenarios"].items():
        print(f"{scenario:10}" + "".join(f"{x:>+16.2%}" for x in result["return"]))
    build_demo(runs, report, args.out / "demo.html")
    print(f"Open {args.out.resolve() / 'demo.html'}")


if __name__ == "__main__":
    main()
