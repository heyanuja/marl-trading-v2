"""Train and evaluate the seventh trader. The historical archive is always optional."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from src.league import REFERENCE, Challenger, LeagueConfig
from src.league_benchmark import TEST_SEED, benchmark

EXAMPLE = REFERENCE.parent / "challenger"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", type=Path, help="resume from this challenger checkpoint directory")
    parser.add_argument("--seeds", nargs="+", type=int, help="train new policies against these v2 seeds")
    parser.add_argument("--updates", type=int, default=0, help="additional training updates per seed")
    parser.add_argument("--train-only", action="store_true", help="write checkpoints and exit")
    parser.add_argument("--paths", type=int, default=1024, help="synthetic paths per scenario")
    parser.add_argument("--test-seed", type=int, default=TEST_SEED)
    parser.add_argument("--history", type=Path, help="local five-industry daily returns CSV zip")
    parser.add_argument("--trials", action="store_true", help="also save synthetic per-path results")
    parser.add_argument("--out", type=Path, help="new output directory, defaults to runs/<timestamp>")
    args = parser.parse_args()
    if args.updates < 0 or args.paths < 1 or args.test_seed < 0:
        parser.error("Require positive paths and nonnegative updates and test seed")
    if args.from_run and args.seeds:
        parser.error("--from-run inherits the seeds saved at training time")
    if args.train_only and (args.history or args.trials):
        parser.error("--history and --trials require evaluation")
    if args.seeds and (not args.updates or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Supply distinct training seeds and a positive update count")
    if args.seeds:
        available = json.loads((REFERENCE / "checkpoints.json").read_text())["seeds"]
        if any(s not in available for s in args.seeds):
            parser.error(f"Choose seeds with matching v2 opponents from {available}")
    elif not args.from_run:
        args.from_run = EXAMPLE
    if args.out is None:
        args.out = Path("runs") / datetime.now().strftime("league-%Y%m%d-%H%M%S-%f")
    if args.out.exists():
        parser.error(f"Output already exists. Choose a new directory: {args.out}")
    return args


def load_runs(path):
    seeds = json.loads((path / "checkpoints.json").read_text())["seeds"]
    runs = [Challenger.load(path / f"seed-{s}.pt") for s in seeds]
    if [run.config.seed for run in runs] != seeds:
        raise ValueError("Challenger seeds do not match the checkpoint manifest")
    return runs


def main():
    args = arguments()
    torch.set_num_threads(1)
    runs = (
        load_runs(args.from_run)
        if args.from_run
        else [Challenger(LeagueConfig(seed=seed)) for seed in args.seeds]
    )
    args.out.mkdir(parents=True)
    print(f"Writing to {args.out.resolve()}", flush=True)
    for run in runs:
        for update in range(1, args.updates + 1):
            row = run.train_step()
            if update % 40 == 0 or update in (1, args.updates):
                print(
                    f"seed {run.config.seed} · update {row['update']} · "
                    f"lag {row['delay']} · training return {row['returns'][-1]:+.2%}",
                    flush=True,
                )
        run.save(args.out / f"seed-{run.config.seed}.pt")
    meta = {"seeds": [run.config.seed for run in runs]}
    (args.out / "checkpoints.json").write_text(json.dumps(meta) + "\n")
    if args.train_only:
        return
    results = benchmark(
        runs,
        args.paths,
        args.test_seed,
        history=args.history,
        raw_path=args.out / "trials.csv.gz" if args.trials else None,
        log=lambda line: print(line, flush=True),
    )
    (args.out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("Condition".ljust(25) + "".join(f"{seat:>16}" for seat in results["seats"]))
    for name in ("synthetic", "historical"):
        for timing, row in results.get(name, {}).items():
            print(f"{name} {timing}".ljust(25) + "".join(f"{v:>+16.2%}" for v in row["return"]))


if __name__ == "__main__":
    main()
