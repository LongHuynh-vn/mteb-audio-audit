"""Post hoc high-cap sensitivity after some 500-iteration logistic fits warned."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit.fetch import REV
from audit.matched import evaluate, stock_folds
from audit.matched_run import write_predictions
from audit.matched_stats import summarize
from audit.protocol import ENCODERS, SEEDS, csv_writer, features, load, supports
from audit.score import fit_predict

OUT = Path("results/convergence")
CAP = 2500


def extend(task, encoder):
    stem = f"{task}_{encoder}"
    summary = json.loads(Path(f"results/scores/{stem}.json").read_text())
    if not summary["warnings_500"]:
        print(stem, "No high-cap protocol runs needed")
        return
    clips = load(task)
    x = features(clips, encoder)
    results, retries = [], []
    with csv_writer(
        OUT / f"{stem}.csv.gz", ["seed", "protocol", "fold", "row", "prediction_2500"]
    ) as out:
        for run in summary["runs"]:
            seed, p = run["seed"], run["protocol"]
            acc = []
            for item, (fold, a, b) in zip(
                run["folds"], supports(clips, seed, p), strict=True
            ):
                if fold != item["fold"] or len(b) != item["n"]:
                    raise ValueError("Fold metadata mismatch")
                if item["warnings_500"]:
                    pred, steps, warns = fit_predict(x, clips.label, a, b, seed, CAP)
                    correct = int((pred == clips.label[b]).sum())
                    retries.append(
                        {
                            "seed": seed,
                            "protocol": p,
                            "fold": fold,
                            "correct": correct,
                            "n": len(b),
                            "iterations": steps,
                            "warnings": warns,
                        }
                    )
                    out.writerows(
                        (seed, p, fold, j, k) for j, k in zip(b, pred, strict=True)
                    )
                else:
                    correct = item["correct_500"]
                acc.append(correct / len(b))
            results.append(
                {"seed": seed, "protocol": p, "accuracy": float(np.mean(acc))}
            )
            print(stem, seed, p, len(retries), flush=True)
    parsed = {
        "budget": CAP,
        "refit_folds": len(retries),
        "residual_warnings": sum(r["warnings"] for r in retries),
        "means_0_to_9": {
            p: float(
                np.mean(
                    [
                        r["accuracy"]
                        for r in results
                        if r["protocol"] == p and r["seed"] in SEEDS[1:]
                    ]
                )
            )
            for p in clips.protocols
        },
        "runs": results,
        "refits": retries,
    }
    (OUT / f"{stem}.json").write_text(json.dumps(parsed, indent=2) + "\n")


def high_trial(seed):
    task, encoder = "esc50", "yamnet"
    clips = load(task)
    x = features(clips, encoder)
    result = evaluate(
        x, clips.label, clips.source, list(stock_folds(clips.label, seed)), seed, 2, CAP
    )
    print(seed, result.fits, flush=True)
    return result


def matched():
    """Repeat all planned replacement seeds and draws at the higher cap."""
    from concurrent.futures import ProcessPoolExecutor

    clips = load("esc50")
    with ProcessPoolExecutor(max_workers=3) as pool:
        trials = list(pool.map(high_trial, SEEDS[:3]))
    stem = "esc50_yamnet_matched"
    write_predictions(OUT / f"{stem}.csv.gz", {f"logistic{CAP}": trials}, clips.label)
    result = summarize(trials, clips.label, clips.source)
    (OUT / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(stem, result["strata"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=REV)
    parser.add_argument("--model", choices=ENCODERS)
    parser.add_argument(
        "--matched",
        action="store_true",
        help="Repeat all paired logistic fits on ESC-50 YAMNet",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.matched:
        matched()
    else:
        for task in [args.task] if args.task else REV:
            for enc in [args.model] if args.model else ENCODERS:
                extend(task, enc)
