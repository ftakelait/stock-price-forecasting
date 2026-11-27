"""Offline experiment entry point. Run with python -m stock_ranking.experiment."""
import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .data import load_panel, sha256, training_scaler


def logistic_scores(panel, mean, scale, config):
    train = panel.splits["train"]
    test = panel.splits["test"]
    width = panel.lookback * len(mean)
    # Allocate only one full training design matrix. Fill it in date blocks.
    training = np.empty((len(train), len(panel.tickers), width), dtype="float32")

    def design(days):
        return ((panel.windows(days) - mean) / scale).reshape(len(days), len(panel.tickers), width)

    for start in range(0, len(train), 16):
        block = train[start:start + 16]
        training[start:start + len(block)] = design(block)
    model = LogisticRegression(C=config["logistic_c"], class_weight="balanced", solver="saga",
                               max_iter=config["logistic_max_iter"], random_state=config["seed"])
    model.fit(training.reshape(-1, width), panel.labels[train].ravel())
    return np.stack([model.decision_function(design([day])[0]) for day in test]), int(model.n_iter_[0])


def daily_metrics(panel, score_sets, top_k):
    days = panel.splits["test"]
    for model, matrix in score_sets.items():
        for day, scores in zip(days, matrix, strict=True):
            labels = panel.labels[day]
            positives = int(labels.sum())
            # Stable sorting breaks ties by ticker order.
            top = np.argsort(-scores, kind="stable")[:top_k]
            hits = int(labels[top].sum())
            yield {
                "model": model, "date": panel.dates[day].date(),
                "roc_auc": roc_auc_score(labels, scores) if 0 < positives < len(labels) else np.nan,
                "precision_at_k": hits / len(top), "recall_at_k": hits / positives if positives else 0.0,
                "positives": positives,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=Path("configs/manuscript.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", choices=["archive", "complete", "purged"])
    parser.add_argument("--mode", choices=["audit", "heuristics", "baselines", "full"], default="full")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--ablation", choices=["no_sector", "pointwise"], action="append", default=[])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.protocol:
        config["protocol"] = args.protocol
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        config["epochs"] = args.epochs
    if config["protocol"] not in {"archive", "complete", "purged"}:
        parser.error("Invalid protocol in configuration")
    if args.ablation and args.mode != "full":
        parser.error("--ablation requires --mode full")
    if args.mode != "audit" and args.output is None:
        parser.error("--output is required for experiment runs")

    panel = load_panel(args.data, config)
    audit = {
        "stocks": len(panel.tickers),
        "sessions": len(panel.dates),
        "sectors": dict(zip(panel.sector_names, np.bincount(panel.sectors).tolist())),
        "splits": {
            name: {
                "days": len(days), "first": str(panel.dates[days[0]].date()),
                "last": str(panel.dates[days[-1]].date()),
                "positive_rate": float(panel.labels[days].mean()),
            }
            for name, days in panel.splits.items()
        },
    }
    print(json.dumps(audit, indent=2), flush=True)
    if args.mode == "audit" and args.output is None:
        return
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "config": config, "mode": args.mode, "ablations": args.ablation, "audit": audit,
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn"]},
        "data_reference_sha256": {
            name: sha256(args.data / "reference" / name)
            for name in ["universe.csv", "prices_sha256.csv"]
        },
    }
    if args.mode != "audit":
        test = panel.splits["test"]
        last = panel.features[test]
        lags = config["lags"]
        scores = {"random": np.random.default_rng(config["seed"]).random(panel.labels[test].shape)}
        for lag in [1, 20, 260]:
            scores[f"momentum_{lag}d"] = last[:, :, lags.index(lag)]
        scores["momentum_composite"] = np.average(last, axis=2, weights=1 / np.array(lags))
        if args.mode in {"full", "baselines"}:
            mean, scale = training_scaler(panel)
            np.savez(args.output / "scaler.npz", mean=mean, scale=scale)
            scores["logistic"], metadata["logistic_iterations"] = logistic_scores(panel, mean, scale, config)
        if args.mode == "full":
            from .models import train_lstm

            metadata["versions"]["tensorflow"] = version("tensorflow")
            for variant in dict.fromkeys(["panel_lstm", *args.ablation]):
                scores[variant], history = train_lstm(panel, config, mean, scale, variant, args.output)
                pd.DataFrame(history).rename_axis("epoch_index").to_csv(args.output / f"{variant}_history.csv")
        daily = pd.DataFrame(daily_metrics(panel, scores, config["top_k"]))
        daily.to_csv(args.output / "daily_metrics.csv", index=False)
        summary = daily.groupby("model")[["roc_auc", "precision_at_k", "recall_at_k"]].mean()
        summary["auc_days"] = daily.groupby("model")["roc_auc"].count()
        summary.to_csv(args.output / "summary.csv")
        np.savez_compressed(args.output / "test_scores.npz", dates=panel.dates[test].to_numpy(),
                            tickers=panel.tickers.astype(str), labels=panel.labels[test], **scores)
        print(summary.to_string())
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
