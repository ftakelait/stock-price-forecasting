"""Build a balanced panel on the benchmark trading calendar."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: np.ndarray
    sectors: np.ndarray
    sector_names: list[str]
    features: np.ndarray
    labels: np.ndarray
    splits: dict[str, np.ndarray]
    lookback: int

    def windows(self, days):
        offsets = np.arange(1 - self.lookback, 1)
        return self.features[np.asarray(days)[..., None] + offsets].swapaxes(-2, -3)


def read_prices(path):
    prices = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
    if prices.index.hasnans or prices.index.has_duplicates:
        raise ValueError(f"Invalid or duplicate dates in {path}")
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError(f"Invalid prices in {path}")
    return prices


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_panel(data_dir: Path, config):
    universe = pd.read_csv(data_dir / "reference/universe.csv").sort_values("symbol")
    if len(universe) != 494 or universe["symbol"].nunique() != 494:
        raise ValueError("Expected 494 distinct tickers in reference/universe.csv")
    if universe["sector"].isna().any():
        raise ValueError("Every ticker needs a sector")
    manifest = pd.read_csv(data_dir / "reference/prices_sha256.csv").set_index("file")
    benchmark_file = "^GSPC.csv"
    ticker_files = [f"fmp_prices_494/{ticker}.csv" for ticker in universe["symbol"]]

    def load_snapshot_file(name):
        path = data_dir / "raw" / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See data/README.md for the snapshot layout.")
        if sha256(path) != manifest.at[name, "sha256"]:
            raise ValueError(f"Snapshot checksum mismatch for {path}")
        return read_prices(path)

    benchmark = load_snapshot_file(benchmark_file)
    dates = benchmark.index
    stock_prices = []
    for name in ticker_files:
        prices = load_snapshot_file(name)
        if not prices.index.equals(dates):
            raise ValueError(f"{name} does not match the benchmark trading calendar")
        stock_prices.append(prices.to_numpy())
    stocks = np.column_stack(stock_prices)
    market = benchmark.to_numpy()[:, None]

    def relative_return(start, end):
        return stocks[end] / stocks[start] - market[end] / market[start]

    lags = config["lags"]
    features = np.full((*stocks.shape, len(lags)), np.nan, dtype=np.float32)
    for i, lag in enumerate(lags):
        features[lag:, :, i] = relative_return(slice(None, -lag), slice(lag, None))

    horizon = config["horizon"]
    labels = np.zeros(stocks.shape, dtype=np.uint8)
    for step in range(1, horizon + 1):
        future = relative_return(slice(None, -step), slice(step, None))
        labels[:-step] |= future > config["threshold"]

    lookback = config["lookback"]
    protocol = config["protocol"]
    candidates = np.arange(max(lags) + lookback - 1, len(dates))
    if protocol == "archive":
        candidates = candidates[labels[candidates].any(axis=1)]
    else:
        candidates = candidates[candidates + horizon < len(dates)]
    years = dates.year.to_numpy()
    split_years = {
        "train": config["train_years"],
        "validation": [config["validation_year"]],
        "test": [config["test_year"]],
    }
    splits = {}
    for name, split in split_years.items():
        days = candidates[np.isin(years[candidates], split)]
        if protocol == "purged":
            days = days[years[days + horizon] <= max(split)]
        if days.size == 0:
            raise ValueError(f"No eligible dates for {name}")
        splits[name] = days
    sectors, sector_names = pd.factorize(universe["sector"], sort=True)
    return Panel(dates, universe["symbol"].to_numpy(), sectors.astype("int32"),
                 sector_names.tolist(), features, labels, splits, lookback)


def training_scaler(panel):
    # Weigh each underlying feature row by how many training windows contain it.
    train = panel.splits["train"]
    rows = train[:, None] + np.arange(1 - panel.lookback, 1)
    counts = np.bincount(rows.ravel())
    used = counts > 0
    features = panel.features[:len(counts)][used].astype(np.float64)
    weights = counts[used]
    mean = np.average(features.mean(axis=1), weights=weights, axis=0)
    variance = np.average(((features - mean) ** 2).mean(axis=1), weights=weights, axis=0)
    return mean.astype("float32"), np.where(variance > 0, np.sqrt(variance), 1).astype("float32")
