"""Causal market data loading for the real-data MPC experiment."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import requests


FIVE_FACTOR_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"
)
MOMENTUM_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/"
    "ftp/F-F_Momentum_Factor_daily_CSV.zip"
)
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
TREASURY_10Y_SERIES = "DGS10"
CASH_TICKER = "CASH"
RATES_FACTOR = "RATES"


@dataclass(frozen=True)
class RealMarketData:
    """Aligned total returns, excess returns, and Fama--French factors."""

    prices: pd.DataFrame
    total_asset_returns: pd.DataFrame
    excess_asset_returns: pd.DataFrame
    factor_returns: pd.DataFrame
    risk_free: pd.Series
    benchmark_weights: pd.Series
    metadata: Mapping[str, str]


def _download_bytes(url: str, cache_path: Path, timeout: float = 30.0) -> bytes:
    if cache_path.exists():
        return cache_path.read_bytes()
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(response.content)
    return response.content


def _parse_french_daily_csv(payload: bytes, required_columns: Sequence[str]) -> pd.DataFrame:
    """Parse the daily table from a Ken French CSV or ZIP payload."""

    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            members = [name for name in archive.namelist() if not name.endswith("/")]
            if len(members) != 1:
                raise ValueError("Fama--French archive must contain one data file")
            payload = archive.read(members[0])
    text = payload.decode("latin1")
    lines = [line.strip() for line in text.splitlines()]
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if any(column in line for column in required_columns)
            and (line.startswith(",") or line.lower().startswith("date"))
        ),
        None,
    )
    if header_index is None:
        raise ValueError("daily Fama--French header was not found")
    data_lines = [line for line in lines[header_index + 1 :] if re.match(r"^\d{8},", line)]
    if not data_lines:
        raise ValueError("daily Fama--French data rows were not found")
    frame = pd.read_csv(io.StringIO("\n".join([lines[header_index], *data_lines])))
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.columns[0].lower().startswith("unnamed"):
        frame = frame.rename(columns={frame.columns[0]: "Date"})
    frame["Date"] = pd.to_datetime(frame["Date"].astype(str), format="%Y%m%d")
    frame = frame.set_index("Date").apply(pd.to_numeric, errors="raise") / 100.0
    missing = set(required_columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Fama--French data is missing columns: {sorted(missing)}")
    return frame.loc[:, list(required_columns)]


def download_fama_french_daily(
    cache_dir: str | Path,
    *,
    include_momentum: bool = True,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Download and cache official daily Fama--French factor returns."""

    cache = Path(cache_dir)
    five = _parse_french_daily_csv(
        _download_bytes(FIVE_FACTOR_URL, cache / "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", timeout),
        ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"),
    )
    if not include_momentum:
        return five
    momentum = _parse_french_daily_csv(
        _download_bytes(MOMENTUM_URL, cache / "F-F_Momentum_Factor_daily_CSV.zip", timeout),
        ("Mom",),
    )
    return five.join(momentum, how="inner")


def _parse_fred_csv(payload: bytes, series_id: str) -> pd.Series:
    """Parse a FRED graph CSV into a series of levels, with missing days removed.

    FRED marks a missing observation with ``.`` or an empty field. The date
    column is ``observation_date`` in the current format and ``DATE`` in the
    previous format.
    """

    frame = pd.read_csv(io.BytesIO(payload), na_values=["."])
    date_column = next((column for column in frame.columns if column.lower() in {"observation_date", "date"}), None)
    if date_column is None or series_id not in frame.columns:
        raise ValueError(f"FRED data must contain a date column and {series_id!r}")
    series = pd.Series(
        pd.to_numeric(frame[series_id], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame[date_column]),
        name=series_id,
    ).dropna()
    if series.empty:
        raise ValueError(f"FRED series {series_id!r} contains no observations")
    return series.sort_index()


def download_fred_series(series_id: str, cache_dir: str | Path, *, timeout: float = 30.0) -> pd.Series:
    """Download and cache one FRED series. FRED does not require an API key for this CSV."""

    payload = _download_bytes(
        FRED_CSV_URL.format(series_id=series_id), Path(cache_dir) / f"fred_{series_id}.csv", timeout
    )
    return _parse_fred_csv(payload, series_id)


def rates_factor(treasury_yield_percent: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Return the negative daily change of a Treasury yield, in decimal units.

    ``RATES[t] = -(y[t] - y[t-1]) / 100``, with the yield ``y`` in percent on the
    trading dates. A day without a yield observation uses the last observed
    yield, so its change is zero and the next observed day contains the full change.
    A bond with modified duration ``D`` has a ``RATES`` beta of approximately ``D``.
    """

    levels = treasury_yield_percent.sort_index()
    on_dates = levels.reindex(levels.index.union(dates)).ffill().reindex(dates)
    return (-on_dates.diff() / 100.0).rename(RATES_FACTOR)


def download_yfinance_prices(
    tickers: Sequence[str],
    cache_dir: str | Path,
    *,
    start: str = "2005-01-01",
    end: str | None = None,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Download adjusted close prices and cache the exact ticker request."""

    import yfinance as yf

    names = tuple(dict.fromkeys(str(ticker).upper() for ticker in tickers))
    if not names:
        raise ValueError("tickers must contain at least one symbol")
    end_label = "latest" if end is None else end
    cache_path = Path(cache_dir) / f"prices_{'_'.join(names)}_{start}_{end_label}.csv"
    if cache_path.exists():
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return prices.loc[:, list(names)]
    raw = yf.download(
        list(names),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=False,
        timeout=timeout,
    )
    if raw.empty:
        raise ValueError("yfinance returned no price data")
    prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": names[0]})
    prices = prices.reindex(columns=list(names)).dropna(how="all").ffill().dropna()
    if prices.empty or prices.isna().any().any():
        raise ValueError("price data has missing values after alignment")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


def prepare_real_market_data(
    prices: pd.DataFrame,
    fama_french: pd.DataFrame,
    benchmark_weights: Mapping[str, float],
    *,
    treasury_yield: pd.Series | None = None,
    include_cash: bool = False,
) -> RealMarketData:
    """Align prices and factors and create total and excess asset returns.

    ``treasury_yield`` is a yield in percent, such as FRED ``DGS10``. When it is
    present, the factors contain ``RATES`` from ``rates_factor``.
    ``include_cash`` appends the ``CASH`` asset. Its total return is ``RF``, its
    excess return is zero, and its benchmark weight is zero.
    """

    prices = prices.copy().sort_index()
    factors = fama_french.copy().sort_index()
    if "RF" not in factors:
        raise ValueError("Fama--French data must contain RF")
    missing_assets = set(benchmark_weights).difference(prices.columns)
    if missing_assets:
        raise ValueError(f"benchmark tickers are missing from prices: {sorted(missing_assets)}")
    weights = pd.Series(benchmark_weights, dtype=float).reindex(prices.columns, fill_value=0.0)
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("benchmark_weights must be nonnegative and sum to one")
    total_returns = prices.pct_change().dropna()
    if treasury_yield is not None:
        factors = factors.join(rates_factor(treasury_yield, pd.DatetimeIndex(prices.index)), how="inner")
    aligned = total_returns.join(factors, how="inner").dropna()
    if len(aligned) < 256:
        raise ValueError("aligned real-data sample must contain at least 256 observations")
    total_returns = aligned.loc[:, list(prices.columns)]
    factors = aligned.drop(columns=list(prices.columns))
    risk_free = factors["RF"].rename("RF")
    asset_prices = prices.loc[aligned.index]
    if include_cash:
        if CASH_TICKER in total_returns:
            raise ValueError(f"prices must not already contain {CASH_TICKER!r}")
        total_returns = total_returns.assign(**{CASH_TICKER: risk_free})
        asset_prices = asset_prices.assign(**{CASH_TICKER: (1.0 + risk_free).cumprod()})
        weights = weights.reindex(total_returns.columns, fill_value=0.0)
    excess_returns = total_returns.subtract(risk_free, axis=0)
    metadata = {
        "price_source": "Yahoo Finance via yfinance with auto_adjust=True",
        "factor_source": "Kenneth French Data Library daily U.S. factors"
        + ("; RATES = -daily change of FRED DGS10 / 100" if treasury_yield is not None else ""),
        "cash_asset": f"{CASH_TICKER} earns RF" if include_cash else "none",
        "start": str(aligned.index.min().date()),
        "end": str(aligned.index.max().date()),
    }
    return RealMarketData(
        prices=asset_prices,
        total_asset_returns=total_returns,
        excess_asset_returns=excess_returns,
        factor_returns=factors.drop(columns=["RF"]),
        risk_free=risk_free,
        benchmark_weights=weights,
        metadata=metadata,
    )


def load_real_market_data(
    tickers: Sequence[str] = ("SPY", "IEF", "SHY"),
    *,
    equity_ticker: str = "SPY",
    bond_ticker: str = "IEF",
    start: str = "2005-01-01",
    end: str | None = None,
    cache_dir: str | Path = "data/real_cache",
    include_rates: bool = True,
    include_cash: bool = True,
) -> RealMarketData:
    """Load a reproducible ETF, Fama--French, and FRED Treasury daily data set."""

    symbols = tuple(dict.fromkeys([*tickers, equity_ticker, bond_ticker]))
    if equity_ticker == bond_ticker:
        raise ValueError("equity_ticker and bond_ticker must differ")
    prices = download_yfinance_prices(symbols, cache_dir, start=start, end=end)
    factors = download_fama_french_daily(cache_dir)
    treasury_yield = download_fred_series(TREASURY_10Y_SERIES, cache_dir) if include_rates else None
    return prepare_real_market_data(
        prices,
        factors,
        {equity_ticker: 0.60, bond_ticker: 0.40},
        treasury_yield=treasury_yield,
        include_cash=include_cash,
    )


BOND_FACTOR = "Bond10"
FACTOR_ASSETS = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", BOND_FACTOR)


def par_bond_duration(yield_decimal: np.ndarray | pd.Series, maturity_years: float = 10.0) -> np.ndarray:
    """Modified duration of a par bond with semiannual coupons.

    ``D = (1 - (1 + y / 2)^(-2 m)) / y`` for the yield ``y`` in decimal units and
    the maturity ``m`` in years.
    """

    yields = np.asarray(yield_decimal, dtype=float)
    if np.any(yields <= 0):
        raise ValueError("par_bond_duration needs positive yields")
    return (1.0 - (1.0 + yields / 2.0) ** (-2.0 * maturity_years)) / yields


def bond_excess_return(
    treasury_yield_percent: pd.Series,
    risk_free: pd.Series,
    *,
    maturity_years: float = 10.0,
) -> pd.Series:
    """Approximate the daily excess return of a constant-maturity Treasury bond.

    ``r[t] = y[t-1] / 252 - D(y[t-1]) * (y[t] - y[t-1]) - rf[t]``, with ``y`` in
    decimal units. The first term is the carry, and the second term is the price
    change from the yield change. The approximation ignores convexity and roll-down.
    A day without a yield observation uses the last observed yield.
    """

    dates = risk_free.index
    levels = treasury_yield_percent.sort_index()
    yields = levels.reindex(levels.index.union(dates)).ffill().reindex(dates) / 100.0
    previous = yields.shift(1)
    duration = pd.Series(par_bond_duration(previous.fillna(yields), maturity_years), index=dates)
    excess = previous / 252.0 - duration * (yields - previous) - risk_free
    return excess.rename(BOND_FACTOR)


def load_factor_universe(
    *,
    start: str = "1963-07-01",
    end: str | None = None,
    cache_dir: str | Path = "data/real_cache",
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the daily factor assets and the risk-free rate.

    The assets are the 5 Fama--French factors, momentum, and the 10-year Treasury
    bond excess return. Each asset is a self-financing excess return. The risk-free
    rate ``RF`` is the return of cash.
    """

    factors = download_fama_french_daily(cache_dir)
    treasury = download_fred_series(TREASURY_10Y_SERIES, cache_dir)
    factors = factors.loc[start:end]
    risk_free = factors["RF"]
    assets = factors.drop(columns=["RF"]).join(bond_excess_return(treasury, risk_free))
    assets = assets.loc[:, list(FACTOR_ASSETS)].dropna()
    return assets, risk_free.reindex(assets.index)
