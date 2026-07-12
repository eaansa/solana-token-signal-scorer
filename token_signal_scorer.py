"""
token_signal_scorer.py

Standalone module that scores tokens held in a Solana wallet based on
7-day price/volume history, producing an analytical ranking (NOT financial
advice). Designed to be:

  1. Run standalone with mock data (current mode)
  2. Swapped to real data later by replacing `fetch_wallet_holdings()` and
     `fetch_price_history()` with Helius / DexScreener calls
  3. Dropped into Smart Money Tracker as a FastAPI router (see bottom of
     file for the pluggable router stub)

DISCLAIMER: This produces a quantitative score based on historical price
action only. It does not account for fundamentals, news, rug risk, or
liquidity depth beyond what's modeled here. Nothing returned by this module
should be treated as a buy/sell instruction -- it's a ranked signal table
meant to support your own due diligence.

------------------------------------------------------------------------
SCORING METHODOLOGY
------------------------------------------------------------------------
For each token we compute four normalized sub-scores (0-100 each) from the
7-day daily close price + volume series, then combine into a composite:

  1. Momentum (35%)      -- 7d total return, reward positive trend
  2. Acceleration (20%)  -- is the trend speeding up or fading?
                             (2nd-half return vs 1st-half return)
  3. Volatility-adjust (20%) -- return divided by realized volatility
                             (Sharpe-like, penalizes choppy/noisy moves)
  4. Volume confirmation (25%) -- is price move backed by rising volume,
                             or is it on thinning volume (less reliable)?

Composite score buckets:
  >= 70  -> "strong_accumulate_zone"
  50-69  -> "watch / mild_strength"
  30-49  -> "neutral"
  15-29  -> "watch / mild_weakness"
  < 15   -> "strong_distribution_zone"

These are descriptive labels for where a token sits relative to its own
7-day behavior -- not instructions to buy or sell.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal


# ------------------------------------------------------------------------
# Data models
# ------------------------------------------------------------------------

@dataclass
class PricePoint:
    date: str
    close: float
    volume_usd: float


@dataclass
class TokenHistory:
    symbol: str
    mint: str
    daily: list[PricePoint]


@dataclass
class TokenScore:
    symbol: str
    mint: str
    current_price: float
    return_7d_pct: float
    volatility_pct: float
    momentum_score: float
    acceleration_score: float
    risk_adjusted_score: float
    volume_score: float
    composite_score: float
    zone: str
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------------
# 1. Data sourcing (MOCK for now -- swap these two functions for real data)
# ------------------------------------------------------------------------

def fetch_wallet_holdings(wallet_address: str) -> list[dict]:
    """
    MOCK. Replace with a Helius getAssetsByOwner / token balance call.
    Returns list of {symbol, mint, balance}.
    """
    return [
        {"symbol": "WIF", "mint": "EKpQGSJtjMFqKZ9KQYSf2gT4FpC2BcA1sPGS5kp9wPDP", "balance": 1500},
        {"symbol": "JUP", "mint": "JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN", "balance": 800},
        {"symbol": "BONK", "mint": "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263", "balance": 5_000_000},
        {"symbol": "PYTH", "mint": "HZ1JovNiVvGrGNiiYvEozEVgZ58xaU3RKwX8eACQBCt3", "balance": 600},
        {"symbol": "RAY", "mint": "4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R", "balance": 300},
    ]


def fetch_price_history(symbol: str, mint: str, days: int = 7) -> TokenHistory:
    """
    MOCK. Replace with DexScreener / Helius price history calls.
    Generates a plausible-looking 7-day daily close + volume series using
    a deterministic seed per symbol so results are reproducible.
    """
    rng = random.Random(symbol)
    today = datetime.now(timezone.utc).date()

    # Give each mock token a "personality" so the demo output looks varied
    drift = rng.uniform(-0.04, 0.05)      # daily average drift
    noise = rng.uniform(0.03, 0.09)       # daily volatility
    base_price = rng.uniform(0.001, 5.0)
    base_volume = rng.uniform(200_000, 5_000_000)
    volume_trend = rng.uniform(-0.08, 0.12)  # daily volume drift

    points = []
    price = base_price
    volume = base_volume
    for i in range(days):
        date = (today - timedelta(days=days - 1 - i)).isoformat()
        daily_return = drift + rng.gauss(0, noise)
        price = max(price * (1 + daily_return), 1e-9)
        volume = max(volume * (1 + volume_trend + rng.gauss(0, 0.1)), 1.0)
        points.append(PricePoint(date=date, close=round(price, 6), volume_usd=round(volume, 2)))

    return TokenHistory(symbol=symbol, mint=mint, daily=points)


# ------------------------------------------------------------------------
# 2. Feature engineering
# ------------------------------------------------------------------------

def _daily_returns(closes: list[float]) -> list[float]:
    return [(closes[i] - closes[i - 1]) / closes[i - 1] for i in range(1, len(closes))]


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def score_token(history: TokenHistory) -> TokenScore:
    closes = [p.close for p in history.daily]
    volumes = [p.volume_usd for p in history.daily]

    return_7d = (closes[-1] - closes[0]) / closes[0] * 100
    rets = _daily_returns(closes)
    vol_pct = _stdev(rets) * 100

    # --- Momentum score: map -50%..+50% return onto 0..100 ---
    momentum_score = _clamp(50 + return_7d)

    # --- Acceleration: compare 2nd-half vs 1st-half cumulative return ---
    mid = len(closes) // 2
    first_half_ret = (closes[mid] - closes[0]) / closes[0] * 100 if mid > 0 else 0
    second_half_ret = (closes[-1] - closes[mid]) / closes[mid] * 100 if closes[mid] != 0 else 0
    accel = second_half_ret - first_half_ret
    acceleration_score = _clamp(50 + accel * 1.5)

    # --- Risk-adjusted (Sharpe-like): return / volatility ---
    if vol_pct > 0:
        sharpe_like = return_7d / vol_pct
    else:
        sharpe_like = 0
    risk_adjusted_score = _clamp(50 + sharpe_like * 15)

    # --- Volume confirmation: volume trend correlated with price trend ---
    vol_change = (volumes[-1] - volumes[0]) / volumes[0] * 100 if volumes[0] else 0
    if return_7d > 0:
        # rising price + rising volume = confirmed; rising price + falling volume = weak
        volume_score = _clamp(50 + vol_change * 0.8)
    else:
        # falling price + rising volume = confirmed selling; falling price + falling volume = quiet
        volume_score = _clamp(50 - vol_change * 0.8)

    composite = (
        momentum_score * 0.35
        + acceleration_score * 0.20
        + risk_adjusted_score * 0.20
        + volume_score * 0.25
    )

    if composite >= 70:
        zone: str = "strong_accumulate_zone"
    elif composite >= 50:
        zone = "watch_mild_strength"
    elif composite >= 30:
        zone = "neutral"
    elif composite >= 15:
        zone = "watch_mild_weakness"
    else:
        zone = "strong_distribution_zone"

    notes = []
    if vol_pct > 12:
        notes.append("high realized volatility -- wide swings, size accordingly")
    if return_7d > 0 and vol_change < -20:
        notes.append("price up but volume fading -- momentum may not hold")
    if return_7d < 0 and vol_change > 30:
        notes.append("price down on rising volume -- possible active distribution")
    if accel < -15:
        notes.append("trend decelerating sharply in the back half of the week")

    return TokenScore(
        symbol=history.symbol,
        mint=history.mint,
        current_price=closes[-1],
        return_7d_pct=round(return_7d, 2),
        volatility_pct=round(vol_pct, 2),
        momentum_score=round(momentum_score, 1),
        acceleration_score=round(acceleration_score, 1),
        risk_adjusted_score=round(risk_adjusted_score, 1),
        volume_score=round(volume_score, 1),
        composite_score=round(composite, 1),
        zone=zone,
        notes=notes,
    )


# ------------------------------------------------------------------------
# 3. Wallet-level analysis
# ------------------------------------------------------------------------

def analyze_wallet(wallet_address: str) -> list[TokenScore]:
    holdings = fetch_wallet_holdings(wallet_address)
    scores = []
    for h in holdings:
        history = fetch_price_history(h["symbol"], h["mint"])
        scores.append(score_token(history))
    return sorted(scores, key=lambda s: s.composite_score, reverse=True)


def print_report(scores: list[TokenScore]) -> None:
    header = f"{'SYMBOL':<8}{'PRICE':>12}{'7D %':>9}{'VOL %':>8}{'SCORE':>8}  ZONE"
    print(header)
    print("-" * len(header))
    for s in scores:
        print(
            f"{s.symbol:<8}{s.current_price:>12.6f}{s.return_7d_pct:>8.2f}%"
            f"{s.volatility_pct:>7.2f}%{s.composite_score:>8.1f}  {s.zone}"
        )
        for n in s.notes:
            print(f"    note: {n}")
    print("\nThis is a quantitative ranking based on 7-day price/volume action only.")
    print("It is not financial advice -- pair with your own fundamentals/risk checks.")


# ------------------------------------------------------------------------
# Run standalone
# ------------------------------------------------------------------------

if __name__ == "__main__":
    MOCK_WALLET = "Demo1WaLLetAddressXXXXXXXXXXXXXXXXXXXXXXXX"
    results = analyze_wallet(MOCK_WALLET)
    print_report(results)


# ------------------------------------------------------------------------
# 4. Pluggable FastAPI router stub (for Smart Money Tracker integration)
# ------------------------------------------------------------------------
"""
To plug this into Smart Money Tracker's FastAPI app later, drop this in
as `routers/token_scoring.py` and `app.include_router(router)`:

    from fastapi import APIRouter
    from token_signal_scorer import analyze_wallet

    router = APIRouter(prefix="/wallet", tags=["scoring"])

    @router.get("/{wallet_address}/token-scores")
    def get_token_scores(wallet_address: str):
        scores = analyze_wallet(wallet_address)
        return [s.__dict__ for s in scores]

At that point swap fetch_wallet_holdings() to call your existing Helius
balance fetch, and fetch_price_history() to pull from your Postgres price
cache or DexScreener directly -- the scoring logic (score_token) doesn't
need to change.
"""
