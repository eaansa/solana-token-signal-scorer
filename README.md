# Solana Token Signal Scorer

A standalone Python module that scores tokens held in a Solana wallet based on **7-day price and volume history**, producing a ranked, quantitative signal table.

> ⚠️ **Not financial advice.** This produces a descriptive ranking based on historical price/volume action only. It does not account for fundamentals, news, liquidity depth, or rug risk beyond what's modeled here.

## What it does

For each token, the module computes four normalized sub-scores (0–100) from the 7-day daily close price + volume series:

| Component | Weight | What it measures |
|---|---|---|
| Momentum | 35% | 7-day total return |
| Acceleration | 20% | Is the trend speeding up or fading? (2nd-half vs 1st-half return) |
| Risk-adjusted return | 20% | Return relative to realized volatility (Sharpe-like) |
| Volume confirmation | 25% | Is the price move backed by rising volume, or fading? |

These combine into a **composite score (0–100)**, mapped to a zone:

- `>= 70` — strong_accumulate_zone
- `50–69` — watch_mild_strength
- `30–49` — neutral
- `15–29` — watch_mild_weakness
- `< 15` — strong_distribution_zone

## Usage

```bash
python3 token_signal_scorer.py
```

Runs against mock wallet holdings and mock 7-day price/volume history out of the box — no API keys required to try it.

## Wiring in real data

Replace two functions with real data sources; the scoring logic (`score_token`) doesn't need to change:

- `fetch_wallet_holdings(wallet_address)` → Helius `getAssetsByOwner` or similar balance call
- `fetch_price_history(symbol, mint, days)` → DexScreener API, or your own Postgres price cache

## FastAPI integration (Smart Money Tracker)

A router stub is included at the bottom of `token_signal_scorer.py` for dropping this into an existing FastAPI backend as a `/wallet/{address}/token-scores` endpoint.

## License

MIT — use freely, no warranty.
