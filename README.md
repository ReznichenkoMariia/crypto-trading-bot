# Crypto Trading Bot

Asynchronous Telegram bot for Binance market monitoring (Spot with automatic USD-M Futures fallback), combined technical and ML signal generation, automated AI verification of external signal channels, and new-listing screening.

## How It Works

- **Exchange as Primary Source:** All prices, 24h tickers, order books, historical klines, and listing metadata are retrieved from the Binance Spot API (`/api/v3`), with automatic fallback to USD-M Futures (`/fapi/v1`) for futures-only coins. Delisted pairs are detected and pruned automatically.
- **Signal Generation:** Produces structured `BUY` / `SELL` / `HOLD` signals with confidence scores by combining technical indicators (RSI, MACD, Bollinger Bands), 22 candlestick and chart patterns, verified-source sentiment, and a periodically retrained `RandomForestClassifier`.
- **AI Source Verification & Ranking:** Extracts trading claims from public Telegram channels (using Gemini, an OpenAI-compatible API, or built-in multilingual NLP), verifies entry prices, directions, and targets against Binance market history within internal error margins, scores each source by accuracy and freshness, and automatically replaces underperforming or stale sources.
- **New Listings Analysis:** Progressively identifies newly listed Binance USDT pairs and computes a `0–100` potential score from liquidity, spread, order-book imbalance, post-listing trend, 24h momentum, volume acceleration, and volatility. High-scoring listings (`>= 60`) are added to the general watchlist automatically.
- **Scheduled Reports & Alerts:** Background tasks deliver per-user scheduled market summaries (`15 min` – `7 d`) alongside real-time price, volume, pattern, and new-listing alerts protected by per-symbol/pattern cooldowns.

## Key Features

- Real-time Binance prices and 24h market statistics
- Multi-factor trading signals (technical indicators, 22 patterns, ML forecast, verified source sentiment)
- Automated verification, scoring, and replacement of Telegram signal sources with decision history
- Newly listed coin discovery, potential scoring, general-list management, and per-user coin subscriptions
- Manual addition of any Binance-traded coin outside the default list, validated against live exchange data and added to the user's personal watchlist
- Configurable scheduled report intervals per user and alert deduplication
- Full localization across 10 languages (`en`, `uk`, `ru`, `es`, `de`, `fr`, `pt`, `tr`, `zh`, `ja`), defaulting to English with a first-launch selector and on-demand switching for all menus, cards, reports, and alerts

## Bot Interface

Interactive menu sections: **Prices**, **AI Signals**, **New Listings**, **AI Sources**, **Market Stats**, **Trader Sentiment**, **Subscription**, **Report Interval**, **Language**.

| Command | Function |
| --- | --- |
| `/start` | Initial language selection and main menu |
| `/language` | Switch bot interface and content language |
| `/interval <duration>` | Set scheduled report interval (e.g. `30`, `2h`, `1d`) |
| `/add_coin <tickers>` | Add one or more coins not in the default list (e.g. `TIA`, `ENA FET`) |
| `/add_source <@channel>` | Submit a public Telegram channel for Binance verification |
| `/analyze_post <@channel> <text>` | Verify a single trading post against Binance |
| `/help` | Display available commands |
| `/cancel` | Cancel active input |

## Technical Overview

- **Backend & Bot:** Python 3, `asyncio`, `aiogram 3`, `aiohttp`, `requests`
- **Data & ML:** `pandas`, `NumPy`, `scikit-learn` (`RandomForestClassifier`, `StandardScaler`)
- **Storage:** SQLite with automatic schema migrations (users, watchlists, tracked coins, source claims, verification metrics, decision logs, pattern history)
- **Localization:** Structured JSON translation packs and language-agnostic payload storage so dynamic analytics render in each user's selected language
- **Testing:** Automated unit and async integration tests covering all 10 locales, interval scheduling, exchange claim verification, source replacement, new-listing scoring, delisted-pair pruning, and alert cooldowns
