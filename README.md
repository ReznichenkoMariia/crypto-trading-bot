# Crypto Trading Bot

Asynchronous Telegram bot for Binance market monitoring (Spot with automatic USD-M Futures fallback), combined technical and ML signal generation, automated AI verification of external signal channels, and new-listing screening.

## How It Works

- **Exchange as Primary Source:** All prices, 24h tickers, order books, historical klines, and listing metadata are retrieved from the Binance Spot API (`/api/v3`), with automatic fallback to USD-M Futures (`/fapi/v1`) for futures-only coins. Delisted pairs are detected and pruned automatically.
- **Signal Generation:** Produces structured `BUY` / `SELL` / `HOLD` signals with confidence scores by combining technical indicators (RSI, MACD, Bollinger Bands), 22 candlestick and chart patterns, verified-source sentiment, and a periodically retrained `RandomForestClassifier` using scale-invariant cross-asset features.
- **AI Source Verification & Ranking:** Extracts trading claims from public Telegram channels via a depth-tracking HTML parser and Gemini, an OpenAI-compatible API, or built-in multilingual NLP. Verifies entry prices, directions, and targets against Binance market history within internal error margins, scores each source by accuracy and freshness, and automatically replaces underperforming or stale sources.
- **New Listings Analysis:** Progressively identifies newly listed Binance USDT pairs and computes a `0–100` potential score from liquidity, spread, order-book imbalance, post-listing trend, 24h momentum, volume acceleration, and volatility. High-scoring listings (`>= 60`) are added to the general watchlist automatically.
- **Scheduled Reports & Alerts:** Background tasks deliver per-user scheduled market summaries (`5 min` – `7 d`) alongside real-time price, volume, pattern, and new-listing alerts protected by persistent SQLite cooldowns.

## Key Features

- Real-time Binance Spot and USD-M Futures prices with adaptive decimal formatting (no zero-truncation or scientific notation on micro-cap tokens)
- Multi-factor trading signals (RSI, MACD, Bollinger Bands, 22 patterns, scale-invariant ML forecast, deduplicated verified-source sentiment)
- Automated verification, scoring, and replacement of Telegram signal sources with decision history
- Newly listed coin discovery, potential scoring, general-list management, and per-user coin subscriptions
- Manual addition of coins outside the default list, supporting Spot/Futures pairs, single-letter tickers, `1000*` contracts, non-USDT quote pairs (`USDC`, `FDUSD`, `BTC`, `EUR`), and automatic mapping of rebranded tickers (e.g. `MATIC` → `POL`, `FTM` → `S`)
- Isolated per-user watchlists, optional administrator access control (`ADMIN_IDS`) for shared list and source mutations, and automatic unsubscription of blocked chats
- Full localization across 10 languages (`en`, `uk`, `ru`, `es`, `de`, `fr`, `pt`, `tr`, `zh`, `ja`), defaulting to English with a first-launch selector and on-demand switching for all menus, cards, reports, and alerts

## Bot Interface

Interactive menu sections: **Prices**, **AI Signals**, **New Listings**, **AI Sources**, **Market Stats**, **Trader Sentiment**, **Subscription**, **Report Interval**, **Language**.

| Command | Function |
| --- | --- |
| `/start` | Initial language selection and main menu |
| `/language` | Switch bot interface and content language |
| `/interval <duration>` | Set scheduled report interval (e.g. `5`, `30`, `2h`, `1d`) |
| `/add_coin <tickers>` | Add one or more coins outside the default list (e.g. `TIA`, `FARTCOIN`, `ETH/BTC`) |
| `/add_source <@channel>` | Submit a public Telegram channel for Binance verification |
| `/analyze_post <@channel> <text>` | Verify a single trading post against Binance |
| `/help` | Display available commands |
| `/cancel` | Cancel active input |

## Technical Overview

- **Architecture:** Modular Python package split into `config.py`, `models.py`, `database.py`, `binance_api.py`, `sources.py`, `analytics.py`, `handlers.py`, `i18n.py`, and `bot.py` (entry point with rotating file logs)
- **Backend & Bot:** Python 3, `asyncio`, `aiogram 3`, `aiohttp`, `requests`
- **Data & ML:** `pandas`, `NumPy`, `scikit-learn` (`RandomForestClassifier`, `StandardScaler`)
- **Storage:** SQLite in WAL mode with indexes, automatic schema migrations, deduplicated signal history, persistent alert cooldowns, and periodic 30-day retention cleanup
- **Localization:** Structured JSON translation packs (`locales/*.json`) and language-agnostic payload storage so dynamic analytics render in each user's selected language
- **Testing:** Automated unit and async integration tests covering all 10 locales, adaptive formatting, HTML parsing, scale-invariant ML features, interval scheduling, exchange claim verification, source replacement, new-listing scoring, Spot/Futures fallback, watchlist isolation, admin access control, and persistent alert cooldowns
