"""Entry point and public API facade for the multilingual Crypto Trading Bot."""

import asyncio
import logging
import os
import sys
import threading  # noqa: F401 (re-exported for convenience)
import warnings
from logging.handlers import RotatingFileHandler

from analytics import (  # noqa: F401
    MLPredictor,
    NewCoinAnalyzer,
    PatternAnalyzer,
    TradingSignalGenerator,
    calc_bollinger_bands,
    calc_macd,
    calc_rsi,
)
from binance_api import BinanceAPI  # noqa: F401
from config import (  # noqa: F401
    Config,
    SUPPORTED_QUOTE_ASSETS,
    TICKER_ALIASES,
    format_macd,
    format_price,
    format_quote_price,
    normalize_telegram_source,
    parse_coin_symbols,
    parse_dt,
    split_symbol_quote,
    utc_now,
)
from database import Database  # noqa: F401
from handlers import BotStates, MenuButtonFilter, TelegramBot  # noqa: F401
from models import (  # noqa: F401
    CoinInfo,
    InformationSource,
    MonitoringState,
    PatternSignal,
    PriceData,
    SourceClaim,
    SourceDecision,
    TraderSignal,
    UserSettings,
)
from sources import (  # noqa: F401
    AISourceAnalyzer,
    SourceRelevanceManager,
    TelegramChannelParser,
)

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        RotatingFileHandler(
            'bot.log',
            maxBytes=Config.LOG_MAX_BYTES,
            backupCount=Config.LOG_BACKUP_COUNT,
            encoding='utf-8',
        ),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


async def main():
    if not Config.BOT_TOKEN:
        logger.error("BOT_TOKEN is not set! Please set BOT_TOKEN in .env before starting.")
        return

    max_retries = 10
    retry_delay = 30

    for attempt in range(max_retries):
        try:
            logger.info("Starting bot attempt %d/%d", attempt + 1, max_retries)
            bot = TelegramBot(Config.BOT_TOKEN)
            await bot.run()
            logger.info("Bot stopped gracefully.")
            break
        except Exception as e:
            logger.error("Bot crashed on attempt %d: %s", attempt + 1, str(e))
            if attempt < max_retries - 1:
                logger.info("Restarting in %s seconds...", retry_delay)
                await asyncio.sleep(retry_delay)
                retry_delay = min(retry_delay * 1.5, 300)
            else:
                logger.error("Max retries exceeded. Bot stopped.")
                raise


if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Bot stopped by user")
    except Exception as e:
        logger.error("Fatal error: %s", str(e))
