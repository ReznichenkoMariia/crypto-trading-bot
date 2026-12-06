import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

SUPPORTED_QUOTE_ASSETS: Tuple[str, ...] = ('USDT', 'USDC', 'FDUSD', 'BTC', 'ETH', 'BNB', 'EUR')
AUTO_SUFFIX_QUOTES: Tuple[str, ...] = ('USDT', 'USDC', 'FDUSD')
USD_QUOTE_ASSETS = {'USDT', 'USDC', 'FDUSD'}

# Rebranded / migrated Binance tickers mapped to their active base asset
TICKER_ALIASES: Dict[str, str] = {
    'MATIC': 'POL',
    'FTM': 'S',
    'RNDR': 'RENDER',
    'MKR': 'SKY',
    'EOS': 'A',
    'AGIX': 'FET',
    'OCEAN': 'FET',
    'KLAY': 'KAIA',
    'GAL': 'G',
}


def utc_now() -> datetime:
    """Returns naive UTC datetime compatible with SQLite CURRENT_TIMESTAMP."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def parse_dt(value: object) -> Optional[datetime]:
    """Safely parses ISO datetime strings into naive UTC datetime."""
    if value is None or value == '':
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value
    raw = str(value).strip()
    if raw.endswith('Z'):
        raw = raw[:-1] + '+00:00'
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def split_symbol_quote(symbol: str) -> Tuple[str, str]:
    """Splits a Binance trading pair into (base_asset, quote_asset)."""
    sym = symbol.upper()
    for quote in SUPPORTED_QUOTE_ASSETS:
        if sym.endswith(quote) and len(sym) > len(quote):
            return sym[:-len(quote)], quote
    return sym, 'USDT'


def format_price(value: float) -> str:
    """Adaptive decimal price formatter avoiding scientific notation and zero-truncation."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return '0'
    if num == 0.0:
        return '0'
    sign = '-' if num < 0 else ''
    v = abs(num)
    if v >= 1000.0:
        return f"{sign}{v:,.2f}"
    if v >= 1.0:
        text = f"{v:,.4f}".rstrip('0').rstrip('.')
        if '.' not in text:
            return f"{sign}{v:,.2f}"
        frac = text.split('.', 1)[1]
        if len(frac) < 2:
            return f"{sign}{v:,.2f}"
        return f"{sign}{text}"
    if v >= 0.01:
        text = f"{v:.4f}".rstrip('0').rstrip('.')
        if '.' in text and len(text.split('.', 1)[1]) < 2:
            return f"{sign}{v:.2f}"
        return f"{sign}{text}"
    if v >= 0.0001:
        return f"{sign}{v:.6f}".rstrip('0').rstrip('.')
    if v >= 1e-8:
        return f"{sign}{v:.8f}".rstrip('0').rstrip('.')
    return f"{sign}{v:.10f}".rstrip('0').rstrip('.')


def format_quote_price(value: float, symbol: str = 'USDT') -> str:
    """Formats a price with its appropriate quote symbol ($, EUR, BTC, etc.)."""
    _, quote = split_symbol_quote(symbol)
    formatted = format_price(value)
    if quote in USD_QUOTE_ASSETS:
        return f"${formatted}"
    if quote == 'EUR':
        return f"€{formatted}"
    return f"{formatted} {quote}"


def format_macd(value: float) -> str:
    """Adaptive MACD formatter preserving precision for low-priced tokens."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return '0.0000'
    if num == 0.0:
        return '0.0000'
    v = abs(num)
    if v >= 1.0:
        return f"{num:.4f}"
    if v >= 0.001:
        return f"{num:.5f}".rstrip('0').rstrip('.')
    if v >= 1e-8:
        return f"{num:.8f}".rstrip('0').rstrip('.')
    return f"{num:.10f}".rstrip('0').rstrip('.')


def normalize_telegram_source(raw: str) -> Optional[Tuple[str, str]]:
    """
    Normalizes Telegram channel handles/URLs (@name, t.me/name, https://t.me/s/name)
    into ('@name', 'https://t.me/s/name').
    """
    value = raw.strip()
    if not value:
        return None
    patterns = [
        r'^https?://(?:www\.)?(?:t\.me|telegram\.me)/s/([A-Za-z0-9_]{4,64})/?$',
        r'^https?://(?:www\.)?(?:t\.me|telegram\.me)/([A-Za-z0-9_]{4,64})/?$',
        r'^@?([A-Za-z0-9_]{4,64})$',
    ]
    for pattern in patterns:
        match = re.match(pattern, value)
        if match:
            slug = match.group(1)
            return f"@{slug}", f"https://t.me/s/{slug}"
    return None


def parse_coin_symbols(
    raw: str,
    limit: int = 10,
    quote_asset: str = 'USDT',
    apply_aliases: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Parses user-entered tickers (e.g. 'tia, $ENA fet/usdt eth/btc BTCUSDC s') into unique
    Binance pair symbols. Supports 1-letter tickers, explicit quote pairs, and rejects
    pure numbers or bare quote assets. Returns (valid_symbols, invalid_tokens).
    """
    valid: List[str] = []
    invalid: List[str] = []
    default_q = quote_asset.upper()

    for token in re.split(r'[\s,;]+', (raw or '').strip()):
        if not token:
            continue
        stripped = token.lstrip('$#').upper()

        # Handle explicit pair separators like ETH/BTC, BTC-USDC, SOL_EUR
        sep_match = re.fullmatch(r'([A-Z0-9]{1,16})[/\-_]([A-Z]{2,6})', stripped)
        if sep_match and sep_match.group(2) in SUPPORTED_QUOTE_ASSETS:
            base, q = sep_match.group(1), sep_match.group(2)
            if base == q or not any(ch.isalpha() for ch in base):
                invalid.append(token[:24])
                continue
            if apply_aliases:
                base = TICKER_ALIASES.get(base, base)
            symbol = f"{base}{q}"
            if symbol not in valid:
                valid.append(symbol)
            continue

        cleaned = re.sub(r'[$#/\-_.]', '', token).upper()
        if (
            cleaned == default_q
            or not re.fullmatch(r'[A-Z0-9]{1,20}', cleaned)
            or not any(ch.isalpha() for ch in cleaned)
        ):
            invalid.append(token[:24])
            continue

        matched_quote = None
        for q in AUTO_SUFFIX_QUOTES:
            if cleaned.endswith(q) and len(cleaned) > len(q):
                matched_quote = q
                break

        if matched_quote:
            base = cleaned[:-len(matched_quote)]
            if apply_aliases:
                base = TICKER_ALIASES.get(base, base)
            symbol = f"{base}{matched_quote}"
        else:
            base = TICKER_ALIASES.get(cleaned, cleaned) if apply_aliases else cleaned
            symbol = f"{base}{default_q}"

        if symbol not in valid:
            valid.append(symbol)
    return valid[:limit], invalid


class Config:
    BOT_TOKEN = os.getenv('BOT_TOKEN', '')
    ADMIN_IDS: List[int] = (
        [int(x.strip()) for x in os.getenv('ADMIN_IDS', '').split(',') if x.strip().isdigit()]
        if os.getenv('ADMIN_IDS')
        else []
    )
    BINANCE_API_KEY = os.getenv('BINANCE_API_KEY', '')
    BINANCE_API_SECRET = os.getenv('BINANCE_API_SECRET', '')

    # AI provider for analyzing information sources
    # Supported: 'auto' (Gemini -> OpenAI -> built-in NLP/ML), 'gemini', 'openai', 'heuristic'
    AI_PROVIDER = os.getenv('AI_PROVIDER', 'auto').lower()
    GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', '')
    GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-2.0-flash')
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    OPENAI_BASE_URL = os.getenv('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')

    # Default active Binance USDT symbols
    SYMBOLS = [
        'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'XRPUSDT', 'ADAUSDT', 'SOLUSDT',
        'DOTUSDT', 'DOGEUSDT', 'AVAXUSDT', 'POLUSDT', 'LTCUSDT', 'LINKUSDT',
        'ATOMUSDT', 'UNIUSDT', 'XLMUSDT', 'ALGOUSDT', 'VETUSDT', 'ICPUSDT',
        'FILUSDT', 'ETCUSDT', 'THETAUSDT', 'XTZUSDT', 'AAVEUSDT', 'SUSDT',
        'COMPUSDT', 'YFIUSDT', 'SUSHIUSDT', 'SNXUSDT', 'CRVUSDT', 'TONUSDT',
        'UMAUSDT', 'ZILUSDT', 'BCHUSDT', 'TRXUSDT', 'NEOUSDT', 'SUIUSDT',
        'CELRUSDT', 'ONEUSDT', 'IOSTUSDT', 'CHZUSDT', 'ENJUSDT', 'ARBUSDT',
        'MANAUSDT', 'SANDUSDT', 'GALAUSDT', 'AXSUSDT', 'OPUSDT', 'APEUSDT',
        'PEPEUSDT', 'WIFUSDT',
    ]

    # Known spot-delisted/migrated symbols deactivated during legacy DB seeding
    KNOWN_DELISTED_SYMBOLS = {'BSVUSDT', 'MATICUSDT', 'FTMUSDT', 'EOSUSDT', 'MKRUSDT', 'SLPUSDT'}
    SIGNAL_SYMBOLS = SYMBOLS

    TIMEFRAMES = ['15m', '1h', '4h', '1d']
    RSI_OVERBOUGHT = 70
    RSI_OVERSOLD = 30

    # Monitoring & scheduled reports (seconds)
    VOLUME_CHANGE_THRESHOLD = 2.0
    MONITORING_INTERVAL = 300          # 5 min
    PRICE_ALERT_THRESHOLD = 0.03       # 3%
    CHANNEL_MONITORING_INTERVAL = 600  # 10 min
    PATTERN_CHECK_INTERVAL = 300       # 5 min
    REPORT_SCHEDULER_TICK = 60         # 1 min
    NEW_LISTING_SCAN_INTERVAL = 1800   # 30 min
    DB_CLEANUP_INTERVAL = 24 * 3600    # 24 h
    DB_RETENTION_DAYS = 30

    # Alert anti-spam cooldowns (seconds)
    PATTERN_ALERT_COOLDOWN_SECONDS = 4 * 3600
    PRICE_ALERT_COOLDOWN_SECONDS = 3 * 3600
    VOLUME_ALERT_COOLDOWN_SECONDS = 3 * 3600

    # User-configurable report intervals (minutes)
    DEFAULT_REPORT_INTERVAL_MINUTES = 60
    MIN_REPORT_INTERVAL_MINUTES = 5
    MAX_REPORT_INTERVAL_MINUTES = 10080  # 7 days
    REPORT_INTERVAL_PRESETS = [15, 30, 60, 240, 720, 1440]

    # ------------------------------------------------------------------------
    # INTERNAL MARGIN-OF-ERROR & SOURCE EVALUATION PARAMETERS
    # (Configured strictly internally, NOT user-configurable)
    # ------------------------------------------------------------------------
    _SOURCE_PRICE_ERROR_MARGIN_PCT = 2.5
    _SOURCE_TARGET_ERROR_MARGIN_PCT = 4.0
    _SOURCE_DIRECTION_TOLERANCE_PCT = 0.5
    _SOURCE_EVALUATION_HORIZON_HOURS = 4
    _SOURCE_MIN_VERIFIED_CLAIMS = 3
    _SOURCE_STALE_DAYS = 7.0
    _SOURCE_REPLACEMENT_MARGIN = 0.10
    _SOURCE_MIN_ACCEPTABLE_SCORE = 0.45
    _MAX_ACTIVE_SOURCES = 10
    _INITIAL_TELEGRAM_SOURCES = [
        s.strip() for s in os.getenv('INITIAL_TELEGRAM_SOURCES', '').split(',') if s.strip()
    ]

    # ------------------------------------------------------------------------
    # NEW LISTINGS ANALYSIS (EXCHANGE AS PRIMARY SOURCE)
    # ------------------------------------------------------------------------
    NEW_LISTING_MAX_AGE_DAYS = 45
    NEW_COIN_MIN_QUOTE_VOLUME = 500_000.0
    NEW_COIN_AUTO_ADD_SCORE = 60.0
    NEW_COIN_MAX_BOOTSTRAP_CHECKS = 35
    EXCLUDED_BASE_ASSETS = {
        'USDC', 'FDUSD', 'TUSD', 'USDP', 'DAI', 'BUSD', 'EUR', 'AEUR', 'EURI',
        'USDE', 'USD1', 'XUSD', 'PYUSD', 'RLUSD', 'PAX', 'USTC', 'BFUSD', 'U',
    }
    EXCLUDED_SUFFIXES = ('UPUSDT', 'DOWNUSDT', 'BULLUSDT', 'BEARUSDT')

    # App settings
    REQUEST_TIMEOUT = 15
    CACHE_TIMEOUT = 60
    TICKER_BULK_CACHE_SECONDS = 15
    MODEL_UPDATE_INTERVAL = 3600
    COINS_PER_PAGE = 18
    MAX_COINS_PER_ADD = 10
    REPORT_MAX_USER_COINS = 10
    LOG_MAX_BYTES = 5 * 1024 * 1024
    LOG_BACKUP_COUNT = 3

    @classmethod
    def is_admin(cls, user_id: int) -> bool:
        """Returns True if ADMIN_IDS is empty (open mode) or user_id is listed as admin."""
        return not cls.ADMIN_IDS or int(user_id) in cls.ADMIN_IDS
