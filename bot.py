import asyncio
import hashlib
import hmac
import html
import json
import logging
import math
import os
import re
import sqlite3
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode

import aiohttp
import numpy as np
import pandas as pd
import requests
from aiogram import Bot, Dispatcher, F, Router, types
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import BaseFilter, Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    Message,
    ReplyKeyboardMarkup,
)
from aiogram.utils.keyboard import InlineKeyboardBuilder
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from i18n import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    format_claim_notes,
    format_coin_summary,
    format_decision_reason,
    format_decision_type,
    format_interval,
    format_pattern_desc,
    format_pattern_name,
    format_rating_label,
    format_reasoning_item,
    format_sentiment_label,
    format_signal_label,
    format_source_status,
    get_all_button_texts,
    get_language_label,
    normalize_lang,
    parse_interval_input,
    tr,
)

warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('bot.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    """Returns naive UTC datetime compatible with SQLite CURRENT_TIMESTAMP."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def parse_dt(value: Any) -> Optional[datetime]:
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


def parse_coin_symbols(raw: str, limit: int = 10, quote_asset: str = 'USDT') -> Tuple[List[str], List[str]]:
    """
    Parses user-entered tickers (e.g. 'tia, $ENA fet/usdt JUPUSDT') into unique Binance
    pair symbols ('TIAUSDT', 'ENAUSDT', ...). Returns (valid_symbols, invalid_tokens).
    """
    valid: List[str] = []
    invalid: List[str] = []
    for token in re.split(r'[\s,;]+', (raw or '').strip()):
        if not token:
            continue
        cleaned = re.sub(r'[$#/\-_.]', '', token).upper()
        if (
            cleaned == quote_asset
            or not re.fullmatch(r'[A-Z0-9]{1,20}', cleaned)
            or not any(ch.isalpha() for ch in cleaned)
        ):
            invalid.append(token[:24])
            continue
        symbol = cleaned if cleaned.endswith(quote_asset) else f"{cleaned}{quote_asset}"
        if symbol not in valid:
            valid.append(symbol)
    return valid[:limit], invalid


# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    BOT_TOKEN = os.getenv('BOT_TOKEN', '')
    ADMIN_IDS = (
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

    # Default active Binance USDT symbols (delisted pairs removed, modern pairs included)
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

    # Known delisted/migrated symbols cleaned up automatically from older databases
    KNOWN_DELISTED_SYMBOLS = {'BSVUSDT', 'MATICUSDT', 'FTMUSDT', 'EOSUSDT', 'MKRUSDT', 'SLPUSDT'}

    SIGNAL_SYMBOLS = SYMBOLS

    TIMEFRAMES = ['15m', '1h', '4h', '1d']
    RSI_OVERBOUGHT = 70
    RSI_OVERSOLD = 30

    # Monitoring & scheduled reports
    VOLUME_CHANGE_THRESHOLD = 2.0
    MONITORING_INTERVAL = 300          # 5 min
    PRICE_ALERT_THRESHOLD = 0.03       # 3%
    CHANNEL_MONITORING_INTERVAL = 600  # 10 min
    PATTERN_CHECK_INTERVAL = 300       # 5 min
    REPORT_SCHEDULER_TICK = 60         # 1 min
    NEW_LISTING_SCAN_INTERVAL = 1800   # 30 min

    # Alert anti-spam cooldowns (seconds)
    PATTERN_ALERT_COOLDOWN_SECONDS = 4 * 3600   # 4h per (symbol, pattern_type, timeframe)
    PRICE_ALERT_COOLDOWN_SECONDS = 3 * 3600     # 3h per (symbol, direction) unless +3% further move
    VOLUME_ALERT_COOLDOWN_SECONDS = 3 * 3600    # 3h per symbol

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


# ============================================================================
# DATA MODELS
# ============================================================================

@dataclass
class PriceData:
    symbol: str
    price: float
    change_24h: float
    volume_24h: float
    timestamp: datetime


@dataclass
class TraderSignal:
    channel: str
    symbol: str
    signal_type: str  # BUY, SELL, HOLD
    confidence: float
    message: str
    timestamp: datetime
    price_at_signal: float


@dataclass
class PatternSignal:
    symbol: str
    pattern_type: str
    timeframe: str
    confidence: float
    price: float
    timestamp: datetime
    description: str = ''
    level: Optional[float] = None


@dataclass
class InformationSource:
    id: int
    name: str
    source_type: str
    url: str
    status: str  # 'candidate', 'active', 'archived'
    reliability_score: float = 0.0
    accuracy_rate: float = 0.0
    direction_accuracy: float = 0.0
    avg_price_error_pct: float = 0.0
    relevance_score: float = 0.0
    total_claims: int = 0
    verified_claims: int = 0
    within_margin_claims: int = 0
    added_at: Optional[datetime] = None
    last_checked_at: Optional[datetime] = None
    last_claim_at: Optional[datetime] = None
    last_evaluated_at: Optional[datetime] = None
    replaced_by: Optional[str] = None


@dataclass
class SourceClaim:
    id: Optional[int]
    source_id: int
    source_name: str
    external_post_id: str
    symbol: str
    claimed_direction: str  # BUY, SELL, HOLD
    claimed_price: Optional[float]
    target_price: Optional[float]
    ai_confidence: float
    ai_quality_score: float
    ai_summary: str
    raw_text: str
    post_timestamp: datetime
    exchange_price_at_post: Optional[float] = None
    exchange_price_after: Optional[float] = None
    actual_change_pct: Optional[float] = None
    price_error_pct: Optional[float] = None
    within_margin: Optional[bool] = None
    direction_matched: Optional[bool] = None
    verification_score: Optional[float] = None
    verified_at: Optional[datetime] = None
    verification_notes: str = ''


@dataclass
class SourceDecision:
    id: Optional[int]
    decision_type: str  # 'REPLACED', 'PROMOTED', 'KEPT_OLD', 'DEACTIVATED'
    new_source_name: str
    old_source_name: Optional[str]
    new_score: float
    old_score: Optional[float]
    reason: str
    created_at: datetime = field(default_factory=utc_now)


@dataclass
class CoinInfo:
    symbol: str
    base_asset: str
    is_new_listing: bool = False
    in_general_list: bool = True
    potential_score: float = 0.0
    potential_rating: str = 'STANDARD'  # HIGH, MEDIUM, LOW, STANDARD, DELISTED
    potential_summary: str = ''
    listing_detected_at: Optional[datetime] = None
    first_kline_time: Optional[datetime] = None
    initial_price: float = 0.0
    current_price: float = 0.0
    volume_24h_quote: float = 0.0
    last_analyzed_at: Optional[datetime] = None


@dataclass
class UserSettings:
    user_id: int
    username: Optional[str]
    subscribed: bool
    report_interval_minutes: int
    last_report_at: Optional[datetime]
    language: str = DEFAULT_LANGUAGE
    language_selected: bool = False


@dataclass
class MonitoringState:
    last_prices: Dict[str, float] = field(default_factory=dict)
    last_volumes: Dict[str, float] = field(default_factory=dict)
    last_signals: Dict[str, Dict] = field(default_factory=dict)
    user_subscriptions: Set[int] = field(default_factory=set)
    trader_signals: List[TraderSignal] = field(default_factory=list)
    pattern_signals: List[PatternSignal] = field(default_factory=list)
    pattern_cooldowns: Dict[Tuple[str, str, str], datetime] = field(default_factory=dict)
    price_alert_cooldowns: Dict[Tuple[str, str], Tuple[datetime, float]] = field(default_factory=dict)
    volume_alert_cooldowns: Dict[str, datetime] = field(default_factory=dict)
    ml_model: Any = None
    scaler: Any = None


# ============================================================================
# DATABASE (Thread-safe SQLite with automatic schema migrations)
# ============================================================================

class Database:
    def __init__(self, db_path: str = 'trading_bot.db'):
        self.db_path = db_path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.create_tables()
        self._seed_default_coins()
        self._seed_initial_sources()

    def close(self):
        with self._lock:
            self.conn.close()

    def _column_exists(self, table: str, column: str) -> bool:
        cursor = self.conn.cursor()
        cursor.execute(f"PRAGMA table_info({table})")
        return any(row['name'] == column for row in cursor.fetchall())

    def create_tables(self):
        with self._lock:
            cursor = self.conn.cursor()

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS trader_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    channel TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal_type TEXT NOT NULL,
                    confidence REAL,
                    message TEXT,
                    price_at_signal REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS pattern_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    pattern_type TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    confidence REAL,
                    price REAL,
                    description TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY,
                    username TEXT,
                    subscribed BOOLEAN DEFAULT FALSE,
                    report_interval_minutes INTEGER DEFAULT 60,
                    last_report_at DATETIME,
                    language TEXT DEFAULT 'en',
                    language_selected BOOLEAN DEFAULT FALSE,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Backwards-compatible migrations for existing databases
            if not self._column_exists('users', 'report_interval_minutes'):
                cursor.execute(
                    f"ALTER TABLE users ADD COLUMN report_interval_minutes INTEGER DEFAULT {Config.DEFAULT_REPORT_INTERVAL_MINUTES}"
                )
            if not self._column_exists('users', 'last_report_at'):
                cursor.execute("ALTER TABLE users ADD COLUMN last_report_at DATETIME")
            if not self._column_exists('users', 'language'):
                cursor.execute(f"ALTER TABLE users ADD COLUMN language TEXT DEFAULT '{DEFAULT_LANGUAGE}'")
            if not self._column_exists('users', 'language_selected'):
                cursor.execute("ALTER TABLE users ADD COLUMN language_selected BOOLEAN DEFAULT 0")

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS price_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    symbol TEXT,
                    alert_type TEXT,
                    price REAL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS coins (
                    symbol TEXT PRIMARY KEY,
                    base_asset TEXT NOT NULL,
                    is_new_listing BOOLEAN DEFAULT FALSE,
                    in_general_list BOOLEAN DEFAULT TRUE,
                    potential_score REAL DEFAULT 0.0,
                    potential_rating TEXT DEFAULT 'STANDARD',
                    potential_summary TEXT DEFAULT '',
                    listing_detected_at DATETIME,
                    first_kline_time DATETIME,
                    initial_price REAL DEFAULT 0.0,
                    current_price REAL DEFAULT 0.0,
                    volume_24h_quote REAL DEFAULT 0.0,
                    last_analyzed_at DATETIME
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS exchange_symbol_catalog (
                    symbol TEXT PRIMARY KEY,
                    first_seen_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_coin_subscriptions (
                    user_id INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    subscribed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, symbol)
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS information_sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    source_type TEXT DEFAULT 'telegram_channel',
                    url TEXT NOT NULL,
                    status TEXT DEFAULT 'candidate',
                    reliability_score REAL DEFAULT 0.0,
                    accuracy_rate REAL DEFAULT 0.0,
                    direction_accuracy REAL DEFAULT 0.0,
                    avg_price_error_pct REAL DEFAULT 0.0,
                    relevance_score REAL DEFAULT 0.0,
                    total_claims INTEGER DEFAULT 0,
                    verified_claims INTEGER DEFAULT 0,
                    within_margin_claims INTEGER DEFAULT 0,
                    added_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    last_checked_at DATETIME,
                    last_claim_at DATETIME,
                    last_evaluated_at DATETIME,
                    replaced_by TEXT
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS source_claims (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id INTEGER NOT NULL,
                    source_name TEXT NOT NULL,
                    external_post_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    claimed_direction TEXT NOT NULL,
                    claimed_price REAL,
                    target_price REAL,
                    ai_confidence REAL DEFAULT 0.5,
                    ai_quality_score REAL DEFAULT 0.5,
                    ai_summary TEXT DEFAULT '',
                    raw_text TEXT DEFAULT '',
                    post_timestamp DATETIME NOT NULL,
                    exchange_price_at_post REAL,
                    exchange_price_after REAL,
                    actual_change_pct REAL,
                    price_error_pct REAL,
                    within_margin BOOLEAN,
                    direction_matched BOOLEAN,
                    verification_score REAL,
                    verified_at DATETIME,
                    verification_notes TEXT DEFAULT '',
                    UNIQUE(source_id, external_post_id, symbol)
                )
            ''')

            cursor.execute('''
                CREATE TABLE IF NOT EXISTS source_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_type TEXT NOT NULL,
                    new_source_name TEXT NOT NULL,
                    old_source_name TEXT,
                    new_score REAL DEFAULT 0.0,
                    old_score REAL,
                    reason TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            self.conn.commit()

    def _seed_default_coins(self):
        with self._lock:
            cursor = self.conn.cursor()
            for symbol in Config.SYMBOLS:
                base = symbol[:-4] if symbol.endswith('USDT') else symbol
                cursor.execute('''
                    INSERT OR IGNORE INTO coins (symbol, base_asset, is_new_listing, in_general_list, potential_rating)
                    VALUES (?, ?, 0, 1, 'STANDARD')
                ''', (symbol, base))
            # Automatically deactivate known spot-delisted symbols from older DB seeds
            for dead in Config.KNOWN_DELISTED_SYMBOLS:
                cursor.execute(
                    "UPDATE coins SET in_general_list = 0, potential_rating = 'DELISTED' WHERE symbol = ? AND in_general_list = 1",
                    (dead,),
                )
            self.conn.commit()

    def _seed_initial_sources(self):
        for raw_src in Config._INITIAL_TELEGRAM_SOURCES:
            normalized = normalize_telegram_source(raw_src)
            if normalized:
                name, url = normalized
                self.add_information_source(name, 'telegram_channel', url, status='active')

    # --- Users, language & report intervals ---

    def _row_to_user(self, row: sqlite3.Row) -> UserSettings:
        return UserSettings(
            user_id=row['user_id'],
            username=row['username'],
            subscribed=bool(row['subscribed']),
            report_interval_minutes=int(row['report_interval_minutes'] or Config.DEFAULT_REPORT_INTERVAL_MINUTES),
            last_report_at=parse_dt(row['last_report_at']),
            language=normalize_lang(row['language']),
            language_selected=bool(row['language_selected']),
        )

    def ensure_user(self, user_id: int, username: Optional[str] = None) -> UserSettings:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT OR IGNORE INTO users
                (user_id, username, subscribed, report_interval_minutes, language, language_selected)
                VALUES (?, ?, 0, ?, ?, 0)
            ''', (user_id, username, Config.DEFAULT_REPORT_INTERVAL_MINUTES, DEFAULT_LANGUAGE))
            if username is not None:
                cursor.execute('UPDATE users SET username = ? WHERE user_id = ?', (username, user_id))
            self.conn.commit()
            return self.get_user_settings(user_id)

    def get_user_settings(self, user_id: int) -> UserSettings:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                '''SELECT user_id, username, subscribed, report_interval_minutes,
                          last_report_at, language, language_selected
                   FROM users WHERE user_id = ?''',
                (user_id,),
            )
            row = cursor.fetchone()
            if not row:
                return self.ensure_user(user_id)
            return self._row_to_user(row)

    def get_user_language(self, user_id: int) -> str:
        return self.get_user_settings(user_id).language

    def set_user_language(self, user_id: int, lang: str, username: Optional[str] = None) -> str:
        code = normalize_lang(lang)
        with self._lock:
            self.ensure_user(user_id, username)
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE users SET language = ?, language_selected = 1 WHERE user_id = ?',
                (code, user_id),
            )
            self.conn.commit()
        return code

    def set_user_subscription(self, user_id: int, subscribed: bool, username: Optional[str] = None):
        with self._lock:
            self.ensure_user(user_id, username)
            cursor = self.conn.cursor()
            cursor.execute('UPDATE users SET subscribed = ? WHERE user_id = ?', (1 if subscribed else 0, user_id))
            self.conn.commit()

    def set_user_report_interval(self, user_id: int, interval_minutes: int, username: Optional[str] = None) -> int:
        clamped = max(Config.MIN_REPORT_INTERVAL_MINUTES, min(Config.MAX_REPORT_INTERVAL_MINUTES, int(interval_minutes)))
        with self._lock:
            self.ensure_user(user_id, username)
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE users SET report_interval_minutes = ? WHERE user_id = ?',
                (clamped, user_id),
            )
            self.conn.commit()
        return clamped

    def mark_user_report_sent(self, user_id: int, sent_at: Optional[datetime] = None):
        ts = (sent_at or utc_now()).isoformat(sep=' ')
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('UPDATE users SET last_report_at = ? WHERE user_id = ?', (ts, user_id))
            self.conn.commit()

    def get_subscribed_users(self) -> List[UserSettings]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                '''SELECT user_id, username, subscribed, report_interval_minutes,
                          last_report_at, language, language_selected
                   FROM users WHERE subscribed = 1'''
            )
            return [self._row_to_user(r) for r in cursor.fetchall()]

    def get_due_report_users(self, now: Optional[datetime] = None) -> List[UserSettings]:
        current = now or utc_now()
        due = []
        for user in self.get_subscribed_users():
            if user.last_report_at is None:
                due.append(user)
            elif current - user.last_report_at >= timedelta(minutes=user.report_interval_minutes):
                due.append(user)
        return due

    # --- Per-user coin subscriptions ---

    def subscribe_user_to_coin(self, user_id: int, symbol: str):
        with self._lock:
            self.ensure_user(user_id)
            cursor = self.conn.cursor()
            cursor.execute(
                'INSERT OR IGNORE INTO user_coin_subscriptions (user_id, symbol) VALUES (?, ?)',
                (user_id, symbol.upper()),
            )
            self.conn.commit()

    def unsubscribe_user_from_coin(self, user_id: int, symbol: str):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                'DELETE FROM user_coin_subscriptions WHERE user_id = ? AND symbol = ?',
                (user_id, symbol.upper()),
            )
            self.conn.commit()

    def toggle_user_coin_subscription(self, user_id: int, symbol: str) -> bool:
        symbol_u = symbol.upper()
        with self._lock:
            current = self.get_user_subscribed_coins(user_id)
            if symbol_u in current:
                self.unsubscribe_user_from_coin(user_id, symbol_u)
                return False
            self.subscribe_user_to_coin(user_id, symbol_u)
            return True

    def get_user_subscribed_coins(self, user_id: int) -> List[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                'SELECT symbol FROM user_coin_subscriptions WHERE user_id = ? ORDER BY subscribed_at DESC, rowid DESC',
                (user_id,),
            )
            return [r['symbol'] for r in cursor.fetchall()]

    def get_all_user_subscribed_symbols(self) -> Set[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT DISTINCT ucs.symbol
                FROM user_coin_subscriptions ucs
                INNER JOIN users u ON u.user_id = ucs.user_id
                WHERE u.subscribed = 1
            ''')
            return {r['symbol'] for r in cursor.fetchall()}

    def get_users_interested_in_symbol(self, symbol: str) -> List[int]:
        symbol_u = symbol.upper()
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT DISTINCT u.user_id
                FROM users u
                LEFT JOIN user_coin_subscriptions ucs ON u.user_id = ucs.user_id
                WHERE u.subscribed = 1
                  AND (
                      ucs.symbol = ?
                      OR NOT EXISTS (
                          SELECT 1 FROM user_coin_subscriptions x WHERE x.user_id = u.user_id
                      )
                  )
            ''', (symbol_u,))
            return [r['user_id'] for r in cursor.fetchall()]

    # --- Dynamic coin registry & new listings ---

    def _row_to_coin(self, row: sqlite3.Row) -> CoinInfo:
        return CoinInfo(
            symbol=row['symbol'],
            base_asset=row['base_asset'],
            is_new_listing=bool(row['is_new_listing']),
            in_general_list=bool(row['in_general_list']),
            potential_score=float(row['potential_score'] or 0.0),
            potential_rating=row['potential_rating'] or 'STANDARD',
            potential_summary=row['potential_summary'] or '',
            listing_detected_at=parse_dt(row['listing_detected_at']),
            first_kline_time=parse_dt(row['first_kline_time']),
            initial_price=float(row['initial_price'] or 0.0),
            current_price=float(row['current_price'] or 0.0),
            volume_24h_quote=float(row['volume_24h_quote'] or 0.0),
            last_analyzed_at=parse_dt(row['last_analyzed_at']),
        )

    def upsert_coin(self, coin: CoinInfo):
        with self._lock:
            cursor = self.conn.cursor()
            existing = self.get_coin(coin.symbol)
            in_general = existing.in_general_list if existing is not None else coin.in_general_list
            detected = (
                (existing.listing_detected_at if existing and existing.listing_detected_at else None)
                or coin.listing_detected_at
                or utc_now()
            )
            cursor.execute('''
                INSERT INTO coins (
                    symbol, base_asset, is_new_listing, in_general_list,
                    potential_score, potential_rating, potential_summary,
                    listing_detected_at, first_kline_time, initial_price,
                    current_price, volume_24h_quote, last_analyzed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    base_asset = excluded.base_asset,
                    is_new_listing = excluded.is_new_listing,
                    in_general_list = ?,
                    potential_score = excluded.potential_score,
                    potential_rating = excluded.potential_rating,
                    potential_summary = excluded.potential_summary,
                    listing_detected_at = COALESCE(coins.listing_detected_at, excluded.listing_detected_at),
                    first_kline_time = COALESCE(excluded.first_kline_time, coins.first_kline_time),
                    initial_price = CASE WHEN excluded.initial_price > 0 THEN excluded.initial_price ELSE coins.initial_price END,
                    current_price = excluded.current_price,
                    volume_24h_quote = excluded.volume_24h_quote,
                    last_analyzed_at = excluded.last_analyzed_at
            ''', (
                coin.symbol.upper(),
                coin.base_asset.upper(),
                1 if coin.is_new_listing else 0,
                1 if in_general else 0,
                coin.potential_score,
                coin.potential_rating,
                coin.potential_summary,
                detected.isoformat(sep=' ') if detected else None,
                coin.first_kline_time.isoformat(sep=' ') if coin.first_kline_time else None,
                coin.initial_price,
                coin.current_price,
                coin.volume_24h_quote,
                (coin.last_analyzed_at or utc_now()).isoformat(sep=' '),
                1 if in_general else 0,
            ))
            self.conn.commit()

    def set_coin_in_general_list(self, symbol: str, in_general: bool):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE coins SET in_general_list = ? WHERE symbol = ?',
                (1 if in_general else 0, symbol.upper()),
            )
            self.conn.commit()

    def register_custom_coin(
        self,
        symbol: str,
        base_asset: str,
        current_price: float = 0.0,
        volume_24h_quote: float = 0.0,
    ):
        """Starts tracking a user-requested coin without adding it to the shared general list."""
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO coins (
                    symbol, base_asset, is_new_listing, in_general_list, potential_rating,
                    current_price, volume_24h_quote, last_analyzed_at
                )
                VALUES (?, ?, 0, 0, 'STANDARD', ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    potential_rating = CASE
                        WHEN coins.potential_rating = 'DELISTED' THEN 'STANDARD'
                        ELSE coins.potential_rating
                    END,
                    current_price = excluded.current_price,
                    volume_24h_quote = excluded.volume_24h_quote
            ''', (
                symbol.upper(),
                base_asset.upper(),
                current_price,
                volume_24h_quote,
                utc_now().isoformat(sep=' '),
            ))
            self.conn.commit()

    def mark_delisted_coins(
        self,
        active_exchange_symbols: Set[str],
        include_custom: bool = True,
    ) -> List[str]:
        """Deactivates tracked coins that are no longer actively trading on Binance."""
        if not active_exchange_symbols:
            return []
        deactivated: List[str] = []
        with self._lock:
            cursor = self.conn.cursor()
            if include_custom:
                cursor.execute("SELECT symbol FROM coins WHERE in_general_list = 1 OR potential_rating != 'DELISTED'")
            else:
                cursor.execute("SELECT symbol FROM coins WHERE in_general_list = 1")
            for row in cursor.fetchall():
                sym = row['symbol']
                if sym not in active_exchange_symbols:
                    cursor.execute(
                        "UPDATE coins SET in_general_list = 0, potential_rating = 'DELISTED' WHERE symbol = ?",
                        (sym,),
                    )
                    deactivated.append(sym)
            self.conn.commit()
        return deactivated

    def get_coin(self, symbol: str) -> Optional[CoinInfo]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM coins WHERE symbol = ?', (symbol.upper(),))
            row = cursor.fetchone()
            return self._row_to_coin(row) if row else None

    def get_general_coins(self) -> List[CoinInfo]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT * FROM coins
                WHERE in_general_list = 1 AND potential_rating != 'DELISTED'
                ORDER BY is_new_listing DESC, potential_score DESC, symbol ASC
            ''')
            return [self._row_to_coin(r) for r in cursor.fetchall()]

    def get_general_symbols(self) -> List[str]:
        return [c.symbol for c in self.get_general_coins()]

    def get_new_coins(self, limit: int = 50) -> List[CoinInfo]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT * FROM coins
                WHERE is_new_listing = 1 AND potential_rating != 'DELISTED'
                ORDER BY potential_score DESC, listing_detected_at DESC
                LIMIT ?
            ''', (limit,))
            return [self._row_to_coin(r) for r in cursor.fetchall()]

    def get_all_tracked_coins(self) -> List[CoinInfo]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                "SELECT * FROM coins WHERE potential_rating != 'DELISTED' ORDER BY is_new_listing DESC, potential_score DESC, symbol ASC"
            )
            return [self._row_to_coin(r) for r in cursor.fetchall()]

    def get_known_exchange_symbols(self) -> Set[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('SELECT symbol FROM exchange_symbol_catalog')
            return {r['symbol'] for r in cursor.fetchall()}

    def record_exchange_symbols(self, symbols: Set[str]):
        if not symbols:
            return
        with self._lock:
            cursor = self.conn.cursor()
            cursor.executemany(
                'INSERT OR IGNORE INTO exchange_symbol_catalog (symbol) VALUES (?)',
                [(s.upper(),) for s in symbols],
            )
            self.conn.commit()

    # --- Trader & Pattern signals ---

    def save_trader_signal(self, signal: TraderSignal):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO trader_signals
                (channel, symbol, signal_type, confidence, message, price_at_signal, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                signal.channel,
                signal.symbol.upper(),
                signal.signal_type,
                signal.confidence,
                signal.message,
                signal.price_at_signal,
                signal.timestamp.isoformat(sep=' '),
            ))
            self.conn.commit()

    def was_pattern_recently_saved(
        self,
        symbol: str,
        pattern_type: str,
        timeframe: str,
        cooldown_seconds: int = Config.PATTERN_ALERT_COOLDOWN_SECONDS,
    ) -> bool:
        cutoff = (utc_now() - timedelta(seconds=cooldown_seconds)).isoformat(sep=' ')
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT 1 FROM pattern_signals
                WHERE symbol = ? AND pattern_type = ? AND timeframe = ? AND timestamp >= ?
                LIMIT 1
            ''', (symbol.upper(), pattern_type, timeframe, cutoff))
            return cursor.fetchone() is not None

    def save_pattern_signal(self, signal: PatternSignal):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO pattern_signals
                (symbol, pattern_type, timeframe, confidence, price, description, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                signal.symbol.upper(),
                signal.pattern_type,
                signal.timeframe,
                signal.confidence,
                signal.price,
                signal.description,
                signal.timestamp.isoformat(sep=' '),
            ))
            self.conn.commit()

    def get_recent_trader_signals(self, hours: int = 24, active_sources_only: bool = False) -> List[TraderSignal]:
        with self._lock:
            cursor = self.conn.cursor()
            cutoff = (utc_now() - timedelta(hours=hours)).isoformat(sep=' ')
            if active_sources_only:
                cursor.execute('''
                    SELECT ts.* FROM trader_signals ts
                    INNER JOIN information_sources src ON ts.channel = src.name
                    WHERE ts.timestamp >= ? AND src.status = 'active'
                    ORDER BY ts.timestamp DESC
                ''', (cutoff,))
            else:
                cursor.execute('''
                    SELECT * FROM trader_signals
                    WHERE timestamp >= ?
                    ORDER BY timestamp DESC
                ''', (cutoff,))

            return [
                TraderSignal(
                    channel=row['channel'],
                    symbol=row['symbol'],
                    signal_type=row['signal_type'],
                    confidence=float(row['confidence'] or 0.5),
                    message=row['message'] or '',
                    price_at_signal=float(row['price_at_signal'] or 0.0),
                    timestamp=parse_dt(row['timestamp']) or utc_now(),
                )
                for row in cursor.fetchall()
            ]

    def get_recent_patterns(self, hours: int = 24) -> List[PatternSignal]:
        with self._lock:
            cursor = self.conn.cursor()
            cutoff = (utc_now() - timedelta(hours=hours)).isoformat(sep=' ')
            cursor.execute(
                'SELECT * FROM pattern_signals WHERE timestamp >= ? ORDER BY timestamp DESC',
                (cutoff,),
            )
            return [
                PatternSignal(
                    symbol=row['symbol'],
                    pattern_type=row['pattern_type'],
                    timeframe=row['timeframe'],
                    confidence=float(row['confidence'] or 0.5),
                    price=float(row['price'] or 0.0),
                    timestamp=parse_dt(row['timestamp']) or utc_now(),
                    description=row['description'] or '',
                )
                for row in cursor.fetchall()
            ]

    # --- Information sources, claims & AI decision audit ---

    def _row_to_source(self, row: sqlite3.Row) -> InformationSource:
        return InformationSource(
            id=row['id'],
            name=row['name'],
            source_type=row['source_type'],
            url=row['url'],
            status=row['status'],
            reliability_score=float(row['reliability_score'] or 0.0),
            accuracy_rate=float(row['accuracy_rate'] or 0.0),
            direction_accuracy=float(row['direction_accuracy'] or 0.0),
            avg_price_error_pct=float(row['avg_price_error_pct'] or 0.0),
            relevance_score=float(row['relevance_score'] or 0.0),
            total_claims=int(row['total_claims'] or 0),
            verified_claims=int(row['verified_claims'] or 0),
            within_margin_claims=int(row['within_margin_claims'] or 0),
            added_at=parse_dt(row['added_at']),
            last_checked_at=parse_dt(row['last_checked_at']),
            last_claim_at=parse_dt(row['last_claim_at']),
            last_evaluated_at=parse_dt(row['last_evaluated_at']),
            replaced_by=row['replaced_by'],
        )

    def add_information_source(
        self,
        name: str,
        source_type: str = 'telegram_channel',
        url: str = '',
        status: str = 'candidate',
    ) -> InformationSource:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM information_sources WHERE name = ?', (name,))
            existing = cursor.fetchone()
            if existing:
                if existing['status'] == 'archived' and status == 'candidate':
                    cursor.execute(
                        "UPDATE information_sources SET status = 'candidate', replaced_by = NULL WHERE id = ?",
                        (existing['id'],),
                    )
                    self.conn.commit()
                    cursor.execute('SELECT * FROM information_sources WHERE id = ?', (existing['id'],))
                    existing = cursor.fetchone()
                return self._row_to_source(existing)

            cursor.execute('''
                INSERT INTO information_sources (name, source_type, url, status, added_at)
                VALUES (?, ?, ?, ?, ?)
            ''', (name, source_type, url, status, utc_now().isoformat(sep=' ')))
            self.conn.commit()
            cursor.execute('SELECT * FROM information_sources WHERE name = ?', (name,))
            return self._row_to_source(cursor.fetchone())

    def get_information_source_by_name(self, name: str) -> Optional[InformationSource]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM information_sources WHERE name = ?', (name,))
            row = cursor.fetchone()
            return self._row_to_source(row) if row else None

    def get_information_sources(self, statuses: Optional[List[str]] = None) -> List[InformationSource]:
        with self._lock:
            cursor = self.conn.cursor()
            if statuses:
                placeholders = ','.join(['?'] * len(statuses))
                cursor.execute(
                    f"SELECT * FROM information_sources WHERE status IN ({placeholders}) ORDER BY relevance_score DESC, id ASC",
                    tuple(statuses),
                )
            else:
                cursor.execute("SELECT * FROM information_sources ORDER BY status ASC, relevance_score DESC, id ASC")
            return [self._row_to_source(r) for r in cursor.fetchall()]

    def update_source_metrics(
        self,
        source_id: int,
        reliability_score: float,
        accuracy_rate: float,
        direction_accuracy: float,
        avg_price_error_pct: float,
        relevance_score: float,
        total_claims: int,
        verified_claims: int,
        within_margin_claims: int,
        last_claim_at: Optional[datetime],
    ):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                UPDATE information_sources
                SET reliability_score = ?,
                    accuracy_rate = ?,
                    direction_accuracy = ?,
                    avg_price_error_pct = ?,
                    relevance_score = ?,
                    total_claims = ?,
                    verified_claims = ?,
                    within_margin_claims = ?,
                    last_claim_at = ?,
                    last_evaluated_at = ?
                WHERE id = ?
            ''', (
                round(reliability_score, 4),
                round(accuracy_rate, 4),
                round(direction_accuracy, 4),
                round(avg_price_error_pct, 4),
                round(relevance_score, 4),
                total_claims,
                verified_claims,
                within_margin_claims,
                last_claim_at.isoformat(sep=' ') if last_claim_at else None,
                utc_now().isoformat(sep=' '),
                source_id,
            ))
            self.conn.commit()

    def set_source_status(self, source_id: int, status: str, replaced_by: Optional[str] = None):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE information_sources SET status = ?, replaced_by = ?, last_evaluated_at = ? WHERE id = ?',
                (status, replaced_by, utc_now().isoformat(sep=' '), source_id),
            )
            self.conn.commit()

    def touch_source_checked(self, source_id: int):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE information_sources SET last_checked_at = ? WHERE id = ?',
                (utc_now().isoformat(sep=' '), source_id),
            )
            self.conn.commit()

    def save_source_claim(self, claim: SourceClaim) -> Optional[int]:
        with self._lock:
            cursor = self.conn.cursor()
            try:
                cursor.execute('''
                    INSERT OR IGNORE INTO source_claims (
                        source_id, source_name, external_post_id, symbol,
                        claimed_direction, claimed_price, target_price,
                        ai_confidence, ai_quality_score, ai_summary, raw_text,
                        post_timestamp, exchange_price_at_post, exchange_price_after,
                        actual_change_pct, price_error_pct, within_margin,
                        direction_matched, verification_score, verified_at, verification_notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    claim.source_id,
                    claim.source_name,
                    claim.external_post_id,
                    claim.symbol.upper(),
                    claim.claimed_direction,
                    claim.claimed_price,
                    claim.target_price,
                    claim.ai_confidence,
                    claim.ai_quality_score,
                    claim.ai_summary,
                    claim.raw_text[:2000],
                    claim.post_timestamp.isoformat(sep=' '),
                    claim.exchange_price_at_post,
                    claim.exchange_price_after,
                    claim.actual_change_pct,
                    claim.price_error_pct,
                    None if claim.within_margin is None else (1 if claim.within_margin else 0),
                    None if claim.direction_matched is None else (1 if claim.direction_matched else 0),
                    claim.verification_score,
                    claim.verified_at.isoformat(sep=' ') if claim.verified_at else None,
                    claim.verification_notes,
                ))
                self.conn.commit()
                if cursor.rowcount == 0:
                    return None
                return cursor.lastrowid
            except sqlite3.Error as e:
                logger.error("Error saving source claim: %s", e)
                return None

    def update_source_claim_verification(self, claim: SourceClaim):
        if claim.id is None:
            return
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                UPDATE source_claims
                SET exchange_price_at_post = ?,
                    exchange_price_after = ?,
                    actual_change_pct = ?,
                    price_error_pct = ?,
                    within_margin = ?,
                    direction_matched = ?,
                    verification_score = ?,
                    verified_at = ?,
                    verification_notes = ?
                WHERE id = ?
            ''', (
                claim.exchange_price_at_post,
                claim.exchange_price_after,
                claim.actual_change_pct,
                claim.price_error_pct,
                None if claim.within_margin is None else (1 if claim.within_margin else 0),
                None if claim.direction_matched is None else (1 if claim.direction_matched else 0),
                claim.verification_score,
                claim.verified_at.isoformat(sep=' ') if claim.verified_at else None,
                claim.verification_notes,
                claim.id,
            ))
            self.conn.commit()

    def _row_to_claim(self, row: sqlite3.Row) -> SourceClaim:
        return SourceClaim(
            id=row['id'],
            source_id=row['source_id'],
            source_name=row['source_name'],
            external_post_id=row['external_post_id'],
            symbol=row['symbol'],
            claimed_direction=row['claimed_direction'],
            claimed_price=row['claimed_price'],
            target_price=row['target_price'],
            ai_confidence=float(row['ai_confidence'] or 0.5),
            ai_quality_score=float(row['ai_quality_score'] or 0.5),
            ai_summary=row['ai_summary'] or '',
            raw_text=row['raw_text'] or '',
            post_timestamp=parse_dt(row['post_timestamp']) or utc_now(),
            exchange_price_at_post=row['exchange_price_at_post'],
            exchange_price_after=row['exchange_price_after'],
            actual_change_pct=row['actual_change_pct'],
            price_error_pct=row['price_error_pct'],
            within_margin=None if row['within_margin'] is None else bool(row['within_margin']),
            direction_matched=None if row['direction_matched'] is None else bool(row['direction_matched']),
            verification_score=row['verification_score'],
            verified_at=parse_dt(row['verified_at']),
            verification_notes=row['verification_notes'] or '',
        )

    def get_unverified_claims(self, limit: int = 100) -> List[SourceClaim]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT sc.* FROM source_claims sc
                INNER JOIN information_sources src ON sc.source_id = src.id
                WHERE sc.verified_at IS NULL AND src.status IN ('active', 'candidate')
                ORDER BY sc.post_timestamp ASC
                LIMIT ?
            ''', (limit,))
            return [self._row_to_claim(r) for r in cursor.fetchall()]

    def get_claims_for_source(self, source_id: int, days: int = 30) -> List[SourceClaim]:
        with self._lock:
            cursor = self.conn.cursor()
            cutoff = (utc_now() - timedelta(days=days)).isoformat(sep=' ')
            cursor.execute('''
                SELECT * FROM source_claims
                WHERE source_id = ? AND post_timestamp >= ?
                ORDER BY post_timestamp DESC
            ''', (source_id, cutoff))
            return [self._row_to_claim(r) for r in cursor.fetchall()]

    def get_source_covered_symbols(self, source_id: int, days: int = 30) -> Set[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cutoff = (utc_now() - timedelta(days=days)).isoformat(sep=' ')
            cursor.execute(
                'SELECT DISTINCT symbol FROM source_claims WHERE source_id = ? AND post_timestamp >= ?',
                (source_id, cutoff),
            )
            return {r['symbol'] for r in cursor.fetchall()}

    def record_source_decision(self, decision: SourceDecision):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO source_decisions (
                    decision_type, new_source_name, old_source_name,
                    new_score, old_score, reason, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                decision.decision_type,
                decision.new_source_name,
                decision.old_source_name,
                decision.new_score,
                decision.old_score,
                decision.reason,
                decision.created_at.isoformat(sep=' '),
            ))
            self.conn.commit()

    def get_recent_source_decisions(self, limit: int = 15) -> List[SourceDecision]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('SELECT * FROM source_decisions ORDER BY created_at DESC LIMIT ?', (limit,))
            return [
                SourceDecision(
                    id=r['id'],
                    decision_type=r['decision_type'],
                    new_source_name=r['new_source_name'],
                    old_source_name=r['old_source_name'],
                    new_score=float(r['new_score'] or 0.0),
                    old_score=float(r['old_score']) if r['old_score'] is not None else None,
                    reason=r['reason'],
                    created_at=parse_dt(r['created_at']) or utc_now(),
                )
                for r in cursor.fetchall()
            ]


# ============================================================================
# BINANCE API (PRIMARY EXCHANGE SOURCE — Thread-safe & cached)
# ============================================================================

class BinanceAPI:
    _instance = None

    def __new__(cls, api_key: str = '', api_secret: str = ''):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.api_key = api_key or Config.BINANCE_API_KEY
            cls._instance.api_secret = api_secret or Config.BINANCE_API_SECRET
            cls._instance.base_url = "https://api.binance.com/api/v3"
            cls._instance.futures_base_url = "https://fapi.binance.com/fapi/v1"
            cls._instance._thread_local = threading.local()
            cls._instance._bulk_lock = threading.Lock()
            cls._instance._bulk_cache: Dict[str, Dict[str, Any]] = {}
            cls._instance._bulk_cache_ts: float = 0.0
            cls._instance._futures_only_symbols: Set[str] = set()
        return cls._instance

    def _get_session(self) -> requests.Session:
        sess = getattr(self._thread_local, 'session', None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            self._thread_local.session = sess
        return sess

    def _make_request(
        self,
        endpoint: str,
        params: Optional[Dict] = None,
        signed: bool = False,
        base_url: Optional[str] = None,
        quiet_400: bool = False,
    ) -> Any:
        url = f"{base_url or self.base_url}/{endpoint}"
        headers = {'X-MBX-APIKEY': self.api_key} if self.api_key else {}

        if signed and self.api_secret:
            params = dict(params or {})
            params['timestamp'] = int(time.time() * 1000)
            query_string = urlencode(params)
            signature = hmac.new(
                self.api_secret.encode('utf-8'),
                query_string.encode('utf-8'),
                hashlib.sha256,
            ).hexdigest()
            params['signature'] = signature

        try:
            response = self._get_session().get(
                url,
                headers=headers,
                params=params,
                timeout=Config.REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as e:
            status_code = e.response.status_code if e.response is not None else None
            if not (quiet_400 and status_code == 400):
                logger.error("Request error to %s: %s", url, str(e))
            return {'error': str(e), 'status_code': status_code}
        except Exception as e:
            logger.error("Request error to %s: %s", url, str(e))
            return {'error': str(e)}

    def _request_with_futures_fallback(self, symbol: str, endpoint: str, params: Dict[str, Any]) -> Any:
        """Queries Binance Spot first and automatically falls back to USD-M Futures for futures-only symbols."""
        sym = symbol.upper()
        with self._bulk_lock:
            prefer_futures = sym in self._futures_only_symbols

        if prefer_futures:
            fut = self._make_request(endpoint, params, base_url=self.futures_base_url)
            if not (isinstance(fut, dict) and 'error' in fut):
                return fut
            return self._make_request(endpoint, params)

        spot = self._make_request(endpoint, params, quiet_400=True)
        if not (isinstance(spot, dict) and 'error' in spot):
            return spot

        fut = self._make_request(endpoint, params, base_url=self.futures_base_url, quiet_400=True)
        if not (isinstance(fut, dict) and 'error' in fut):
            with self._bulk_lock:
                self._futures_only_symbols.add(sym)
            return fut

        logger.error("Request error to %s for %s on both Spot and Futures: %s", endpoint, sym, spot.get('error'))
        return spot

    @staticmethod
    def _parse_bulk_tickers(data: Any, market: str, skip_delivery: bool = False) -> Dict[str, Dict[str, Any]]:
        if not isinstance(data, list):
            return {}
        results: Dict[str, Dict[str, Any]] = {}
        for item in data:
            symbol = item.get('symbol')
            if not symbol or (skip_delivery and '_' in symbol):
                continue
            try:
                results[symbol] = {
                    'price': float(item.get('lastPrice', 0)),
                    'change': float(item.get('priceChangePercent', 0)),
                    'volume': float(item.get('volume', 0)),
                    'quote_volume': float(item.get('quoteVolume', 0)),
                    'high': float(item.get('highPrice', 0)),
                    'low': float(item.get('lowPrice', 0)),
                    'count': int(item.get('count', 0)),
                    'market': market,
                }
            except (TypeError, ValueError):
                continue
        return results

    def get_ticker_price(self, symbol: str) -> Dict:
        return self._request_with_futures_fallback(symbol, 'ticker/price', {'symbol': symbol.upper()})

    def get_klines(
        self,
        symbol: str,
        interval: str = '1h',
        limit: int = 100,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
    ) -> Any:
        params: Dict[str, Any] = {
            'symbol': symbol.upper(),
            'interval': interval,
            'limit': limit,
        }
        if start_time is not None:
            params['startTime'] = int(start_time)
        if end_time is not None:
            params['endTime'] = int(end_time)
        return self._request_with_futures_fallback(symbol, 'klines', params)

    def get_24hr_ticker(self, symbol: str) -> Dict:
        return self._request_with_futures_fallback(symbol, 'ticker/24hr', {'symbol': symbol.upper()})

    def get_all_24hr_tickers(self, force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
        now_ts = time.time()
        with self._bulk_lock:
            if (
                not force_refresh
                and self._bulk_cache
                and (now_ts - self._bulk_cache_ts) < Config.TICKER_BULK_CACHE_SECONDS
            ):
                return dict(self._bulk_cache)

        spot_data = self._make_request('ticker/24hr')
        spot_results = self._parse_bulk_tickers(spot_data, market='spot')

        futures_data = self._make_request('ticker/24hr', base_url=self.futures_base_url)
        futures_results = self._parse_bulk_tickers(futures_data, market='futures', skip_delivery=True)

        merged: Dict[str, Dict[str, Any]] = dict(spot_results)
        futures_only: Set[str] = set()
        for sym, f_ticker in futures_results.items():
            if f_ticker['price'] <= 0 or f_ticker['count'] <= 0:
                continue
            s_ticker = spot_results.get(sym)
            if not s_ticker or s_ticker['price'] <= 0 or s_ticker['count'] <= 0:
                merged[sym] = f_ticker
                futures_only.add(sym)

        if merged:
            with self._bulk_lock:
                self._bulk_cache = merged
                self._bulk_cache_ts = time.time()
                if spot_results and futures_results:
                    self._futures_only_symbols = futures_only
        return dict(merged)

    def get_exchange_info(self) -> Dict[str, Any]:
        return self._make_request('exchangeInfo')

    def get_futures_exchange_info(self) -> Dict[str, Any]:
        return self._make_request('exchangeInfo', base_url=self.futures_base_url)

    def get_order_book(self, symbol: str, limit: int = 20) -> Dict[str, Any]:
        return self._request_with_futures_fallback(symbol, 'depth', {'symbol': symbol.upper(), 'limit': limit})

    def get_first_listing_kline(self, symbol: str) -> Optional[Tuple[datetime, float]]:
        klines = self.get_klines(symbol, interval='1d', limit=1, start_time=0)
        if isinstance(klines, list) and len(klines) > 0:
            first = klines[0]
            open_time_ms = int(first[0])
            open_price = float(first[1])
            first_dt = datetime.fromtimestamp(open_time_ms / 1000.0, tz=timezone.utc).replace(tzinfo=None)
            return first_dt, open_price
        return None

    def get_price_window_from_timestamp(
        self,
        symbol: str,
        start_dt: datetime,
        horizon_hours: int,
    ) -> Optional[Dict[str, float]]:
        start_ms = int(start_dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
        end_dt = min(utc_now(), start_dt + timedelta(hours=horizon_hours))
        end_ms = int(end_dt.replace(tzinfo=timezone.utc).timestamp() * 1000)

        klines = self.get_klines(
            symbol,
            interval='15m',
            limit=max(4, min(100, horizon_hours * 4 + 4)),
            start_time=start_ms,
            end_time=end_ms if end_ms > start_ms else None,
        )
        if isinstance(klines, dict) and 'error' in klines:
            return None
        if not klines:
            ticker = self.get_ticker_price(symbol)
            if isinstance(ticker, dict) and 'price' in ticker:
                p = float(ticker['price'])
                return {'price_at_post': p, 'price_after': p, 'window_high': p, 'window_low': p}
            return None

        return {
            'price_at_post': float(klines[0][1]),
            'price_after': float(klines[-1][4]),
            'window_high': max(float(k[2]) for k in klines),
            'window_low': min(float(k[3]) for k in klines),
        }

    def get_multiple_prices(self, symbols: List[str]) -> Dict[str, float]:
        all_tickers = self.get_all_24hr_tickers()
        if all_tickers:
            return {s: all_tickers[s]['price'] for s in symbols if s in all_tickers}
        results = {}
        for symbol in symbols:
            data = self.get_ticker_price(symbol)
            if isinstance(data, dict) and 'price' in data:
                results[symbol] = float(data['price'])
        return results

    def get_multiple_24hr_stats(self, symbols: List[str]) -> Dict[str, Dict[str, float]]:
        all_tickers = self.get_all_24hr_tickers()
        if all_tickers:
            return {s: all_tickers[s] for s in symbols if s in all_tickers}
        results = {}
        for symbol in symbols:
            data = self.get_24hr_ticker(symbol)
            if isinstance(data, dict) and 'error' not in data:
                results[symbol] = {
                    'price': float(data.get('lastPrice', 0)),
                    'change': float(data.get('priceChangePercent', 0)),
                    'volume': float(data.get('volume', 0)),
                    'quote_volume': float(data.get('quoteVolume', 0)),
                    'high': float(data.get('highPrice', 0)),
                    'low': float(data.get('lowPrice', 0)),
                    'count': int(data.get('count', 0)),
                }
        return results


# ============================================================================
# PUBLIC TELEGRAM CHANNEL PARSER
# ============================================================================

class _SimpleHTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]):
        if tag in ('br', 'p', 'div'):
            self.parts.append('\n')

    def handle_data(self, data: str):
        self.parts.append(data)

    def get_text(self) -> str:
        return re.sub(r'\n{3,}', '\n\n', ''.join(self.parts)).strip()


class TelegramChannelParser:
    MESSAGE_BLOCK_RE = re.compile(r'data-post="([^"]+)"(.*?)(?=data-post="|$)', re.DOTALL)
    TEXT_DIV_RE = re.compile(
        r'<div[^>]*class="[^"]*tgme_widget_message_text[^"]*"[^>]*>(.*?)</div>',
        re.DOTALL,
    )
    TIME_RE = re.compile(r'<time[^>]*datetime="([^"]+)"', re.DOTALL)

    async def fetch_channel_posts(self, source_url: str, limit: int = 20) -> List[Dict[str, Any]]:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        try:
            timeout = aiohttp.ClientTimeout(total=Config.REQUEST_TIMEOUT)
            async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
                async with session.get(source_url) as resp:
                    if resp.status != 200:
                        logger.warning("Failed to fetch source %s (HTTP %s)", source_url, resp.status)
                        return []
                    raw_html = await resp.text()
        except Exception as e:
            logger.error("Error fetching Telegram channel %s: %s", source_url, e)
            return []
        return self.parse_html_posts(raw_html, limit=limit)

    def parse_html_posts(self, raw_html: str, limit: int = 20) -> List[Dict[str, Any]]:
        posts: List[Dict[str, Any]] = []
        for match in self.MESSAGE_BLOCK_RE.finditer(raw_html):
            post_id = match.group(1)
            block = match.group(2)
            text_match = self.TEXT_DIV_RE.search(block)
            if not text_match:
                continue

            extractor = _SimpleHTMLTextExtractor()
            extractor.feed(html.unescape(text_match.group(1)))
            clean_text = extractor.get_text()
            if not clean_text or len(clean_text) < 8:
                continue

            time_match = self.TIME_RE.search(block)
            post_dt = parse_dt(time_match.group(1)) if time_match else utc_now()
            posts.append({
                'post_id': post_id,
                'text': clean_text,
                'timestamp': post_dt or utc_now(),
            })
        return posts[-limit:]


# ============================================================================
# AI INFORMATION SOURCE ANALYZER & BINANCE PRIMARY-SOURCE VERIFIER
# ============================================================================

class AISourceAnalyzer:
    BUY_KEYWORDS = {
        'buy', 'long', 'bull', 'bullish', 'pump', 'breakout', 'accumulate', 'upside', 'moon',
        'лонг', 'покуп', 'брать', 'бычий', 'рост', 'пробой вверх', 'выход вверх', 'набираем', 'вверх',
        'купівл', 'купув', 'бичач', 'зростан', 'пробій вгору', 'вгору',
        'comprar', 'alcista', 'kaufen', 'bullisch', 'acheter', 'haussier',
    }
    SELL_KEYWORDS = {
        'sell', 'short', 'bear', 'bearish', 'dump', 'breakdown', 'crash', 'downside', 'drop',
        'шорт', 'продаж', 'продав', 'медвеж', 'паден', 'слив', 'пробой вниз', 'вниз', 'коррекц',
        'ведмеж', 'падін', 'злив', 'пробій вниз', 'корекц',
        'vender', 'bajista', 'verkaufen', 'bärisch', 'vendre', 'baissier',
    }
    HOLD_KEYWORDS = {
        'hold', 'neutral', 'sideways', 'wait', 'flat',
        'боковик', 'флэт', 'флет', 'нейтральн', 'ждать', 'чекати', 'утриман',
    }

    ENTRY_PRICE_PATTERNS = [
        re.compile(
            r'(?:entry|enter|price|at|now|вход|вхід|цена|ціна|по|текущ\w*|поточн\w*|precio|preis|prix)\s*[:=@]?\s*\$?\s*(\d+(?:[.,]\d+)?)',
            re.I,
        ),
        re.compile(r'\$\s*(\d+(?:[.,]\d+)?)'),
    ]
    TARGET_PRICE_PATTERNS = [
        re.compile(
            r'(?:tp\d?|target|take\s*profit|цель|ціль|тейк|таргет|objetivo|ziel|objectif|hedef)\s*[:=@]?\s*\$?\s*(\d+(?:[.,]\d+)?)',
            re.I,
        ),
    ]

    def __init__(self, binance_api: BinanceAPI, database: Database):
        self.binance_api = binance_api
        self.database = database

    def _active_provider(self) -> str:
        if Config.AI_PROVIDER == 'gemini' and Config.GEMINI_API_KEY:
            return 'gemini'
        if Config.AI_PROVIDER == 'openai' and Config.OPENAI_API_KEY:
            return 'openai'
        if Config.AI_PROVIDER == 'auto':
            if Config.GEMINI_API_KEY:
                return 'gemini'
            if Config.OPENAI_API_KEY:
                return 'openai'
        return 'heuristic'

    def _build_symbol_lookup(self) -> Dict[str, str]:
        lookup: Dict[str, str] = {}
        for coin in self.database.get_all_tracked_coins():
            lookup[coin.symbol.upper()] = coin.symbol.upper()
            lookup[coin.base_asset.upper()] = coin.symbol.upper()
        for sym in self.database.get_known_exchange_symbols():
            if sym.endswith('USDT'):
                base = sym[:-4]
                if len(base) >= 2:
                    lookup.setdefault(base, sym)
                    lookup.setdefault(sym, sym)
        return lookup

    def extract_symbols_from_text(self, text: str) -> List[str]:
        lookup = self._build_symbol_lookup()
        found: List[str] = []
        seen: Set[str] = set()

        explicit_patterns = [
            re.compile(r'\b([A-Z0-9]{2,12})[/\-_]USDT\b'),
            re.compile(r'\b([A-Z0-9]{2,12}USDT)\b'),
            re.compile(r'[\$#]([A-Za-z0-9]{2,12})\b'),
        ]
        upper_text = text.upper()
        for pat in explicit_patterns:
            for match in pat.finditer(upper_text):
                token = match.group(1).upper()
                sym = lookup.get(token)
                if sym and sym not in seen:
                    seen.add(sym)
                    found.append(sym)

        if not found:
            words = set(re.findall(r'\b([A-Z]{3,10})\b', upper_text))
            for w in words:
                if w in ('BUY', 'SELL', 'LONG', 'SHORT', 'HOLD', 'USDT', 'USD', 'API', 'RSI', 'MACD'):
                    continue
                sym = lookup.get(w)
                if sym and sym not in seen:
                    seen.add(sym)
                    found.append(sym)
        return found[:5]

    async def analyze_post(
        self,
        source: InformationSource,
        post_id: str,
        text: str,
        post_timestamp: datetime,
        summary_lang: str = DEFAULT_LANGUAGE,
    ) -> List[SourceClaim]:
        provider = self._active_provider()
        candidate_symbols = self.extract_symbols_from_text(text)

        exchange_snapshot: Dict[str, Dict[str, float]] = {}
        if candidate_symbols:
            exchange_snapshot = await asyncio.to_thread(
                self.binance_api.get_multiple_24hr_stats, candidate_symbols
            )

        extracted: List[Dict[str, Any]] = []
        if provider in ('gemini', 'openai') and (candidate_symbols or len(text) >= 20):
            extracted = await self._extract_with_llm(provider, text, post_timestamp, exchange_snapshot, summary_lang)

        if not extracted:
            extracted = self._extract_with_heuristic_ai(text, candidate_symbols, exchange_snapshot)

        claims: List[SourceClaim] = []
        for item in extracted:
            sym = str(item.get('symbol', '')).upper()
            if not sym:
                continue
            if not sym.endswith('USDT'):
                sym = f"{sym}USDT"

            direction = str(item.get('direction', 'HOLD')).upper()
            if direction not in ('BUY', 'SELL', 'HOLD'):
                direction = 'HOLD'

            claimed_price = self._safe_float(item.get('claimed_price'))
            target_price = self._safe_float(item.get('target_price'))
            confidence = max(0.1, min(1.0, float(item.get('confidence', 0.6))))
            quality = max(0.0, min(1.0, float(item.get('ai_quality_score', 0.6))))
            summary = str(item.get('summary', '')).strip() or f"{direction} {sym}"

            claims.append(SourceClaim(
                id=None,
                source_id=source.id,
                source_name=source.name,
                external_post_id=post_id,
                symbol=sym,
                claimed_direction=direction,
                claimed_price=claimed_price,
                target_price=target_price,
                ai_confidence=confidence,
                ai_quality_score=quality,
                ai_summary=summary[:300],
                raw_text=text[:2000],
                post_timestamp=post_timestamp,
            ))
        return claims

    @staticmethod
    def _safe_float(val: Any) -> Optional[float]:
        if val is None or val == '':
            return None
        try:
            f = float(str(val).replace(',', '.').strip())
            return f if math.isfinite(f) and f > 0 else None
        except (TypeError, ValueError):
            return None

    def _extract_with_heuristic_ai(
        self,
        text: str,
        symbols: List[str],
        exchange_snapshot: Dict[str, Dict[str, float]],
    ) -> List[Dict[str, Any]]:
        if not symbols:
            return []

        lower = text.lower()
        buy_hits = sum(1 for kw in self.BUY_KEYWORDS if kw in lower)
        sell_hits = sum(1 for kw in self.SELL_KEYWORDS if kw in lower)
        hold_hits = sum(1 for kw in self.HOLD_KEYWORDS if kw in lower)

        if buy_hits == 0 and sell_hits == 0 and hold_hits == 0:
            return []

        if buy_hits > sell_hits:
            direction = 'BUY'
            sentiment_strength = min(1.0, 0.55 + 0.12 * (buy_hits - sell_hits))
        elif sell_hits > buy_hits:
            direction = 'SELL'
            sentiment_strength = min(1.0, 0.55 + 0.12 * (sell_hits - buy_hits))
        else:
            direction = 'HOLD'
            sentiment_strength = 0.5

        results = []
        for sym in symbols:
            ref_price = exchange_snapshot.get(sym, {}).get('price')
            claimed_price = self._extract_realistic_price(text, self.ENTRY_PRICE_PATTERNS, ref_price)
            target_price = self._extract_realistic_price(text, self.TARGET_PRICE_PATTERNS, ref_price)

            quality = 0.5
            if claimed_price is not None:
                quality += 0.15
            if target_price is not None:
                quality += 0.15
            if len(text) >= 60:
                quality += 0.10
            if any(w in lower for w in ('stop', 'sl', 'стоп', 'rsi', 'support', 'уровн', 'рівн', 'объем', 'обсяг', 'volume')):
                quality += 0.10

            summary_parts = [f"{direction} {sym}"]
            if claimed_price is not None:
                summary_parts.append(f"@ ${claimed_price:g}")
            if target_price is not None:
                summary_parts.append(f"TP ${target_price:g}")

            results.append({
                'symbol': sym,
                'direction': direction,
                'claimed_price': claimed_price,
                'target_price': target_price,
                'confidence': round(sentiment_strength, 2),
                'ai_quality_score': round(min(1.0, quality), 2),
                'summary': ' '.join(summary_parts),
            })
        return results

    def _extract_realistic_price(
        self,
        text: str,
        patterns: List[re.Pattern],
        reference_price: Optional[float],
    ) -> Optional[float]:
        for pat in patterns:
            for match in pat.finditer(text):
                val = self._safe_float(match.group(1))
                if val is None:
                    continue
                if reference_price and reference_price > 0:
                    ratio = val / reference_price
                    if 0.2 <= ratio <= 5.0:
                        return val
                else:
                    return val
        return None

    async def _extract_with_llm(
        self,
        provider: str,
        text: str,
        post_timestamp: datetime,
        exchange_snapshot: Dict[str, Dict[str, float]],
        summary_lang: str = DEFAULT_LANGUAGE,
    ) -> List[Dict[str, Any]]:
        lang_label = get_language_label(summary_lang)
        prompt = (
            "You are a quantitative crypto verification AI. Extract structured trading claims from the Telegram post "
            "and compare them against the primary Binance exchange snapshot provided.\n"
            f"Post timestamp (UTC): {post_timestamp.isoformat()}\n"
            f"Binance Primary Exchange Snapshot (JSON): {json.dumps(exchange_snapshot, ensure_ascii=False)}\n"
            f"Telegram Post:\n{text[:1500]}\n\n"
            "Return ONLY valid JSON with key 'claims': a list of objects, each with fields:\n"
            "- symbol (e.g. 'BTCUSDT')\n"
            "- direction ('BUY', 'SELL', or 'HOLD')\n"
            "- claimed_price (number or null)\n"
            "- target_price (number or null)\n"
            "- confidence (0.0 to 1.0)\n"
            "- ai_quality_score (0.0 to 1.0, lower if hype/clickbait/contradicts exchange reality)\n"
            f"- summary (concise summary <= 150 chars in {lang_label} comparing claim to Binance).\n"
            "If the post contains no actionable crypto claims, return {\"claims\": []}."
        )

        try:
            timeout = aiohttp.ClientTimeout(total=Config.REQUEST_TIMEOUT)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                if provider == 'gemini':
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{Config.GEMINI_MODEL}:generateContent?key={Config.GEMINI_API_KEY}"
                    )
                    payload = {
                        'contents': [{'parts': [{'text': prompt}]}],
                        'generationConfig': {'temperature': 0.1, 'responseMimeType': 'application/json'},
                    }
                    async with session.post(url, json=payload) as resp:
                        if resp.status != 200:
                            logger.warning("Gemini API returned HTTP %s", resp.status)
                            return []
                        data = await resp.json()
                        raw_content = data['candidates'][0]['content']['parts'][0]['text']
                else:
                    url = f"{Config.OPENAI_BASE_URL}/chat/completions"
                    headers = {
                        'Authorization': f"Bearer {Config.OPENAI_API_KEY}",
                        'Content-Type': 'application/json',
                    }
                    payload = {
                        'model': Config.OPENAI_MODEL,
                        'temperature': 0.1,
                        'response_format': {'type': 'json_object'},
                        'messages': [{'role': 'user', 'content': prompt}],
                    }
                    async with session.post(url, headers=headers, json=payload) as resp:
                        if resp.status != 200:
                            logger.warning("OpenAI API returned HTTP %s", resp.status)
                            return []
                        data = await resp.json()
                        raw_content = data['choices'][0]['message']['content']

            parsed = json.loads(raw_content)
            claims = parsed.get('claims', [])
            return claims if isinstance(claims, list) else []
        except Exception as e:
            logger.warning("LLM extraction failed (%s), falling back to built-in AI: %s", provider, e)
            return []

    def verify_claim_against_exchange(
        self,
        claim: SourceClaim,
        now: Optional[datetime] = None,
    ) -> bool:
        """
        Verifies a source claim against Binance (primary source) using internal margins:
        - Config._SOURCE_PRICE_ERROR_MARGIN_PCT
        - Config._SOURCE_TARGET_ERROR_MARGIN_PCT
        - Config._SOURCE_DIRECTION_TOLERANCE_PCT
        Stores structured JSON notes so they render in any user's chosen language.
        """
        current_time = now or utc_now()
        elapsed_minutes = (current_time - claim.post_timestamp).total_seconds() / 60.0

        window = self.binance_api.get_price_window_from_timestamp(
            claim.symbol,
            claim.post_timestamp,
            Config._SOURCE_EVALUATION_HORIZON_HOURS,
        )
        if not window or window['price_at_post'] <= 0:
            return False

        p0 = window['price_at_post']
        p1 = window['price_after']
        w_high = window['window_high']
        w_low = window['window_low']
        actual_change_pct = ((p1 - p0) / p0) * 100.0

        price_error_pct = 0.0
        price_ok = True
        notes_payload: Dict[str, Any] = {'actual_change_pct': round(actual_change_pct, 2)}

        if claim.claimed_price is not None and claim.claimed_price > 0:
            price_error_pct = abs(claim.claimed_price - p0) / p0 * 100.0
            price_ok = price_error_pct <= Config._SOURCE_PRICE_ERROR_MARGIN_PCT
            notes_payload['claimed_price'] = claim.claimed_price
            notes_payload['exchange_price'] = p0
            notes_payload['price_error_pct'] = round(price_error_pct, 2)

        if elapsed_minutes < 15.0 and price_ok:
            return False

        tol = Config._SOURCE_DIRECTION_TOLERANCE_PCT
        target_margin = Config._SOURCE_TARGET_ERROR_MARGIN_PCT
        target_ok = True
        direction_matched = False

        if claim.claimed_direction == 'BUY':
            favorable_move = ((w_high - p0) / p0) * 100.0
            direction_matched = (
                actual_change_pct >= -tol and (actual_change_pct > 0 or favorable_move >= tol)
            )
            if claim.target_price and claim.target_price > p0:
                target_shortfall_pct = max(0.0, ((claim.target_price - w_high) / claim.target_price) * 100.0)
                target_ok = target_shortfall_pct <= target_margin
                notes_payload['target_dir'] = 'BUY'
                notes_payload['target_price'] = claim.target_price
                notes_payload['window_high'] = w_high
        elif claim.claimed_direction == 'SELL':
            favorable_move = ((p0 - w_low) / p0) * 100.0
            direction_matched = (
                actual_change_pct <= tol and (actual_change_pct < 0 or favorable_move >= tol)
            )
            if claim.target_price and claim.target_price < p0:
                target_shortfall_pct = max(0.0, ((w_low - claim.target_price) / claim.target_price) * 100.0)
                target_ok = target_shortfall_pct <= target_margin
                notes_payload['target_dir'] = 'SELL'
                notes_payload['target_price'] = claim.target_price
                notes_payload['window_low'] = w_low
        else:
            direction_matched = abs(actual_change_pct) <= Config._SOURCE_PRICE_ERROR_MARGIN_PCT

        within_margin = bool(price_ok and direction_matched and target_ok)

        price_score = max(0.0, 1.0 - (price_error_pct / (Config._SOURCE_PRICE_ERROR_MARGIN_PCT * 2.0)))
        dir_score = 1.0 if direction_matched else 0.0
        tgt_score = 1.0 if target_ok else 0.25
        exchange_score = 0.45 * dir_score + 0.35 * price_score + 0.20 * tgt_score
        verification_score = round(0.80 * exchange_score + 0.20 * claim.ai_quality_score, 4)

        claim.exchange_price_at_post = p0
        claim.exchange_price_after = p1
        claim.actual_change_pct = round(actual_change_pct, 4)
        claim.price_error_pct = round(price_error_pct, 4)
        claim.within_margin = within_margin
        claim.direction_matched = direction_matched
        claim.verification_score = verification_score
        claim.verified_at = current_time
        claim.verification_notes = json.dumps(notes_payload, ensure_ascii=False)

        self.database.update_source_claim_verification(claim)
        return True


# ============================================================================
# SOURCE RELEVANCE & REPLACEMENT ENGINE
# ============================================================================

class SourceRelevanceManager:
    def __init__(
        self,
        database: Database,
        binance_api: BinanceAPI,
        parser: Optional[TelegramChannelParser] = None,
        analyzer: Optional[AISourceAnalyzer] = None,
    ):
        self.database = database
        self.binance_api = binance_api
        self.parser = parser or TelegramChannelParser()
        self.analyzer = analyzer or AISourceAnalyzer(binance_api, database)

    async def ingest_source_posts(self, source: InformationSource, limit: int = 20) -> int:
        posts = await self.parser.fetch_channel_posts(source.url, limit=limit)
        self.database.touch_source_checked(source.id)
        added = 0
        for post in posts:
            claims = await self.analyzer.analyze_post(
                source=source,
                post_id=post['post_id'],
                text=post['text'],
                post_timestamp=post['timestamp'],
            )
            for claim in claims:
                claim_id = self.database.save_source_claim(claim)
                if claim_id is not None:
                    added += 1
                    if source.status == 'active':
                        self.database.save_trader_signal(TraderSignal(
                            channel=source.name,
                            symbol=claim.symbol,
                            signal_type=claim.claimed_direction,
                            confidence=claim.ai_confidence,
                            message=claim.ai_summary or claim.raw_text[:200],
                            timestamp=claim.post_timestamp,
                            price_at_signal=claim.claimed_price or 0.0,
                        ))
        return added

    async def ingest_manual_post(
        self,
        source_name: str,
        text: str,
        post_timestamp: Optional[datetime] = None,
        summary_lang: str = DEFAULT_LANGUAGE,
    ) -> Tuple[InformationSource, List[SourceClaim]]:
        normalized = normalize_telegram_source(source_name)
        if normalized:
            name, url = normalized
        else:
            name = source_name.strip()
            url = f"manual://{name}"

        source = self.database.add_information_source(name, 'telegram_channel', url, status='candidate')
        ts = post_timestamp or utc_now()
        post_id = f"manual_{int(ts.timestamp())}_{hashlib.md5(text.encode('utf-8')).hexdigest()[:8]}"

        claims = await self.analyzer.analyze_post(source, post_id, text, ts, summary_lang=summary_lang)
        saved_claims: List[SourceClaim] = []
        for claim in claims:
            cid = self.database.save_source_claim(claim)
            if cid is not None:
                claim.id = cid
                await asyncio.to_thread(self.analyzer.verify_claim_against_exchange, claim)
                saved_claims.append(claim)
        return source, saved_claims

    def verify_pending_claims(self, now: Optional[datetime] = None) -> int:
        pending = self.database.get_unverified_claims(limit=150)
        verified_count = 0
        for claim in pending:
            if self.analyzer.verify_claim_against_exchange(claim, now=now):
                verified_count += 1
        return verified_count

    def recalculate_source_metrics(self, source: InformationSource, now: Optional[datetime] = None) -> InformationSource:
        current = now or utc_now()
        claims = self.database.get_claims_for_source(source.id, days=30)
        total_claims = len(claims)
        verified = [c for c in claims if c.verified_at is not None]
        verified_count = len(verified)

        if verified_count == 0:
            self.database.update_source_metrics(
                source_id=source.id,
                reliability_score=0.0,
                accuracy_rate=0.0,
                direction_accuracy=0.0,
                avg_price_error_pct=0.0,
                relevance_score=0.0,
                total_claims=total_claims,
                verified_claims=0,
                within_margin_claims=0,
                last_claim_at=claims[0].post_timestamp if claims else None,
            )
            return self.database.get_information_source_by_name(source.name) or source

        within_margin_count = sum(1 for c in verified if c.within_margin)
        direction_matched_count = sum(1 for c in verified if c.direction_matched)

        accuracy_rate = within_margin_count / verified_count
        direction_accuracy = direction_matched_count / verified_count

        priced_errors = [c.price_error_pct for c in verified if c.claimed_price is not None and c.price_error_pct is not None]
        avg_price_error = float(np.mean(priced_errors)) if priced_errors else 0.0
        precision_score = max(0.0, 1.0 - (avg_price_error / (Config._SOURCE_PRICE_ERROR_MARGIN_PCT * 2.0)))

        avg_verification = float(np.mean([c.verification_score or 0.0 for c in verified]))
        last_claim_dt = max(c.post_timestamp for c in verified)
        age_days = max(0.0, (current - last_claim_dt).total_seconds() / 86400.0)
        freshness_score = math.exp(-age_days / Config._SOURCE_STALE_DAYS)

        reliability_score = 0.50 * accuracy_rate + 0.30 * direction_accuracy + 0.20 * precision_score
        relevance_score = (
            0.40 * accuracy_rate
            + 0.25 * avg_verification
            + 0.20 * precision_score
            + 0.15 * freshness_score
        )

        self.database.update_source_metrics(
            source_id=source.id,
            reliability_score=reliability_score,
            accuracy_rate=accuracy_rate,
            direction_accuracy=direction_accuracy,
            avg_price_error_pct=avg_price_error,
            relevance_score=relevance_score,
            total_claims=total_claims,
            verified_claims=verified_count,
            within_margin_claims=within_margin_count,
            last_claim_at=last_claim_dt,
        )
        return self.database.get_information_source_by_name(source.name) or source

    @staticmethod
    def _encode_reason(code: str, **kwargs: Any) -> str:
        payload = {'code': code}
        payload.update(kwargs)
        return json.dumps(payload, ensure_ascii=False)

    def evaluate_and_reconcile_sources(self, now: Optional[datetime] = None) -> List[SourceDecision]:
        """
        Compares new candidate sources against older active sources and decides:
        REPLACED / PROMOTED / KEPT_OLD / DEACTIVATED.
        Stores structured JSON reasons so they localize into any user's chosen language.
        """
        current = now or utc_now()
        self.verify_pending_claims(now=current)

        all_live = self.database.get_information_sources(statuses=['active', 'candidate'])
        refreshed = [self.recalculate_source_metrics(s, now=current) for s in all_live]

        active_sources = [s for s in refreshed if s.status == 'active']
        candidates = sorted(
            [
                s for s in refreshed
                if s.status == 'candidate' and s.verified_claims >= Config._SOURCE_MIN_VERIFIED_CLAIMS
            ],
            key=lambda s: s.relevance_score,
            reverse=True,
        )

        decisions: List[SourceDecision] = []

        for candidate in candidates:
            if candidate.relevance_score < Config._SOURCE_MIN_ACCEPTABLE_SCORE:
                self.database.set_source_status(candidate.id, 'archived')
                decision = SourceDecision(
                    id=None,
                    decision_type='KEPT_OLD',
                    new_source_name=candidate.name,
                    old_source_name=active_sources[0].name if active_sources else None,
                    new_score=candidate.relevance_score,
                    old_score=active_sources[0].relevance_score if active_sources else None,
                    reason=self._encode_reason(
                        'kept_low',
                        new_name=candidate.name,
                        new_score=candidate.relevance_score,
                        acc=candidate.accuracy_rate * 100.0,
                    ),
                    created_at=current,
                )
                self.database.record_source_decision(decision)
                decisions.append(decision)
                continue

            cand_symbols = self.database.get_source_covered_symbols(candidate.id)
            overlapping_old: List[InformationSource] = []
            for old_src in active_sources:
                old_symbols = self.database.get_source_covered_symbols(old_src.id)
                if cand_symbols & old_symbols:
                    overlapping_old.append(old_src)

            comparison_pool = overlapping_old if overlapping_old else active_sources
            weakest_old = min(comparison_pool, key=lambda s: s.relevance_score) if comparison_pool else None

            should_replace = False
            if weakest_old is not None:
                old_last_activity = weakest_old.last_claim_at or weakest_old.added_at or current
                old_is_stale = (current - old_last_activity).total_seconds() / 86400.0 >= Config._SOURCE_STALE_DAYS
                old_below_floor = (
                    weakest_old.verified_claims >= Config._SOURCE_MIN_VERIFIED_CLAIMS
                    and weakest_old.relevance_score < Config._SOURCE_MIN_ACCEPTABLE_SCORE
                )
                outperforms_by_margin = (
                    candidate.relevance_score >= weakest_old.relevance_score + Config._SOURCE_REPLACEMENT_MARGIN
                )
                at_capacity = len(active_sources) >= Config._MAX_ACTIVE_SOURCES

                if old_below_floor or old_is_stale:
                    should_replace = True
                elif overlapping_old and outperforms_by_margin:
                    should_replace = True
                elif at_capacity and outperforms_by_margin:
                    should_replace = True

            if should_replace and weakest_old is not None:
                self.database.set_source_status(weakest_old.id, 'archived', replaced_by=candidate.name)
                self.database.set_source_status(candidate.id, 'active')
                active_sources = [s for s in active_sources if s.id != weakest_old.id]
                candidate.status = 'active'
                active_sources.append(candidate)
                self._sync_source_signals_to_trader_table(candidate)

                decision = SourceDecision(
                    id=None,
                    decision_type='REPLACED',
                    new_source_name=candidate.name,
                    old_source_name=weakest_old.name,
                    new_score=candidate.relevance_score,
                    old_score=weakest_old.relevance_score,
                    reason=self._encode_reason(
                        'replaced',
                        new_name=candidate.name,
                        old_name=weakest_old.name,
                        new_score=candidate.relevance_score,
                        old_score=weakest_old.relevance_score,
                        acc=candidate.accuracy_rate * 100.0,
                    ),
                    created_at=current,
                )
                self.database.record_source_decision(decision)
                decisions.append(decision)
            elif len(active_sources) < Config._MAX_ACTIVE_SOURCES:
                self.database.set_source_status(candidate.id, 'active')
                candidate.status = 'active'
                active_sources.append(candidate)
                self._sync_source_signals_to_trader_table(candidate)

                decision = SourceDecision(
                    id=None,
                    decision_type='PROMOTED',
                    new_source_name=candidate.name,
                    old_source_name=weakest_old.name if weakest_old else None,
                    new_score=candidate.relevance_score,
                    old_score=weakest_old.relevance_score if weakest_old else None,
                    reason=self._encode_reason(
                        'promoted',
                        new_name=candidate.name,
                        new_score=candidate.relevance_score,
                    ),
                    created_at=current,
                )
                self.database.record_source_decision(decision)
                decisions.append(decision)
            else:
                self.database.set_source_status(candidate.id, 'archived')
                decision = SourceDecision(
                    id=None,
                    decision_type='KEPT_OLD',
                    new_source_name=candidate.name,
                    old_source_name=weakest_old.name if weakest_old else None,
                    new_score=candidate.relevance_score,
                    old_score=weakest_old.relevance_score if weakest_old else None,
                    reason=self._encode_reason(
                        'kept_margin',
                        new_name=candidate.name,
                        old_name=weakest_old.name if weakest_old else None,
                        new_score=candidate.relevance_score,
                        old_score=weakest_old.relevance_score if weakest_old else 0.0,
                    ),
                    created_at=current,
                )
                self.database.record_source_decision(decision)
                decisions.append(decision)

        for old_src in list(active_sources):
            if (
                old_src.verified_claims >= Config._SOURCE_MIN_VERIFIED_CLAIMS
                and old_src.relevance_score < Config._SOURCE_MIN_ACCEPTABLE_SCORE
            ):
                self.database.set_source_status(old_src.id, 'archived')
                decision = SourceDecision(
                    id=None,
                    decision_type='DEACTIVATED',
                    new_source_name=old_src.name,
                    old_source_name=old_src.name,
                    new_score=old_src.relevance_score,
                    old_score=old_src.relevance_score,
                    reason=self._encode_reason(
                        'deactivated',
                        old_name=old_src.name,
                        old_score=old_src.relevance_score,
                    ),
                    created_at=current,
                )
                self.database.record_source_decision(decision)
                decisions.append(decision)

        return decisions

    def _sync_source_signals_to_trader_table(self, source: InformationSource):
        claims = self.database.get_claims_for_source(source.id, days=2)
        for c in claims[:15]:
            self.database.save_trader_signal(TraderSignal(
                channel=source.name,
                symbol=c.symbol,
                signal_type=c.claimed_direction,
                confidence=c.ai_confidence,
                message=c.ai_summary or c.raw_text[:200],
                timestamp=c.post_timestamp,
                price_at_signal=c.exchange_price_at_post or c.claimed_price or 0.0,
            ))

    async def run_full_source_cycle(self) -> Dict[str, Any]:
        sources = self.database.get_information_sources(statuses=['active', 'candidate'])
        total_new_claims = 0
        for src in sources:
            if src.url.startswith('http'):
                total_new_claims += await self.ingest_source_posts(src, limit=15)
                await asyncio.sleep(0.5)

        decisions = await asyncio.to_thread(self.evaluate_and_reconcile_sources)
        return {
            'checked_sources': len(sources),
            'new_claims': total_new_claims,
            'decisions': decisions,
        }


# ============================================================================
# NEW COIN DISCOVERY & POTENTIAL ANALYZER (BINANCE PRIMARY SOURCE)
# ============================================================================

class NewCoinAnalyzer:
    def __init__(self, binance_api: BinanceAPI, database: Database, min_symbols_for_prune: int = 50):
        self.binance_api = binance_api
        self.database = database
        self.min_symbols_for_prune = min_symbols_for_prune

    @staticmethod
    def _is_eligible_usdt_pair(symbol_info: Dict[str, Any]) -> bool:
        if symbol_info.get('status') != 'TRADING':
            return False
        if symbol_info.get('quoteAsset') != 'USDT':
            return False
        symbol = symbol_info.get('symbol', '').upper()
        base = symbol_info.get('baseAsset', '').upper()
        if not symbol or base in Config.EXCLUDED_BASE_ASSETS:
            return False
        if symbol.endswith(Config.EXCLUDED_SUFFIXES):
            return False
        return True

    def discover_and_analyze_new_coins(self) -> List[CoinInfo]:
        """
        Scans Binance exchangeInfo and 24h tickers:
        1. Automatically prunes delisted pairs no longer TRADING on Binance;
        2. Progressively inspects uncataloged pairs (never skipping uninspected coins!);
        3. Evaluates potential (0-100) from Binance liquidity, spread, order book, trend & volume.
        """
        exchange_info = self.binance_api.get_exchange_info()
        if not isinstance(exchange_info, dict) or 'symbols' not in exchange_info:
            logger.warning("Could not fetch Binance exchangeInfo for new coin scan")
            return []

        eligible_pairs: Dict[str, str] = {}
        all_trading_symbols: Set[str] = set()
        for info in exchange_info['symbols']:
            if info.get('status') == 'TRADING' and info.get('symbol'):
                all_trading_symbols.add(info['symbol'].upper())
            if self._is_eligible_usdt_pair(info):
                eligible_pairs[info['symbol'].upper()] = info['baseAsset'].upper()

        # Include active USD-M Futures symbols so user-added futures-only coins are not pruned as delisted
        futures_loaded = False
        if hasattr(self.binance_api, 'get_futures_exchange_info'):
            futures_info = self.binance_api.get_futures_exchange_info()
            if isinstance(futures_info, dict) and isinstance(futures_info.get('symbols'), list):
                futures_loaded = True
                for info in futures_info['symbols']:
                    sym = (info.get('symbol') or '').upper()
                    if sym and '_' not in sym and info.get('status') == 'TRADING':
                        all_trading_symbols.add(sym)

        # Automatically deactivate delisted pairs (only when exchangeInfo looks complete)
        if len(all_trading_symbols) >= self.min_symbols_for_prune:
            pruned = self.database.mark_delisted_coins(all_trading_symbols, include_custom=futures_loaded)
            if pruned:
                logger.info("Pruned delisted Binance symbols from active lists: %s", ', '.join(pruned))

        all_tickers = self.binance_api.get_all_24hr_tickers()
        known_catalog = self.database.get_known_exchange_symbols()
        tracked_coins = {c.symbol for c in self.database.get_all_tracked_coins()}

        # Record already-tracked baseline coins so we don't re-check them
        baseline_known = tracked_coins & set(eligible_pairs.keys())
        if baseline_known - known_catalog:
            self.database.record_exchange_symbols(baseline_known)
            known_catalog |= baseline_known

        # Inspect uncataloged pairs in batches (never mark uninspected pairs as known!)
        uninspected = [s for s in eligible_pairs if s not in known_catalog]
        liquid_uninspected = [
            s for s in uninspected
            if all_tickers.get(s, {}).get('quote_volume', 0.0) >= Config.NEW_COIN_MIN_QUOTE_VOLUME
        ]
        # Prefer moderate-to-high active pairs and newest additions at the end of exchangeInfo
        # Binance exchangeInfo typically appends newly listed pairs near the end of the symbols array!
        liquid_uninspected.reverse()
        candidates_to_inspect = liquid_uninspected[:Config.NEW_COIN_MAX_BOOTSTRAP_CHECKS]

        # Also refresh existing new coins' metrics & potential scores
        existing_new_coins = self.database.get_new_coins(limit=25)
        for existing in existing_new_coins:
            if existing.symbol in eligible_pairs:
                ticker = all_tickers.get(existing.symbol)
                updated = self.analyze_coin_potential(
                    existing.symbol,
                    existing.base_asset,
                    ticker_24h=ticker,
                    known_first_kline=(existing.first_kline_time, existing.initial_price)
                    if existing.first_kline_time
                    else None,
                )
                if updated:
                    self.database.upsert_coin(updated)

        newly_detected: List[CoinInfo] = []
        inspected_symbols: Set[str] = set()
        now = utc_now()

        for symbol in candidates_to_inspect:
            base_asset = eligible_pairs[symbol]
            ticker = all_tickers.get(symbol)
            first_kline = self.binance_api.get_first_listing_kline(symbol)
            inspected_symbols.add(symbol)
            if first_kline is None:
                continue

            first_dt, _ = first_kline
            age_days = max(0.0, (now - first_dt).total_seconds() / 86400.0)
            if age_days <= Config.NEW_LISTING_MAX_AGE_DAYS:
                coin = self.analyze_coin_potential(
                    symbol,
                    base_asset,
                    ticker_24h=ticker,
                    known_first_kline=first_kline,
                )
                if coin:
                    is_first_time = self.database.get_coin(symbol) is None
                    self.database.upsert_coin(coin)
                    if is_first_time:
                        newly_detected.append(coin)
            time.sleep(0.05)

        # Only record symbols we actually inspected!
        if inspected_symbols:
            self.database.record_exchange_symbols(inspected_symbols)
        return newly_detected

    def analyze_coin_potential(
        self,
        symbol: str,
        base_asset: Optional[str] = None,
        ticker_24h: Optional[Dict[str, float]] = None,
        known_first_kline: Optional[Tuple[datetime, float]] = None,
    ) -> Optional[CoinInfo]:
        symbol_u = symbol.upper()
        base = (base_asset or (symbol_u[:-4] if symbol_u.endswith('USDT') else symbol_u)).upper()

        if ticker_24h is None:
            raw_t = self.binance_api.get_24hr_ticker(symbol_u)
            if not isinstance(raw_t, dict) or 'error' in raw_t:
                return None
            ticker_24h = {
                'price': float(raw_t.get('lastPrice', 0)),
                'change': float(raw_t.get('priceChangePercent', 0)),
                'volume': float(raw_t.get('volume', 0)),
                'quote_volume': float(raw_t.get('quoteVolume', 0)),
                'high': float(raw_t.get('highPrice', 0)),
                'low': float(raw_t.get('lowPrice', 0)),
                'count': int(raw_t.get('count', 0)),
            }

        current_price = ticker_24h.get('price', 0.0)
        if current_price <= 0:
            return None

        quote_volume = ticker_24h.get('quote_volume', 0.0)
        change_24h = ticker_24h.get('change', 0.0)
        high_24h = ticker_24h.get('high', current_price)
        low_24h = ticker_24h.get('low', current_price)
        trade_count = ticker_24h.get('count', 0)

        first_kline = known_first_kline or self.binance_api.get_first_listing_kline(symbol_u)
        first_dt = first_kline[0] if first_kline else utc_now()
        initial_price = first_kline[1] if (first_kline and first_kline[1] > 0) else current_price
        age_days = max(0.0, (utc_now() - first_dt).total_seconds() / 86400.0)

        klines_1h = self.binance_api.get_klines(symbol_u, interval='1h', limit=48)
        closes_1h: List[float] = []
        vols_1h: List[float] = []
        if isinstance(klines_1h, list) and len(klines_1h) >= 4:
            closes_1h = [float(k[4]) for k in klines_1h]
            vols_1h = [float(k[7]) for k in klines_1h]

        order_book = self.binance_api.get_order_book(symbol_u, limit=20)
        spread_pct = 0.5
        bid_ratio = 0.5
        if isinstance(order_book, dict) and order_book.get('bids') and order_book.get('asks'):
            best_bid = float(order_book['bids'][0][0])
            best_ask = float(order_book['asks'][0][0])
            mid = (best_bid + best_ask) / 2.0 if (best_bid + best_ask) > 0 else current_price
            if mid > 0:
                spread_pct = ((best_ask - best_bid) / mid) * 100.0
                bid_depth = sum(float(p) * float(q) for p, q in order_book['bids'] if float(p) >= mid * 0.98)
                ask_depth = sum(float(p) * float(q) for p, q in order_book['asks'] if float(p) <= mid * 1.02)
                if bid_depth + ask_depth > 0:
                    bid_ratio = bid_depth / (bid_depth + ask_depth)

        # 1. Liquidity & spread (0-25)
        vol_score = 0.0
        if quote_volume > 0:
            vol_score = min(18.0, max(0.0, (math.log10(max(quote_volume, 1.0)) - 4.7) * 5.5))
        if spread_pct <= 0.15:
            spread_score = 7.0
        elif spread_pct <= 0.40:
            spread_score = 4.5
        elif spread_pct <= 1.0:
            spread_score = 2.0
        else:
            spread_score = 0.0
        liquidity_pts = vol_score + spread_score

        # 2. Listing trend & 24h momentum (0-25)
        since_listing_pct = ((current_price - initial_price) / initial_price) * 100.0 if initial_price > 0 else 0.0
        if since_listing_pct >= 10:
            listing_trend_pts = 11.0
        elif since_listing_pct >= -10:
            listing_trend_pts = 8.0
        elif since_listing_pct >= -35:
            listing_trend_pts = 4.0
        else:
            listing_trend_pts = 1.0

        if 3.0 <= change_24h <= 45.0:
            momentum_pts = 10.0
        elif -3.0 <= change_24h < 3.0:
            momentum_pts = 6.5
        elif 45.0 < change_24h <= 120.0:
            momentum_pts = 7.0
        elif change_24h > 120.0:
            momentum_pts = 3.5
        elif -15.0 <= change_24h < -3.0:
            momentum_pts = 3.5
        else:
            momentum_pts = 1.0

        range_pos = (current_price - low_24h) / (high_24h - low_24h) if high_24h > low_24h else 0.5
        range_pts = 4.0 if 0.35 <= range_pos <= 0.85 else 2.0
        trend_pts = listing_trend_pts + momentum_pts + range_pts

        # 3. Trade activity & volume acceleration (0-20)
        trades_pts = min(10.0, max(0.0, (math.log10(max(trade_count, 1)) - 2.0) * 3.5))
        vol_accel_ratio = 1.0
        if len(vols_1h) >= 12:
            recent_avg = float(np.mean(vols_1h[-6:]))
            prior_avg = float(np.mean(vols_1h[:-6]))
            if prior_avg > 0:
                vol_accel_ratio = recent_avg / prior_avg
        if vol_accel_ratio >= 1.5:
            accel_pts = 10.0
        elif vol_accel_ratio >= 1.1:
            accel_pts = 7.5
        elif vol_accel_ratio >= 0.7:
            accel_pts = 5.0
        else:
            accel_pts = 2.0
        activity_pts = trades_pts + accel_pts

        # 4. Volatility risk control (0-15)
        hourly_vol = 0.03
        if len(closes_1h) >= 6:
            returns = np.diff(closes_1h) / np.array(closes_1h[:-1])
            hourly_vol = float(np.std(returns))
        if 0.008 <= hourly_vol <= 0.055:
            risk_pts = 15.0
        elif hourly_vol <= 0.09:
            risk_pts = 10.0
        elif hourly_vol < 0.008:
            risk_pts = 8.0
        else:
            risk_pts = 3.5

        # 5. Order book demand imbalance (0-15)
        if 0.52 <= bid_ratio <= 0.78:
            book_pts = 15.0
        elif 0.45 <= bid_ratio < 0.52 or bid_ratio > 0.78:
            book_pts = 10.0
        else:
            book_pts = 5.0

        total_score = round(max(0.0, min(100.0, liquidity_pts + trend_pts + activity_pts + risk_pts + book_pts)), 1)
        if total_score >= 70.0:
            rating = 'HIGH'
        elif total_score >= 45.0:
            rating = 'MEDIUM'
        else:
            rating = 'LOW'

        # Store language-neutral JSON metrics so summaries render in every user's language
        summary_json = json.dumps({
            'age_days': round(age_days, 1),
            'quote_volume': round(quote_volume, 2),
            'spread_pct': round(spread_pct, 4),
            'bid_ratio': round(bid_ratio, 4),
            'since_listing_pct': round(since_listing_pct, 2),
            'change_24h': round(change_24h, 2),
            'vol_accel': round(vol_accel_ratio, 2),
        })

        return CoinInfo(
            symbol=symbol_u,
            base_asset=base,
            is_new_listing=True,
            in_general_list=total_score >= Config.NEW_COIN_AUTO_ADD_SCORE,
            potential_score=total_score,
            potential_rating=rating,
            potential_summary=summary_json,
            listing_detected_at=utc_now(),
            first_kline_time=first_dt,
            initial_price=initial_price,
            current_price=current_price,
            volume_24h_quote=quote_volume,
            last_analyzed_at=utc_now(),
        )


# ============================================================================
# CHART & CANDLESTICK PATTERN ANALYZER
# ============================================================================

class PatternAnalyzer:
    def detect_patterns(
        self,
        symbol: str,
        closes: List[float],
        highs: List[float],
        lows: List[float],
        volumes: List[float],
        timeframe: str,
        opens: Optional[List[float]] = None,
    ) -> List[PatternSignal]:
        patterns: List[PatternSignal] = []
        try:
            if len(closes) < 20:
                return patterns

            closes_arr = np.array(closes, dtype=float)
            highs_arr = np.array(highs, dtype=float)
            lows_arr = np.array(lows, dtype=float)
            volumes_arr = np.array(volumes, dtype=float)
            opens_arr = (
                np.array(opens, dtype=float)
                if opens and len(opens) == len(closes)
                else np.concatenate(([closes_arr[0]], closes_arr[:-1]))
            )

            patterns.extend(self._detect_candlestick_patterns(opens_arr, closes_arr, highs_arr, lows_arr))
            patterns.extend(self._detect_chart_patterns(highs_arr, lows_arr, closes_arr))
            patterns.extend(self._detect_volume_patterns(closes_arr, volumes_arr))
            patterns.extend(self._detect_breakout_patterns(closes_arr, highs_arr, lows_arr))

            for pattern in patterns:
                pattern.symbol = symbol
                pattern.timeframe = timeframe
                pattern.price = float(closes_arr[-1])
                pattern.timestamp = utc_now()
                if not pattern.description:
                    pattern.description = format_pattern_desc(pattern.pattern_type, DEFAULT_LANGUAGE, pattern.level)
        except Exception as e:
            logger.error("Error detecting patterns for %s: %s", symbol, str(e))
        return patterns

    def _detect_candlestick_patterns(
        self, opens: np.ndarray, closes: np.ndarray, highs: np.ndarray, lows: np.ndarray
    ) -> List[PatternSignal]:
        patterns = []
        if len(closes) < 3:
            return patterns
        if self._is_hammer(opens, highs, lows, closes):
            patterns.append(PatternSignal("", "HAMMER", "", 0.7, 0.0, utc_now()))
        if self._is_shooting_star(opens, highs, lows, closes):
            patterns.append(PatternSignal("", "SHOOTING_STAR", "", 0.7, 0.0, utc_now()))
        if self._is_bullish_engulfing(opens, closes):
            patterns.append(PatternSignal("", "BULLISH_ENGULFING", "", 0.75, 0.0, utc_now()))
        if self._is_bearish_engulfing(opens, closes):
            patterns.append(PatternSignal("", "BEARISH_ENGULFING", "", 0.75, 0.0, utc_now()))
        return patterns

    def _detect_chart_patterns(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> List[PatternSignal]:
        patterns = []
        if len(highs) < 10:
            return patterns
        for detector in (
            self._detect_triangle_pattern(highs, lows),
            self._detect_flag_pattern(highs, lows, closes),
            self._detect_double_pattern(highs, lows),
            self._detect_head_shoulders(highs, lows),
        ):
            if detector:
                patterns.append(detector)
        return patterns

    def _detect_volume_patterns(self, closes: np.ndarray, volumes: np.ndarray) -> List[PatternSignal]:
        patterns = []
        if len(closes) < 5:
            return patterns
        avg_prev_vol = float(np.mean(volumes[-5:-1]))
        if avg_prev_vol > 0 and closes[-2] > 0:
            price_change = (closes[-1] - closes[-2]) / closes[-2]
            volume_change = (volumes[-1] - avg_prev_vol) / avg_prev_vol
            if abs(price_change) > 0.02 and volume_change > 1.0:
                ptype = "BREAKOUT" if price_change > 0 else "BREAKDOWN"
                patterns.append(PatternSignal("", ptype, "", 0.8, 0.0, utc_now()))
        return patterns

    def _detect_breakout_patterns(self, closes: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> List[PatternSignal]:
        patterns = []
        if len(closes) < 20 or closes[-1] <= 0:
            return patterns
        support_level = float(np.min(lows[-10:]))
        resistance_level = float(np.max(highs[-10:]))
        current_price = float(closes[-1])
        if abs(current_price - support_level) / current_price < 0.015:
            patterns.append(PatternSignal("", "SUPPORT", "", 0.8, 0.0, utc_now(), level=support_level))
        if abs(current_price - resistance_level) / current_price < 0.015:
            patterns.append(PatternSignal("", "RESISTANCE", "", 0.8, 0.0, utc_now(), level=resistance_level))
        return patterns

    @staticmethod
    def _is_hammer(opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> bool:
        body = abs(closes[-1] - opens[-1])
        if highs[-1] - lows[-1] <= 0 or body <= 0:
            return False
        lower_wick = min(opens[-1], closes[-1]) - lows[-1]
        upper_wick = highs[-1] - max(opens[-1], closes[-1])
        return lower_wick >= 2.0 * body and upper_wick <= body * 0.5

    @staticmethod
    def _is_shooting_star(opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> bool:
        body = abs(closes[-1] - opens[-1])
        if highs[-1] - lows[-1] <= 0 or body <= 0:
            return False
        upper_wick = highs[-1] - max(opens[-1], closes[-1])
        lower_wick = min(opens[-1], closes[-1]) - lows[-1]
        return upper_wick >= 2.0 * body and lower_wick <= body * 0.5

    @staticmethod
    def _is_bullish_engulfing(opens: np.ndarray, closes: np.ndarray) -> bool:
        if len(closes) < 2:
            return False
        prev_open, prev_close = opens[-2], closes[-2]
        curr_open, curr_close = opens[-1], closes[-1]
        return prev_close < prev_open and curr_close > curr_open and curr_open <= prev_close and curr_close >= prev_open

    @staticmethod
    def _is_bearish_engulfing(opens: np.ndarray, closes: np.ndarray) -> bool:
        if len(closes) < 2:
            return False
        prev_open, prev_close = opens[-2], closes[-2]
        curr_open, curr_close = opens[-1], closes[-1]
        return prev_close > prev_open and curr_close < curr_open and curr_open >= prev_close and curr_close <= prev_open

    @staticmethod
    def _detect_triangle_pattern(highs: np.ndarray, lows: np.ndarray) -> Optional[PatternSignal]:
        if len(highs) < 8:
            return None
        recent_highs, recent_lows = highs[-8:], lows[-8:]
        scale = float(np.mean(recent_highs)) or 1.0
        high_slope = np.polyfit(range(8), recent_highs / scale, 1)[0]
        low_slope = np.polyfit(range(8), recent_lows / scale, 1)[0]
        if high_slope < -0.001 and low_slope > 0.001:
            return PatternSignal("", "SYMMETRICAL_TRIANGLE", "", 0.7, 0.0, utc_now())
        if high_slope < -0.001 and abs(low_slope) <= 0.001:
            return PatternSignal("", "DESCENDING_TRIANGLE", "", 0.75, 0.0, utc_now())
        if low_slope > 0.001 and abs(high_slope) <= 0.001:
            return PatternSignal("", "ASCENDING_TRIANGLE", "", 0.75, 0.0, utc_now())
        return None

    @staticmethod
    def _detect_flag_pattern(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> Optional[PatternSignal]:
        if len(closes) < 10 or closes[-10] <= 0:
            return None
        initial_move = abs(closes[-10] - closes[-8]) / closes[-10]
        mean_c = float(np.mean(closes[-5:]))
        consolidation_range = (float(np.max(highs[-5:])) - float(np.min(lows[-5:]))) / mean_c if mean_c > 0 else 1.0
        if initial_move > 0.05 and consolidation_range < 0.03:
            trend = "BULLISH" if closes[-10] < closes[-8] else "BEARISH"
            return PatternSignal("", f"{trend}_FLAG", "", 0.8, 0.0, utc_now())
        return None

    @staticmethod
    def _detect_double_pattern(highs: np.ndarray, lows: np.ndarray) -> Optional[PatternSignal]:
        if len(highs) < 6:
            return None
        recent_highs, recent_lows = highs[-6:], lows[-6:]
        high_peaks = [
            (i, recent_highs[i])
            for i in range(1, 5)
            if recent_highs[i] > recent_highs[i - 1] and recent_highs[i] > recent_highs[i + 1]
        ]
        if len(high_peaks) >= 2:
            p1, p2 = high_peaks[0][1], high_peaks[1][1]
            if p1 > 0 and abs(p1 - p2) / p1 < 0.02:
                return PatternSignal("", "DOUBLE_TOP", "", 0.75, 0.0, utc_now())

        low_troughs = [
            (i, recent_lows[i])
            for i in range(1, 5)
            if recent_lows[i] < recent_lows[i - 1] and recent_lows[i] < recent_lows[i + 1]
        ]
        if len(low_troughs) >= 2:
            t1, t2 = low_troughs[0][1], low_troughs[1][1]
            if t1 > 0 and abs(t1 - t2) / t1 < 0.02:
                return PatternSignal("", "DOUBLE_BOTTOM", "", 0.75, 0.0, utc_now())
        return None

    @staticmethod
    def _detect_head_shoulders(highs: np.ndarray, lows: np.ndarray) -> Optional[PatternSignal]:
        if len(highs) < 7:
            return None
        if highs[-4] < highs[-3] and highs[-3] < highs[-2] and highs[-2] > highs[-1] and highs[-1] < highs[-3]:
            return PatternSignal("", "HEAD_SHOULDERS", "", 0.7, 0.0, utc_now())
        return None

    @staticmethod
    def get_pattern_name(pattern_type: str, lang: str = DEFAULT_LANGUAGE) -> str:
        return format_pattern_name(pattern_type, lang)

    @staticmethod
    def get_pattern_description(pattern: PatternSignal, lang: str = DEFAULT_LANGUAGE) -> str:
        return format_pattern_desc(pattern.pattern_type, lang, level=pattern.level)


# ============================================================================
# ML PREDICTOR
# ============================================================================

class MLPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.last_training: Optional[datetime] = None

    def _features_from_arrays(self, closes: np.ndarray, volumes: np.ndarray) -> Optional[np.ndarray]:
        if len(closes) < 35:
            return None
        rsi = self._calculate_rsi(closes)
        macd, signal_line = self._calculate_macd(closes)
        upper_bb, middle_bb, lower_bb = self._calculate_bollinger_bands(closes)
        mean_20 = float(np.mean(closes[-20:]))
        volatility = float(np.std(closes[-20:])) / mean_20 if mean_20 > 0 else 0.0
        vol_mean = float(np.mean(volumes[-20:]))
        volume_ratio = float(volumes[-1]) / vol_mean if vol_mean > 0 else 1.0
        price_change_1h = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] > 0 else 0.0
        price_change_24h = (closes[-1] - closes[-24]) / closes[-24] if len(closes) > 24 and closes[-24] > 0 else 0.0

        features = np.array([
            rsi, macd, signal_line, upper_bb, middle_bb, lower_bb,
            volatility, volume_ratio, price_change_1h, price_change_24h,
        ], dtype=float)
        if np.any(np.isnan(features)) or np.any(np.isinf(features)):
            return None
        return features

    def prepare_features(self, symbol: str, binance_api: BinanceAPI) -> Optional[np.ndarray]:
        try:
            klines = binance_api.get_klines(symbol, '1h', 100)
            if isinstance(klines, dict) and 'error' in klines:
                return None
            closes = np.array([float(k[4]) for k in klines], dtype=float)
            volumes = np.array([float(k[5]) for k in klines], dtype=float)
            feat = self._features_from_arrays(closes, volumes)
            return feat.reshape(1, -1) if feat is not None else None
        except Exception as e:
            logger.error("Error preparing features for %s: %s", symbol, str(e))
            return None

    def train_from_exchange(self, binance_api: BinanceAPI, symbols: List[str]) -> bool:
        X_rows: List[np.ndarray] = []
        y_rows: List[int] = []
        for symbol in symbols[:8]:
            klines = binance_api.get_klines(symbol, '1h', 160)
            if not isinstance(klines, list) or len(klines) < 80:
                continue
            closes = np.array([float(k[4]) for k in klines], dtype=float)
            volumes = np.array([float(k[5]) for k in klines], dtype=float)
            for idx in range(40, len(closes) - 4, 2):
                feat = self._features_from_arrays(closes[: idx + 1], volumes[: idx + 1])
                if feat is None:
                    continue
                future_ret = (closes[idx + 4] - closes[idx]) / closes[idx]
                X_rows.append(feat)
                y_rows.append(1 if future_ret > 0 else 0)

        if len(X_rows) < 30 or len(set(y_rows)) < 2:
            return False
        self.train_model(np.vstack(X_rows), np.array(y_rows))
        return True

    @staticmethod
    def _calculate_rsi(prices: np.ndarray, period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50.0
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gains = float(np.mean(gains[-period:]))
        avg_losses = float(np.mean(losses[-period:]))
        if avg_losses == 0:
            return 100.0
        rs = avg_gains / avg_losses
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def _calculate_macd(prices: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float]:
        if len(prices) < slow + signal:
            return 0.0, 0.0
        exp1 = pd.Series(prices).ewm(span=fast).mean()
        exp2 = pd.Series(prices).ewm(span=slow).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal).mean()
        return float(macd.iloc[-1]), float(signal_line.iloc[-1])

    @staticmethod
    def _calculate_bollinger_bands(prices: np.ndarray, period: int = 20, std_dev: int = 2) -> Tuple[float, float, float]:
        if len(prices) < period:
            return 0.0, 0.0, 0.0
        series = pd.Series(prices)
        sma = series.rolling(period).mean()
        std = series.rolling(period).std()
        return float((sma + std * std_dev).iloc[-1]), float(sma.iloc[-1]), float((sma - std * std_dev).iloc[-1])

    def train_model(self, X: np.ndarray, y: np.ndarray):
        try:
            model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            model.fit(X_scaled, y)
            self.scaler = scaler
            self.model = model
            self.last_training = utc_now()
            logger.info("ML model trained successfully on %d samples", len(X))
        except Exception as e:
            logger.error("Error training ML model: %s", str(e))

    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        if self.model is None:
            return "HOLD", 0.5
        try:
            features_scaled = self.scaler.transform(features)
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            confidence = float(np.max(probabilities))
            return ("BUY" if prediction == 1 else "SELL"), confidence
        except Exception as e:
            logger.error("Error making prediction: %s", str(e))
            return "HOLD", 0.5


# ============================================================================
# ENHANCED TRADING SIGNAL GENERATOR (LANGUAGE-AGNOSTIC STRUCTURED OUTPUT)
# ============================================================================

class TradingSignalGenerator:
    def __init__(self, database: Optional[Database] = None, binance_api: Optional[BinanceAPI] = None):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.cache_time: Dict[str, float] = {}
        self.ml_predictor = MLPredictor()
        self.pattern_analyzer = PatternAnalyzer()
        self.database = database or Database()
        self.binance_api = binance_api or BinanceAPI()

    def generate_enhanced_signal(self, symbol: str, timeframe: str = '1h') -> Dict[str, Any]:
        symbol_u = symbol.upper()
        cache_key = f"{symbol_u}_{timeframe}_enhanced"
        current_time = time.time()

        if cache_key in self.cache and current_time - self.cache_time.get(cache_key, 0) < Config.CACHE_TIMEOUT:
            return self.cache[cache_key]

        try:
            klines = self.binance_api.get_klines(symbol_u, timeframe, 100)
            if isinstance(klines, dict) and 'error' in klines:
                return {'error': f"API error: {klines['error']}"}

            opens = [float(k[1]) for k in klines]
            highs = [float(k[2]) for k in klines]
            lows = [float(k[3]) for k in klines]
            closes = [float(k[4]) for k in klines]
            volumes = [float(k[5]) for k in klines]

            if len(closes) < 20:
                return {'error_code': 'not_enough_data', 'error': 'Not enough exchange data'}

            current_price = closes[-1]
            rsi = self.calculate_rsi(closes)
            macd, signal_line = self.calculate_macd(closes)
            upper_band, middle_band, lower_band = self.calculate_bollinger_bands(closes)

            patterns = self.pattern_analyzer.detect_patterns(
                symbol_u, closes, highs, lows, volumes, timeframe, opens=opens
            )
            trader_analysis = self.analyze_trader_signals(symbol_u)

            ml_features = self.ml_predictor.prepare_features(symbol_u, self.binance_api)
            ml_signal, ml_confidence = "HOLD", 0.5
            if ml_features is not None:
                ml_signal, ml_confidence = self.ml_predictor.predict(ml_features)

            final_signal, confidence, reasoning_items = self.combine_signals(
                symbol_u, rsi, macd, signal_line, current_price,
                upper_band, lower_band, trader_analysis, ml_signal,
                ml_confidence, patterns,
            )

            coin_info = self.database.get_coin(symbol_u)

            result = {
                'symbol': symbol_u,
                'signal': final_signal,
                'confidence': confidence,
                'reasoning_items': reasoning_items,
                'price': current_price,
                'rsi': round(rsi, 2),
                'macd': round(macd, 6),
                'trader_sentiment': trader_analysis,
                'ml_signal': ml_signal,
                'ml_confidence': round(ml_confidence, 2),
                'pattern_types': [p.pattern_type for p in patterns],
                'is_new_listing': bool(coin_info.is_new_listing) if coin_info else False,
                'potential_score': coin_info.potential_score if coin_info else 0.0,
                'timestamp': utc_now().isoformat(),
                'timeframe': timeframe,
            }

            self.cache[cache_key] = result
            self.cache_time[cache_key] = current_time
            return result
        except Exception as e:
            logger.error("Error generating enhanced signal for %s: %s", symbol_u, str(e))
            return {'error': str(e)}

    def analyze_trader_signals(self, symbol: str) -> Dict[str, Any]:
        try:
            active_sources = {
                s.name: max(0.2, s.relevance_score)
                for s in self.database.get_information_sources(statuses=['active'])
            }
            recent_signals = self.database.get_recent_trader_signals(
                24, active_sources_only=bool(active_sources)
            )
            symbol_signals = [s for s in recent_signals if s.symbol == symbol.upper()]

            if not symbol_signals:
                return {'count': 0, 'sentiment': 'NEUTRAL', 'confidence': 0.0, 'buy_signals': 0, 'sell_signals': 0}

            buy_weight = 0.0
            sell_weight = 0.0
            total_weight = 0.0
            buy_count = 0
            sell_count = 0

            for sig in symbol_signals:
                w = active_sources.get(sig.channel, 0.5) * max(0.2, sig.confidence)
                total_weight += w
                if sig.signal_type == 'BUY':
                    buy_weight += w
                    buy_count += 1
                elif sig.signal_type == 'SELL':
                    sell_weight += w
                    sell_count += 1

            buy_ratio = buy_weight / total_weight if total_weight > 0 else 0.0
            sell_ratio = sell_weight / total_weight if total_weight > 0 else 0.0

            if buy_ratio > 0.6:
                sentiment, confidence = 'BULLISH', buy_ratio
            elif sell_ratio > 0.6:
                sentiment, confidence = 'BEARISH', sell_ratio
            else:
                sentiment, confidence = 'NEUTRAL', max(buy_ratio, sell_ratio)

            return {
                'count': len(symbol_signals),
                'sentiment': sentiment,
                'confidence': round(confidence, 2),
                'buy_signals': buy_count,
                'sell_signals': sell_count,
            }
        except Exception as e:
            logger.error("Error analyzing trader signals: %s", str(e))
            return {'count': 0, 'sentiment': 'NEUTRAL', 'confidence': 0.0, 'buy_signals': 0, 'sell_signals': 0}

    def combine_signals(
        self,
        symbol: str,
        rsi: float,
        macd: float,
        signal_line: float,
        price: float,
        upper_band: float,
        lower_band: float,
        trader_analysis: Dict,
        ml_signal: str,
        ml_confidence: float,
        patterns: List[PatternSignal],
    ) -> Tuple[str, float, List[Dict[str, Any]]]:
        signals: List[str] = []
        reasoning: List[Dict[str, Any]] = []
        weights: List[float] = []

        if rsi < Config.RSI_OVERSOLD:
            signals.append("BUY")
            weights.append(0.15)
            reasoning.append({'code': 'rsi_oversold', 'rsi': rsi})
        elif rsi > Config.RSI_OVERBOUGHT:
            signals.append("SELL")
            weights.append(0.15)
            reasoning.append({'code': 'rsi_overbought', 'rsi': rsi})
        else:
            signals.append("HOLD")
            weights.append(0.08)

        if macd > signal_line:
            signals.append("BUY")
            weights.append(0.12)
            reasoning.append({'code': 'macd_bullish'})
        elif macd < signal_line:
            signals.append("SELL")
            weights.append(0.12)
            reasoning.append({'code': 'macd_bearish'})
        else:
            signals.append("HOLD")
            weights.append(0.06)

        if price < lower_band:
            signals.append("BUY")
            weights.append(0.12)
            reasoning.append({'code': 'bb_below'})
        elif price > upper_band:
            signals.append("SELL")
            weights.append(0.12)
            reasoning.append({'code': 'bb_above'})
        else:
            signals.append("HOLD")
            weights.append(0.06)

        if trader_analysis['sentiment'] == 'BULLISH':
            signals.append("BUY")
            weights.append(0.15 * trader_analysis['confidence'])
            reasoning.append({'code': 'sources_bullish', 'conf': trader_analysis['confidence']})
        elif trader_analysis['sentiment'] == 'BEARISH':
            signals.append("SELL")
            weights.append(0.15 * trader_analysis['confidence'])
            reasoning.append({'code': 'sources_bearish', 'conf': trader_analysis['confidence']})
        else:
            signals.append("HOLD")
            weights.append(0.08)

        signals.append(ml_signal)
        weights.append(0.20 * ml_confidence)
        reasoning.append({'code': 'ml_forecast', 'sig': ml_signal, 'conf': ml_confidence})

        if patterns:
            pattern_weights = 0.18 / len(patterns)
            for pattern in patterns:
                if pattern.pattern_type in (
                    "SUPPORT", "DOUBLE_BOTTOM", "BULLISH_ENGULFING", "HAMMER",
                    "ASCENDING_TRIANGLE", "BULLISH_FLAG", "BULLISH_PENNANT", "BREAKOUT",
                ):
                    signals.append("BUY")
                elif pattern.pattern_type in (
                    "RESISTANCE", "DOUBLE_TOP", "BEARISH_ENGULFING", "SHOOTING_STAR",
                    "DESCENDING_TRIANGLE", "BEARISH_FLAG", "BEARISH_PENNANT", "BREAKDOWN",
                ):
                    signals.append("SELL")
                else:
                    signals.append("HOLD")
                weights.append(pattern_weights * pattern.confidence)
                reasoning.append({'code': 'pattern', 'pattern_type': pattern.pattern_type})

        buy_score = sum(weights[i] for i, s in enumerate(signals) if s == "BUY")
        sell_score = sum(weights[i] for i, s in enumerate(signals) if s == "SELL")

        if buy_score > sell_score and buy_score > 0.35:
            final_signal = "BUY"
            confidence = min(buy_score, 0.95)
        elif sell_score > buy_score and sell_score > 0.35:
            final_signal = "SELL"
            confidence = min(sell_score, 0.95)
        else:
            final_signal = "HOLD"
            confidence = max(buy_score, sell_score)

        return final_signal, round(confidence, 2), reasoning

    @staticmethod
    def calculate_rsi(prices: List[float], period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50.0
        deltas = np.diff(np.array(prices, dtype=float))
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        avg_gain = float(np.mean(gains[-period:]))
        avg_loss = float(np.mean(losses[-period:]))
        if avg_loss == 0.0:
            return 100.0 if avg_gain > 0.0 else 50.0
        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

    @staticmethod
    def calculate_macd(prices: List[float], fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float]:
        if len(prices) < slow + signal:
            return 0.0, 0.0
        series = pd.Series(prices)
        exp1 = series.ewm(span=fast, adjust=False).mean()
        exp2 = series.ewm(span=slow, adjust=False).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        return float(macd.iloc[-1]), float(signal_line.iloc[-1])

    @staticmethod
    def calculate_bollinger_bands(prices: List[float], period: int = 20, std_dev: int = 2) -> Tuple[float, float, float]:
        if len(prices) < period:
            return 0.0, 0.0, 0.0
        series = pd.Series(prices)
        sma = series.rolling(window=period).mean()
        std = series.rolling(window=period).std()
        return float((sma + std * std_dev).iloc[-1]), float(sma.iloc[-1]), float((sma - std * std_dev).iloc[-1])


# ============================================================================
# MULTILINGUAL BUTTON FILTER & FSM STATES
# ============================================================================

class MenuButtonFilter(BaseFilter):
    """Matches a reply-keyboard button label in ANY supported language."""

    def __init__(self, button_key: str):
        self.button_key = button_key

    async def __call__(self, message: Message) -> bool:
        if not message.text:
            return False
        return message.text.strip() in get_all_button_texts(self.button_key)


class BotStates(StatesGroup):
    waiting_custom_interval = State()
    waiting_new_source = State()
    waiting_add_coin = State()


# ============================================================================
# TELEGRAM BOT (10 LANGUAGES, DEFAULT ENGLISH + FIRST-LAUNCH LANGUAGE PICKER)
# ============================================================================

class TelegramBot:
    def __init__(
        self,
        token: str,
        database: Optional[Database] = None,
        binance_api: Optional[BinanceAPI] = None,
    ):
        self.bot = Bot(
            token=token,
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
        )
        self.dp = Dispatcher(storage=MemoryStorage())
        self.database = database or Database()
        self.binance_api = binance_api or BinanceAPI()
        self.signal_generator = TradingSignalGenerator(database=self.database, binance_api=self.binance_api)
        self.source_manager = SourceRelevanceManager(database=self.database, binance_api=self.binance_api)
        self.new_coin_analyzer = NewCoinAnalyzer(binance_api=self.binance_api, database=self.database)
        self.pattern_analyzer = PatternAnalyzer()
        self.monitoring_state = MonitoringState()

        self.monitoring_state.user_subscriptions = {u.user_id for u in self.database.get_subscribed_users()}

        self.router = Router()
        self.dp.include_router(self.router)

        self.monitoring_task: Optional[asyncio.Task] = None
        self.pattern_monitoring_task: Optional[asyncio.Task] = None
        self.model_training_task: Optional[asyncio.Task] = None
        self.report_scheduler_task: Optional[asyncio.Task] = None
        self.source_monitoring_task: Optional[asyncio.Task] = None
        self.new_coin_monitoring_task: Optional[asyncio.Task] = None

        self.setup_handlers()

    # --- Safe Telegram messaging helpers ---

    @staticmethod
    async def _safe_edit_text(
        message: types.Message,
        text: str,
        reply_markup: Optional[InlineKeyboardMarkup] = None,
    ):
        trimmed = text[:4090] + ("…" if len(text) > 4090 else "")
        try:
            await message.edit_text(trimmed, reply_markup=reply_markup)
        except TelegramBadRequest as e:
            if 'message is not modified' in str(e).lower():
                return
            raise

    @staticmethod
    async def _safe_edit_markup(
        message: types.Message,
        reply_markup: Optional[InlineKeyboardMarkup] = None,
    ):
        try:
            await message.edit_reply_markup(reply_markup=reply_markup)
        except TelegramBadRequest as e:
            if 'message is not modified' in str(e).lower():
                return
            raise

    async def _send_long_message(
        self,
        chat_id: int,
        text: str,
        reply_markup: Optional[Any] = None,
    ):
        if len(text) <= 3950:
            await self.bot.send_message(chat_id, text, reply_markup=reply_markup)
            return
        chunks: List[str] = []
        current = ''
        for line in text.split('\n'):
            candidate = f"{current}\n{line}" if current else line
            if len(candidate) > 3900:
                if current:
                    chunks.append(current)
                current = line
            else:
                current = candidate
        if current:
            chunks.append(current)
        for i, chunk in enumerate(chunks):
            rm = reply_markup if i == len(chunks) - 1 else None
            await self.bot.send_message(chat_id, chunk, reply_markup=rm)

    # --- Keyboards (fully localized per user) ---

    def get_main_keyboard(self, lang: str = DEFAULT_LANGUAGE) -> ReplyKeyboardMarkup:
        return ReplyKeyboardMarkup(
            keyboard=[
                [KeyboardButton(text=tr(lang, 'btn_prices')), KeyboardButton(text=tr(lang, 'btn_signals'))],
                [KeyboardButton(text=tr(lang, 'btn_new_coins')), KeyboardButton(text=tr(lang, 'btn_sources'))],
                [KeyboardButton(text=tr(lang, 'btn_stats')), KeyboardButton(text=tr(lang, 'btn_traders'))],
                [KeyboardButton(text=tr(lang, 'btn_subscription')), KeyboardButton(text=tr(lang, 'btn_interval'))],
                [KeyboardButton(text=tr(lang, 'btn_language'))],
            ],
            resize_keyboard=True,
        )

    def get_language_keyboard(
        self,
        current_lang: Optional[str] = None,
        is_initial: bool = False,
    ) -> InlineKeyboardMarkup:
        builder = InlineKeyboardBuilder()
        prefix = 'lang_init_' if is_initial else 'lang_set_'
        for code, label in SUPPORTED_LANGUAGES:
            if not is_initial and current_lang and normalize_lang(current_lang) == code:
                text = f"✅ {label}"
            else:
                text = label
            builder.button(text=text, callback_data=f"{prefix}{code}")
        builder.adjust(2)
        if not is_initial:
            builder.row(InlineKeyboardButton(text=tr(current_lang, 'btn_main_menu'), callback_data="back_main"))
        return builder.as_markup()

    def get_paginated_symbols_keyboard(
        self,
        section: str = "price",
        page: int = 0,
        user_id: Optional[int] = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> InlineKeyboardMarkup:
        user_coin_list = self.database.get_user_subscribed_coins(user_id) if user_id else []
        user_coins = set(user_coin_list)
        if section == 'mycoin':
            coins = self.database.get_all_tracked_coins()
        else:
            # User's own coins (including manually added ones) first, then the general list
            personal = [
                c for c in (self.database.get_coin(s) for s in user_coin_list)
                if c is not None and c.potential_rating != 'DELISTED'
            ]
            personal_set = {c.symbol for c in personal}
            coins = personal + [c for c in self.database.get_general_coins() if c.symbol not in personal_set]

        per_page = Config.COINS_PER_PAGE
        total_pages = max(1, math.ceil(len(coins) / per_page))
        page = max(0, min(page, total_pages - 1))
        chunk = coins[page * per_page: (page + 1) * per_page]

        builder = InlineKeyboardBuilder()
        for coin in chunk:
            prefix = "[NEW] " if coin.is_new_listing else ""
            if section == 'mycoin':
                mark = "✅ " if coin.symbol in user_coins else "⬜ "
                label = f"{mark}{prefix}{coin.symbol}"
                cb = f"toggle_sub_{coin.symbol}_m_{page}"
            else:
                label = f"{prefix}{coin.symbol}"
                cb = f"{section}_{coin.symbol}"
            builder.button(text=label, callback_data=cb)
        builder.adjust(3)

        nav_row: List[InlineKeyboardButton] = []
        if page > 0:
            nav_row.append(InlineKeyboardButton(text=tr(lang, 'btn_back'), callback_data=f"page_{section}_{page - 1}"))
        nav_row.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav_row.append(InlineKeyboardButton(text=tr(lang, 'btn_next'), callback_data=f"page_{section}_{page + 1}"))
        builder.row(*nav_row)
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_add_coin'), callback_data="coin_add"))
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main"))
        return builder.as_markup()

    def get_add_coins_result_keyboard(self, added: List[str], lang: str = DEFAULT_LANGUAGE) -> InlineKeyboardMarkup:
        builder = InlineKeyboardBuilder()
        for sym in added:
            builder.button(text=sym, callback_data=f"price_{sym}")
        builder.adjust(3)
        builder.row(
            InlineKeyboardButton(text=tr(lang, 'btn_add_coin'), callback_data="coin_add"),
            InlineKeyboardButton(text=tr(lang, 'btn_my_coins'), callback_data="my_coins_0"),
        )
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main"))
        return builder.as_markup()

    def get_new_coins_keyboard(
        self,
        page: int = 0,
        user_id: Optional[int] = None,
        lang: str = DEFAULT_LANGUAGE,
    ) -> InlineKeyboardMarkup:
        new_coins = self.database.get_new_coins(limit=60)
        user_coins = set(self.database.get_user_subscribed_coins(user_id)) if user_id else set()

        per_page = 12
        total_pages = max(1, math.ceil(len(new_coins) / per_page))
        page = max(0, min(page, total_pages - 1))
        chunk = new_coins[page * per_page: (page + 1) * per_page]

        builder = InlineKeyboardBuilder()
        for coin in chunk:
            rating_icon = "🟢" if coin.potential_rating == 'HIGH' else "🟡" if coin.potential_rating == 'MEDIUM' else "🔴"
            sub_mark = " ✓" if coin.symbol in user_coins else ""
            builder.button(
                text=f"{rating_icon} {coin.symbol} ({coin.potential_score:.0f}){sub_mark}",
                callback_data=f"newcoin_{coin.symbol}",
            )
        builder.adjust(2)

        if total_pages > 1:
            nav_row = []
            if page > 0:
                nav_row.append(InlineKeyboardButton(text=tr(lang, 'btn_back'), callback_data=f"newcoins_page_{page - 1}"))
            nav_row.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
            if page < total_pages - 1:
                nav_row.append(InlineKeyboardButton(text=tr(lang, 'btn_next'), callback_data=f"newcoins_page_{page + 1}"))
            builder.row(*nav_row)

        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_scan_exchange'), callback_data="newcoins_scan"))
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main"))
        return builder.as_markup()

    def get_coin_action_keyboard(
        self,
        symbol: str,
        user_id: int,
        context: str = 'n',
        lang: str = DEFAULT_LANGUAGE,
    ) -> InlineKeyboardMarkup:
        coin = self.database.get_coin(symbol)
        is_sub = symbol.upper() in set(self.database.get_user_subscribed_coins(user_id))
        sub_text = tr(lang, 'btn_unsub_coin') if is_sub else tr(lang, 'btn_sub_coin')

        rows = [
            [InlineKeyboardButton(text=sub_text, callback_data=f"toggle_sub_{symbol}_{context}_0")],
        ]
        if coin and coin.is_new_listing:
            gen_text = tr(lang, 'btn_remove_general') if coin.in_general_list else tr(lang, 'btn_add_general')
            rows.append([InlineKeyboardButton(text=gen_text, callback_data=f"toggle_gen_{symbol}")])

        rows.append([
            InlineKeyboardButton(text=tr(lang, 'btn_ai_signal'), callback_data=f"enhanced_{symbol}"),
            InlineKeyboardButton(text=tr(lang, 'btn_price'), callback_data=f"price_{symbol}"),
        ])
        if context == 'n':
            rows.append([InlineKeyboardButton(text=tr(lang, 'btn_to_new_coins'), callback_data="newcoins_page_0")])
        else:
            rows.append([InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main")])
        return InlineKeyboardMarkup(inline_keyboard=rows)

    def get_interval_keyboard(self, current_minutes: int, lang: str = DEFAULT_LANGUAGE) -> InlineKeyboardMarkup:
        builder = InlineKeyboardBuilder()
        for preset in Config.REPORT_INTERVAL_PRESETS:
            mark = "✅ " if preset == current_minutes else ""
            builder.button(text=f"{mark}{format_interval(preset, lang)}", callback_data=f"interval_set_{preset}")
        builder.adjust(3)
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_custom_interval'), callback_data="interval_custom"))
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_report_now'), callback_data="report_now"))
        builder.row(InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main"))
        return builder.as_markup()

    def get_sources_keyboard(self, lang: str = DEFAULT_LANGUAGE) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text=tr(lang, 'btn_add_channel'), callback_data="src_add")],
            [
                InlineKeyboardButton(text=tr(lang, 'btn_run_ai_check'), callback_data="src_eval"),
                InlineKeyboardButton(text=tr(lang, 'btn_decisions_history'), callback_data="src_decisions"),
            ],
            [InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main")],
        ])

    def get_cancel_keyboard(self, lang: str = DEFAULT_LANGUAGE) -> InlineKeyboardMarkup:
        return InlineKeyboardMarkup(inline_keyboard=[
            [InlineKeyboardButton(text=tr(lang, 'btn_cancel'), callback_data="cancel_fsm")]
        ])

    # --- Localized content formatters ---

    def format_sources_dashboard(self, lang: str = DEFAULT_LANGUAGE) -> str:
        active = self.database.get_information_sources(statuses=['active'])
        candidates = self.database.get_information_sources(statuses=['candidate'])
        archived = self.database.get_information_sources(statuses=['archived'])[:5]
        provider = self.source_manager.analyzer._active_provider().upper()

        lines = [
            tr(lang, 'sources_title'),
            tr(lang, 'sources_engine', provider=provider) + "\n",
            tr(lang, 'sources_active_hdr', count=len(active)),
        ]
        if active:
            for src in active:
                lines.append(tr(
                    lang,
                    'sources_active_line',
                    name=html.escape(src.name),
                    rel=src.relevance_score,
                    acc=src.accuracy_rate * 100.0,
                    err=src.avg_price_error_pct,
                    verified=src.verified_claims,
                ))
        else:
            lines.append(tr(lang, 'sources_active_empty'))

        if candidates:
            lines.append("\n" + tr(lang, 'sources_cand_hdr', count=len(candidates)))
            for src in candidates:
                lines.append(tr(
                    lang,
                    'sources_cand_line',
                    name=html.escape(src.name),
                    verified=src.verified_claims,
                    min_req=Config._SOURCE_MIN_VERIFIED_CLAIMS,
                    rel=src.relevance_score,
                ))

        if archived:
            lines.append("\n" + tr(lang, 'sources_arch_hdr'))
            for src in archived:
                rep = (
                    tr(lang, 'sources_replaced_suffix', by=html.escape(src.replaced_by))
                    if src.replaced_by
                    else ""
                )
                lines.append(f"• {html.escape(src.name)} ({src.relevance_score:.2f}){rep}")

        lines.append("\n" + tr(lang, 'sources_tip'))
        return "\n".join(lines)

    def format_new_coin_card(self, coin: CoinInfo, user_id: int, lang: str = DEFAULT_LANGUAGE) -> str:
        is_sub = coin.symbol in set(self.database.get_user_subscribed_coins(user_id))
        gen_status = tr(lang, 'status_in_general_yes' if coin.in_general_list else 'status_in_general_no')
        sub_status = tr(lang, 'status_sub_yes' if is_sub else 'status_sub_no')
        first_date = coin.first_kline_time.strftime('%Y-%m-%d') if coin.first_kline_time else tr(lang, 'na')
        summary = format_coin_summary(coin.potential_summary, lang)

        return tr(
            lang,
            'newcoin_card',
            symbol=html.escape(coin.symbol),
            score=coin.potential_score,
            rating=format_rating_label(coin.potential_rating, lang),
            price=coin.current_price,
            first_date=first_date,
            volume=coin.volume_24h_quote,
            gen_status=gen_status,
            sub_status=sub_status,
            summary=html.escape(summary),
        )

    def format_enhanced_signal_card(self, signal: Dict[str, Any], lang: str = DEFAULT_LANGUAGE) -> str:
        emoji = "🟢" if signal['signal'] == 'BUY' else "🔴" if signal['signal'] == 'SELL' else "🟡"

        pattern_types = signal.get('pattern_types', [])
        if pattern_types:
            patterns_text = "• " + "\n• ".join(format_pattern_name(pt, lang) for pt in pattern_types)
        else:
            patterns_text = tr(lang, 'patterns_none')

        new_line = (
            tr(lang, 'signal_new_potential', score=signal['potential_score'])
            if signal.get('is_new_listing')
            else ""
        )
        reasoning_lines = [
            f"• {html.escape(format_reasoning_item(item, lang))}"
            for item in signal.get('reasoning_items', [])[:4]
        ]

        return tr(
            lang,
            'signal_card',
            emoji=emoji,
            symbol=html.escape(signal['symbol']),
            signal=format_signal_label(signal['signal'], lang),
            confidence=signal['confidence'],
            price=signal['price'],
            new_line=new_line,
            rsi=signal['rsi'],
            macd=signal['macd'],
            sentiment=format_sentiment_label(signal['trader_sentiment']['sentiment'], lang),
            sent_conf=signal['trader_sentiment']['confidence'],
            ml_signal=format_signal_label(signal['ml_signal'], lang),
            ml_conf=signal['ml_confidence'],
            patterns=patterns_text,
            reasoning="\n".join(reasoning_lines),
            time=utc_now().strftime('%H:%M:%S'),
        )

    # --- Manual coin addition (coins outside the default list) ---

    def add_custom_coins_for_user(self, user_id: int, raw_text: str) -> Dict[str, Any]:
        """
        Validates tickers against live Binance data and adds tradable USDT pairs
        to the user's personal coin list (My Coins).
        """
        symbols, invalid = parse_coin_symbols(raw_text, limit=Config.MAX_COINS_PER_ADD)
        result: Dict[str, Any] = {'added': [], 'existing': [], 'not_found': list(invalid), 'error': False}
        if not symbols:
            return result

        tickers = self.binance_api.get_all_24hr_tickers()
        if not tickers:
            result['error'] = True
            return result

        user_coins = set(self.database.get_user_subscribed_coins(user_id))
        for sym in symbols:
            resolved_sym = sym
            ticker = tickers.get(resolved_sym)
            if (not ticker or ticker.get('price', 0.0) <= 0 or ticker.get('count', 0) <= 0) and not sym.startswith('1000'):
                alt_sym = f"1000{sym}"
                alt_ticker = tickers.get(alt_sym)
                if alt_ticker and alt_ticker.get('price', 0.0) > 0 and alt_ticker.get('count', 0) > 0:
                    resolved_sym = alt_sym
                    ticker = alt_ticker
            if not ticker or ticker.get('price', 0.0) <= 0 or ticker.get('count', 0) <= 0:
                result['not_found'].append(sym)
                continue
            if resolved_sym in user_coins:
                if resolved_sym not in result['existing']:
                    result['existing'].append(resolved_sym)
                continue
            self.database.register_custom_coin(
                resolved_sym,
                resolved_sym[:-4],
                current_price=ticker.get('price', 0.0),
                volume_24h_quote=ticker.get('quote_volume', 0.0),
            )
            self.database.subscribe_user_to_coin(user_id, resolved_sym)
            user_coins.add(resolved_sym)
            result['added'].append(resolved_sym)
        return result

    @staticmethod
    def format_add_coins_result(result: Dict[str, Any], lang: str = DEFAULT_LANGUAGE) -> str:
        if result.get('error'):
            return tr(lang, 'add_coin_error')
        added, existing, not_found = result['added'], result['existing'], result['not_found']
        if not (added or existing or not_found):
            return tr(lang, 'add_coin_none')
        lines = [tr(lang, 'add_coin_result_hdr') + "\n"]
        if added:
            lines.append(tr(lang, 'add_coin_added', symbols=', '.join(added)))
        if existing:
            lines.append(tr(lang, 'add_coin_existing', symbols=', '.join(existing)))
        if not_found:
            lines.append(tr(lang, 'add_coin_not_found', symbols=html.escape(', '.join(not_found))))
        if added:
            lines.append("\n" + tr(lang, 'add_coin_footer'))
        return "\n".join(lines)

    async def _process_add_coins(self, message: Message, raw_input: str, lang: str):
        status_msg = await message.answer(tr(lang, 'add_coin_checking'))
        result = await asyncio.to_thread(self.add_custom_coins_for_user, message.from_user.id, raw_input)
        await self._safe_edit_text(
            status_msg,
            self.format_add_coins_result(result, lang),
            reply_markup=self.get_add_coins_result_keyboard(result['added'], lang),
        )

    async def build_user_report(self, user: UserSettings) -> str:
        lang = user.language
        user_coins = self.database.get_user_subscribed_coins(user.user_id)
        if user_coins:
            symbols = user_coins[:10]
            scope_label = tr(lang, 'report_scope_user', count=len(user_coins))
        else:
            symbols = self.database.get_general_symbols()[:8]
            scope_label = tr(lang, 'report_scope_top')

        stats = await asyncio.to_thread(self.binance_api.get_multiple_24hr_stats, symbols)

        lines = [
            tr(lang, 'report_title'),
            tr(lang, 'report_subtitle', interval=format_interval(user.report_interval_minutes, lang), scope=scope_label) + "\n",
        ]

        for sym in symbols:
            sig = await asyncio.to_thread(self.signal_generator.generate_enhanced_signal, sym, '1h')
            ticker = stats.get(sym, {})
            change = ticker.get('change', 0.0)
            change_emoji = "🟢" if change >= 0 else "🔴"

            if 'error' in sig:
                price = ticker.get('price', 0.0)
                lines.append(f"{change_emoji} <b>{sym}</b>: ${price:,.4f} ({change:+.2f}%)")
                continue

            sig_emoji = "🟢" if sig['signal'] == 'BUY' else "🔴" if sig['signal'] == 'SELL' else "🟡"
            new_badge = "[NEW] " if sig.get('is_new_listing') else ""
            lines.append(
                f"{sig_emoji} {new_badge}<b>{sym}</b> | <b>{format_signal_label(sig['signal'], lang)}</b> "
                f"({sig['confidence']}) | ${sig['price']:,.4f} ({change:+.2f}%) | RSI: {sig['rsi']}"
            )

        top_new = [c for c in self.database.get_new_coins(limit=5) if c.potential_score >= 55.0][:3]
        if top_new:
            lines.append("\n" + tr(lang, 'report_new_listings'))
            for c in top_new:
                lines.append(tr(lang, 'report_new_line', symbol=c.symbol, score=c.potential_score, price=c.current_price))

        active_sources = self.database.get_information_sources(statuses=['active'])[:3]
        if active_sources:
            lines.append("\n" + tr(lang, 'report_top_sources'))
            for src in active_sources:
                lines.append(tr(
                    lang,
                    'report_src_line',
                    name=html.escape(src.name),
                    rel=src.relevance_score,
                    acc=src.accuracy_rate * 100.0,
                ))

        lines.append(f"\n{utc_now().strftime('%Y-%m-%d %H:%M')} UTC")
        return "\n".join(lines)

    # --- Handlers ---

    def setup_handlers(self):
        # --- /start (first-launch English language picker -> localized experience) ---

        @self.dp.message(CommandStart())
        async def cmd_start(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            if not user.language_selected:
                await message.answer(
                    tr(DEFAULT_LANGUAGE, 'lang_choose_first'),
                    reply_markup=self.get_language_keyboard(current_lang=DEFAULT_LANGUAGE, is_initial=True),
                )
                return

            lang = user.language
            await message.answer(
                tr(lang, 'welcome', interval=format_interval(user.report_interval_minutes, lang)),
                reply_markup=self.get_main_keyboard(lang),
            )

        # --- /help and /cancel ---

        @self.dp.message(Command("help"))
        async def cmd_help(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            await message.answer(tr(user.language, 'help_text'), reply_markup=self.get_main_keyboard(user.language))

        @self.dp.message(Command("cancel"))
        async def cmd_cancel(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            await message.answer(tr(user.language, 'cancelled'), reply_markup=self.get_main_keyboard(user.language))

        @self.dp.callback_query(F.data == "cancel_fsm")
        async def cb_cancel_fsm(callback: types.CallbackQuery, state: FSMContext):
            await state.clear()
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(callback.message, tr(lang, 'cancelled'))
            await callback.answer()

        # --- Language selection (initial & anytime) ---

        @self.dp.message(Command("language", "lang"))
        @self.dp.message(MenuButtonFilter('btn_language'))
        async def cmd_language_menu(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            await message.answer(
                tr(lang, 'lang_choose_menu', current_lang=get_language_label(lang)),
                reply_markup=self.get_language_keyboard(current_lang=lang, is_initial=False),
            )

        @self.dp.callback_query(F.data == "open_language")
        async def cb_open_language(callback: types.CallbackQuery):
            user = self.database.ensure_user(callback.from_user.id, callback.from_user.username)
            lang = user.language
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'lang_choose_menu', current_lang=get_language_label(lang)),
                reply_markup=self.get_language_keyboard(current_lang=lang, is_initial=False),
            )
            await callback.answer()

        @self.dp.callback_query(F.data.startswith("lang_init_"))
        async def cb_lang_initial(callback: types.CallbackQuery):
            chosen = callback.data.split('_', 2)[2]
            lang = self.database.set_user_language(callback.from_user.id, chosen, callback.from_user.username)
            user = self.database.get_user_settings(callback.from_user.id)
            lang_name = get_language_label(lang)

            await self._safe_edit_text(callback.message, tr(lang, 'lang_updated_msg', lang_name=lang_name))
            await callback.message.answer(
                tr(lang, 'welcome', interval=format_interval(user.report_interval_minutes, lang)),
                reply_markup=self.get_main_keyboard(lang),
            )
            await callback.answer(tr(lang, 'lang_updated_toast', lang_name=lang_name))

        @self.dp.callback_query(F.data.startswith("lang_set_"))
        async def cb_lang_change(callback: types.CallbackQuery):
            chosen = callback.data.split('_', 2)[2]
            lang = self.database.set_user_language(callback.from_user.id, chosen, callback.from_user.username)
            lang_name = get_language_label(lang)

            await self._safe_edit_text(
                callback.message,
                tr(lang, 'lang_choose_menu', current_lang=lang_name),
                reply_markup=self.get_language_keyboard(current_lang=lang, is_initial=False),
            )
            await callback.message.answer(
                tr(lang, 'lang_updated_msg', lang_name=lang_name),
                reply_markup=self.get_main_keyboard(lang),
            )
            await callback.answer(tr(lang, 'lang_updated_toast', lang_name=lang_name))

        # --- Report interval configuration ---

        @self.dp.message(Command("interval"))
        async def cmd_interval_command(message: Message, state: FSMContext):
            await state.clear()
            parts = (message.text or '').split(maxsplit=1)
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            if len(parts) < 2:
                await message.answer(
                    f"{tr(lang, 'interval_title')}\n\n"
                    f"{tr(lang, 'interval_current', interval=format_interval(user.report_interval_minutes, lang))}\n"
                    f"{tr(lang, 'interval_cmd_hint')}",
                    reply_markup=self.get_interval_keyboard(user.report_interval_minutes, lang),
                )
                return

            parsed = parse_interval_input(parts[1])
            if parsed is None:
                await message.answer(tr(lang, 'interval_invalid'))
                return

            saved = self.database.set_user_report_interval(message.from_user.id, parsed, message.from_user.username)
            await message.answer(
                tr(
                    lang,
                    'interval_saved',
                    interval=format_interval(saved, lang),
                    min_min=Config.MIN_REPORT_INTERVAL_MINUTES,
                    unit_min=tr(lang, 'unit_min'),
                    max_str=format_interval(Config.MAX_REPORT_INTERVAL_MINUTES, lang),
                ),
                reply_markup=self.get_interval_keyboard(saved, lang),
            )

        @self.dp.message(MenuButtonFilter('btn_interval'))
        async def cmd_interval_menu(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            next_info = tr(lang, 'interval_next_active' if user.subscribed else 'interval_next_inactive')
            if user.subscribed and user.last_report_at:
                next_dt = user.last_report_at + timedelta(minutes=user.report_interval_minutes)
                next_info = next_dt.strftime('%Y-%m-%d %H:%M UTC')

            await message.answer(
                tr(lang, 'interval_menu_body', interval=format_interval(user.report_interval_minutes, lang), next_info=next_info),
                reply_markup=self.get_interval_keyboard(user.report_interval_minutes, lang),
            )

        @self.dp.callback_query(F.data == "open_interval")
        async def cb_open_interval(callback: types.CallbackQuery):
            user = self.database.ensure_user(callback.from_user.id, callback.from_user.username)
            lang = user.language
            await self._safe_edit_text(
                callback.message,
                f"{tr(lang, 'interval_title')}\n\n{tr(lang, 'interval_current', interval=format_interval(user.report_interval_minutes, lang))}",
                reply_markup=self.get_interval_keyboard(user.report_interval_minutes, lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data.startswith("interval_set_"))
        async def cb_set_interval(callback: types.CallbackQuery):
            minutes = int(callback.data.split('_')[2])
            saved = self.database.set_user_report_interval(callback.from_user.id, minutes, callback.from_user.username)
            lang = self.database.get_user_language(callback.from_user.id)
            interval_str = format_interval(saved, lang)
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'interval_updated', interval=interval_str),
                reply_markup=self.get_interval_keyboard(saved, lang),
            )
            await callback.answer(tr(lang, 'interval_toast', interval=interval_str))

        @self.dp.callback_query(F.data == "interval_custom")
        async def cb_custom_interval(callback: types.CallbackQuery, state: FSMContext):
            lang = self.database.get_user_language(callback.from_user.id)
            await state.set_state(BotStates.waiting_custom_interval)
            await self._safe_edit_text(
                callback.message,
                tr(
                    lang,
                    'interval_custom_prompt',
                    min_min=Config.MIN_REPORT_INTERVAL_MINUTES,
                    unit_min=tr(lang, 'unit_min'),
                    max_str=format_interval(Config.MAX_REPORT_INTERVAL_MINUTES, lang),
                ),
                reply_markup=self.get_cancel_keyboard(lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data == "report_now")
        async def cb_report_now(callback: types.CallbackQuery):
            user = self.database.ensure_user(callback.from_user.id, callback.from_user.username)
            await callback.answer(tr(user.language, 'report_generating'))
            report = await self.build_user_report(user)
            await self._send_long_message(callback.message.chat.id, report)

        # --- Manual coin addition ---

        @self.dp.message(Command("add_coin", "add_coins"))
        async def cmd_add_coin(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            parts = (message.text or '').split(maxsplit=1)
            if len(parts) < 2:
                await state.set_state(BotStates.waiting_add_coin)
                await message.answer(
                    tr(lang, 'add_coin_prompt', max=Config.MAX_COINS_PER_ADD),
                    reply_markup=self.get_cancel_keyboard(lang),
                )
                return
            await self._process_add_coins(message, parts[1], lang)

        @self.dp.callback_query(F.data == "coin_add")
        async def cb_coin_add(callback: types.CallbackQuery, state: FSMContext):
            lang = self.database.get_user_language(callback.from_user.id)
            await state.set_state(BotStates.waiting_add_coin)
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'add_coin_prompt', max=Config.MAX_COINS_PER_ADD),
                reply_markup=self.get_cancel_keyboard(lang),
            )
            await callback.answer()

        # --- New Coins (discovery, potential analysis, general list, user coin sub) ---

        @self.dp.message(MenuButtonFilter('btn_new_coins'))
        async def cmd_new_coins(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            new_coins = self.database.get_new_coins(limit=60)
            if not new_coins:
                await message.answer(
                    tr(lang, 'newcoins_empty'),
                    reply_markup=self.get_new_coins_keyboard(0, user.user_id, lang),
                )
                return

            await message.answer(
                tr(lang, 'newcoins_header', count=len(new_coins)),
                reply_markup=self.get_new_coins_keyboard(0, user.user_id, lang),
            )

        @self.dp.callback_query(F.data.startswith("newcoins_page_"))
        async def cb_newcoins_page(callback: types.CallbackQuery):
            page = int(callback.data.split('_')[2])
            lang = self.database.get_user_language(callback.from_user.id)
            new_coins = self.database.get_new_coins(limit=60)
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'newcoins_page_header', count=len(new_coins)),
                reply_markup=self.get_new_coins_keyboard(page, callback.from_user.id, lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data == "newcoins_scan")
        async def cb_newcoins_scan(callback: types.CallbackQuery):
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(callback.message, tr(lang, 'newcoins_scanning'))
            await callback.answer()
            discovered = await asyncio.to_thread(self.new_coin_analyzer.discover_and_analyze_new_coins)
            all_new = self.database.get_new_coins(limit=60)
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'newcoins_scan_done', discovered=len(discovered), total=len(all_new)),
                reply_markup=self.get_new_coins_keyboard(0, callback.from_user.id, lang),
            )

        @self.dp.callback_query(F.data.startswith("newcoin_"))
        async def cb_newcoin_detail(callback: types.CallbackQuery):
            symbol = callback.data.split('_', 1)[1]
            lang = self.database.get_user_language(callback.from_user.id)
            coin = self.database.get_coin(symbol)
            if not coin:
                await callback.answer(tr(lang, 'coin_not_found'), show_alert=True)
                return
            await self._safe_edit_text(
                callback.message,
                self.format_new_coin_card(coin, callback.from_user.id, lang),
                reply_markup=self.get_coin_action_keyboard(symbol, callback.from_user.id, context='n', lang=lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data.startswith("toggle_gen_"))
        async def cb_toggle_general_list(callback: types.CallbackQuery):
            symbol = callback.data.split('_', 2)[2]
            lang = self.database.get_user_language(callback.from_user.id)
            coin = self.database.get_coin(symbol)
            if not coin:
                await callback.answer(tr(lang, 'coin_not_found'), show_alert=True)
                return
            new_state = not coin.in_general_list
            self.database.set_coin_in_general_list(symbol, new_state)
            updated = self.database.get_coin(symbol)
            await self._safe_edit_text(
                callback.message,
                self.format_new_coin_card(updated, callback.from_user.id, lang),
                reply_markup=self.get_coin_action_keyboard(symbol, callback.from_user.id, context='n', lang=lang),
            )
            await callback.answer(tr(lang, 'toast_added_general' if new_state else 'toast_removed_general'))

        @self.dp.callback_query(F.data.startswith("toggle_sub_"))
        async def cb_toggle_coin_sub(callback: types.CallbackQuery):
            parts = callback.data.split('_')
            symbol = parts[2]
            ctx = parts[3] if len(parts) > 3 else 'n'
            page = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
            lang = self.database.get_user_language(callback.from_user.id)

            now_sub = self.database.toggle_user_coin_subscription(callback.from_user.id, symbol)
            if ctx == 'm':
                user_coins = self.database.get_user_subscribed_coins(callback.from_user.id)
                await self._safe_edit_text(
                    callback.message,
                    tr(lang, 'my_coins_header', count=len(user_coins)),
                    reply_markup=self.get_paginated_symbols_keyboard('mycoin', page, callback.from_user.id, lang),
                )
            elif ctx == 'n':
                coin = self.database.get_coin(symbol)
                if coin:
                    await self._safe_edit_text(
                        callback.message,
                        self.format_new_coin_card(coin, callback.from_user.id, lang),
                        reply_markup=self.get_coin_action_keyboard(symbol, callback.from_user.id, context='n', lang=lang),
                    )
            else:
                await self._safe_edit_markup(
                    callback.message,
                    reply_markup=self.get_coin_action_keyboard(symbol, callback.from_user.id, context=ctx, lang=lang),
                )
            await callback.answer(tr(lang, 'toast_sub_coin_on' if now_sub else 'toast_sub_coin_off', symbol=symbol))

        # --- AI Information Sources ---

        @self.dp.message(MenuButtonFilter('btn_sources'))
        async def cmd_sources(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            await message.answer(self.format_sources_dashboard(lang), reply_markup=self.get_sources_keyboard(lang))

        @self.dp.message(Command("add_source"))
        async def cmd_add_source(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            parts = (message.text or '').split(maxsplit=1)
            if len(parts) < 2:
                await message.answer(tr(lang, 'add_source_usage'))
                return
            await self._process_new_source_submission(message, parts[1], lang)

        @self.dp.message(Command("analyze_post"))
        async def cmd_analyze_post(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            parts = (message.text or '').split(maxsplit=2)
            if len(parts) < 3:
                await message.answer(tr(lang, 'analyze_post_usage'))
                return
            source_raw, post_text = parts[1], parts[2]
            status_msg = await message.answer(tr(lang, 'analyze_post_loading', source=html.escape(source_raw)))
            source, claims = await self.source_manager.ingest_manual_post(source_raw, post_text, summary_lang=lang)
            decisions = await asyncio.to_thread(self.source_manager.evaluate_and_reconcile_sources)
            refreshed = self.database.get_information_source_by_name(source.name) or source

            lines = [tr(lang, 'analyze_post_hdr', name=html.escape(refreshed.name)) + "\n"]
            if not claims:
                lines.append(tr(lang, 'analyze_post_none'))
            else:
                for c in claims:
                    verdict_key = (
                        'verdict_in_margin' if c.within_margin is True
                        else 'verdict_out_margin' if c.within_margin is False
                        else 'verdict_pending'
                    )
                    rendered_notes = format_claim_notes(c.verification_notes, lang) or c.ai_summary
                    lines.append(
                        f"• <b>{c.symbol}</b> {format_signal_label(c.claimed_direction, lang)} — {tr(lang, verdict_key)}\n"
                        f"  <i>{html.escape(rendered_notes)}</i>"
                    )

            lines.append(
                "\n" + tr(
                    lang,
                    'analyze_post_footer',
                    rel=refreshed.relevance_score,
                    status=format_source_status(refreshed.status, lang),
                    verified=refreshed.verified_claims,
                )
            )
            for d in decisions:
                lines.append(
                    "\n" + tr(
                        lang,
                        'decision_line',
                        dtype=format_decision_type(d.decision_type, lang),
                        reason=html.escape(format_decision_reason(d.reason, lang)),
                    )
                )
            await self._safe_edit_text(status_msg, "\n".join(lines), reply_markup=self.get_sources_keyboard(lang))

        @self.dp.callback_query(F.data == "src_add")
        async def cb_src_add(callback: types.CallbackQuery, state: FSMContext):
            lang = self.database.get_user_language(callback.from_user.id)
            await state.set_state(BotStates.waiting_new_source)
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'src_add_prompt'),
                reply_markup=self.get_cancel_keyboard(lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data == "src_eval")
        async def cb_src_eval(callback: types.CallbackQuery):
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(callback.message, tr(lang, 'src_eval_loading'))
            await callback.answer()
            summary = await self.source_manager.run_full_source_cycle()
            extra = tr(
                lang,
                'src_eval_done',
                checked=summary['checked_sources'],
                claims=summary['new_claims'],
                decisions=len(summary['decisions']),
            ) + "\n\n"
            await self._safe_edit_text(
                callback.message,
                extra + self.format_sources_dashboard(lang),
                reply_markup=self.get_sources_keyboard(lang),
            )

        @self.dp.callback_query(F.data == "src_decisions")
        async def cb_src_decisions(callback: types.CallbackQuery):
            lang = self.database.get_user_language(callback.from_user.id)
            decisions = self.database.get_recent_source_decisions(limit=10)
            if not decisions:
                text = tr(lang, 'decisions_empty')
            else:
                lines = [tr(lang, 'decisions_hdr') + "\n"]
                for d in decisions:
                    ts = d.created_at.strftime('%d.%m %H:%M')
                    reason = format_decision_reason(d.reason, lang)
                    lines.append(
                        f"• <b>[{format_decision_type(d.decision_type, lang)}]</b> ({ts})\n{html.escape(reason)}\n"
                    )
                text = "\n".join(lines)

            kb = InlineKeyboardMarkup(inline_keyboard=[
                [InlineKeyboardButton(text=tr(lang, 'btn_to_sources'), callback_data="src_back")]
            ])
            await self._safe_edit_text(callback.message, text, reply_markup=kb)
            await callback.answer()

        @self.dp.callback_query(F.data == "src_back")
        async def cb_src_back(callback: types.CallbackQuery):
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(
                callback.message,
                self.format_sources_dashboard(lang),
                reply_markup=self.get_sources_keyboard(lang),
            )
            await callback.answer()

        # --- General coin pagination ---

        @self.dp.callback_query(F.data.startswith("page_"))
        async def cb_page_symbols(callback: types.CallbackQuery):
            _, section, page_str = callback.data.split('_')
            page = int(page_str)
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_markup(
                callback.message,
                reply_markup=self.get_paginated_symbols_keyboard(section, page, callback.from_user.id, lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data == "noop")
        async def cb_noop(callback: types.CallbackQuery):
            await callback.answer()

        # --- Enhanced AI Signals ---

        @self.dp.message(MenuButtonFilter('btn_signals'))
        async def cmd_enhanced_signals(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            await message.answer(
                tr(lang, 'signals_choose'),
                reply_markup=self.get_paginated_symbols_keyboard("enhanced", 0, user.user_id, lang),
            )

        @self.dp.callback_query(F.data.startswith("enhanced_"))
        async def handle_enhanced_callback(callback: types.CallbackQuery):
            symbol = callback.data.split('_', 1)[1]
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(callback.message, tr(lang, 'analyzing_coin', symbol=symbol))
            await callback.answer()

            signal = await asyncio.to_thread(self.signal_generator.generate_enhanced_signal, symbol, '1h')
            if 'error' in signal:
                reason = tr(lang, signal['error_code']) if signal.get('error_code') else str(signal['error'])
                await self._safe_edit_text(
                    callback.message,
                    tr(lang, 'signal_error', symbol=symbol, error=html.escape(reason)),
                )
                return

            await self._safe_edit_text(
                callback.message,
                self.format_enhanced_signal_card(signal, lang),
                reply_markup=self.get_coin_action_keyboard(symbol, callback.from_user.id, context='e', lang=lang),
            )

        # --- Trader Analysis ---

        @self.dp.message(MenuButtonFilter('btn_traders'))
        async def cmd_trader_analysis(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            active_sources = self.database.get_information_sources(statuses=['active'])
            recent_signals = self.database.get_recent_trader_signals(12, active_sources_only=bool(active_sources))

            if not recent_signals:
                await message.answer(tr(lang, 'traders_empty'))
                return

            symbol_stats: Dict[str, Dict[str, int]] = {}
            for sig in recent_signals:
                bucket = symbol_stats.setdefault(sig.symbol, {'buy': 0, 'sell': 0, 'hold': 0, 'total': 0})
                key = sig.signal_type.lower()
                if key in bucket:
                    bucket[key] += 1
                bucket['total'] += 1

            lines = [tr(lang, 'traders_header') + "\n"]
            sorted_symbols = sorted(symbol_stats.items(), key=lambda x: x[1]['total'], reverse=True)
            for symbol, st in sorted_symbols[:20]:
                buy_ratio = st['buy'] / st['total'] if st['total'] > 0 else 0.0
                sent_key = 'traders_bulls' if buy_ratio > 0.6 else 'traders_bears' if buy_ratio < 0.4 else 'traders_neutral'
                lines.append(
                    f"<b>{symbol}</b> — {tr(lang, sent_key)} | +{st['buy']} / -{st['sell']} ({st['total']})"
                )

            await message.answer("\n".join(lines))

        # --- Prices ---

        @self.dp.message(MenuButtonFilter('btn_prices'))
        async def cmd_prices(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            await message.answer(
                tr(lang, 'prices_choose'),
                reply_markup=self.get_paginated_symbols_keyboard("price", 0, user.user_id, lang),
            )

        @self.dp.callback_query(F.data.startswith("price_"))
        async def handle_price_callback(callback: types.CallbackQuery):
            symbol = callback.data.split('_', 1)[1]
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(callback.message, tr(lang, 'price_loading', symbol=symbol))
            await callback.answer()

            stats = await asyncio.to_thread(self.binance_api.get_24hr_ticker, symbol)
            if not isinstance(stats, dict) or 'error' in stats:
                await self._safe_edit_text(callback.message, tr(lang, 'price_error'))
                return

            price = float(stats.get('lastPrice', 0))
            change = float(stats.get('priceChangePercent', 0))
            quote_vol = float(stats.get('quoteVolume', 0))
            high = float(stats.get('highPrice', 0))
            low = float(stats.get('lowPrice', 0))

            text = tr(
                lang,
                'price_card',
                symbol=symbol,
                price=price,
                change_emoji="🟢" if change >= 0 else "🔴",
                change=change,
                quote_vol=quote_vol,
                high=high,
                low=low,
                time=utc_now().strftime('%H:%M:%S'),
            )
            await self._safe_edit_text(
                callback.message,
                text,
                reply_markup=self.get_coin_action_keyboard(symbol, callback.from_user.id, context='p', lang=lang),
            )

        # --- Market Statistics ---

        @self.dp.message(MenuButtonFilter('btn_stats'))
        async def cmd_stats(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            await message.answer(tr(lang, 'stats_loading'))
            try:
                coins = self.database.get_general_coins()
                symbols_to_check = [c.symbol for c in coins]
                new_set = {c.symbol for c in coins if c.is_new_listing}
                stats = await asyncio.to_thread(self.binance_api.get_multiple_24hr_stats, symbols_to_check)
                if not stats:
                    await message.answer(tr(lang, 'stats_error'))
                    return

                vol_lbl = tr(lang, 'stats_vol')
                lines = [tr(lang, 'stats_header', count=len(stats)) + "\n"]
                for i, (symbol, data) in enumerate(stats.items()):
                    change_emoji = "🟢" if data['change'] >= 0 else "🔴"
                    badge = "[NEW] " if symbol in new_set else ""
                    lines.append(
                        f"{change_emoji} {badge}<b>{symbol}</b> — ${data['price']:,.6g} ({data['change']:+.2f}%) | "
                        f"{vol_lbl}: ${data.get('quote_volume', data['volume']):,.0f}"
                    )
                    if (i + 1) % 10 == 0:
                        lines.append("───────")

                lines.append(f"\n{tr(lang, 'stats_updated')}: {utc_now().strftime('%H:%M:%S')} UTC")
                await self._send_long_message(message.chat.id, "\n".join(lines))
            except Exception as e:
                logger.error("Error getting stats: %s", str(e))
                await message.answer(tr(lang, 'stats_error'))

        # --- Subscription & My Coins ---

        @self.dp.message(MenuButtonFilter('btn_subscription'))
        async def cmd_subscribe(message: Message, state: FSMContext):
            await state.clear()
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            lang = user.language
            user_coins = self.database.get_user_subscribed_coins(user.user_id)
            coins_preview = (
                ", ".join(user_coins[:8]) + ("..." if len(user_coins) > 8 else "")
                if user_coins
                else tr(lang, 'sub_all_general')
            )

            text = tr(
                lang,
                'sub_menu',
                status=tr(lang, 'sub_status_on' if user.subscribed else 'sub_status_off'),
                interval=format_interval(user.report_interval_minutes, lang),
                count=len(user_coins),
                coins=html.escape(coins_preview),
            )
            keyboard = InlineKeyboardMarkup(inline_keyboard=[
                [
                    InlineKeyboardButton(text=tr(lang, 'btn_subscribe'), callback_data="subscribe_yes"),
                    InlineKeyboardButton(text=tr(lang, 'btn_unsubscribe'), callback_data="subscribe_no"),
                ],
                [
                    InlineKeyboardButton(text=tr(lang, 'btn_interval'), callback_data="open_interval"),
                    InlineKeyboardButton(text=tr(lang, 'btn_my_coins'), callback_data="my_coins_0"),
                ],
                [
                    InlineKeyboardButton(text=tr(lang, 'btn_change_lang'), callback_data="open_language"),
                ],
            ])
            await message.answer(text, reply_markup=keyboard)

        @self.dp.callback_query(F.data.startswith("subscribe_"))
        async def handle_subscription_callback(callback: types.CallbackQuery):
            action = callback.data.split('_')[1]
            user_id = callback.from_user.id
            user = self.database.ensure_user(user_id, callback.from_user.username)
            lang = user.language

            if action == 'yes':
                self.database.set_user_subscription(user_id, True, callback.from_user.username)
                self.monitoring_state.user_subscriptions.add(user_id)
                user = self.database.get_user_settings(user_id)
                await self._safe_edit_text(
                    callback.message,
                    tr(lang, 'sub_activated', interval=format_interval(user.report_interval_minutes, lang)),
                    reply_markup=InlineKeyboardMarkup(inline_keyboard=[
                        [
                            InlineKeyboardButton(text=tr(lang, 'btn_change_interval'), callback_data="open_interval"),
                            InlineKeyboardButton(text=tr(lang, 'btn_select_coins'), callback_data="my_coins_0"),
                        ]
                    ]),
                )
            else:
                self.database.set_user_subscription(user_id, False, callback.from_user.username)
                self.monitoring_state.user_subscriptions.discard(user_id)
                await self._safe_edit_text(callback.message, tr(lang, 'sub_deactivated'))
            await callback.answer()

        @self.dp.callback_query(F.data.startswith("my_coins_"))
        async def cb_my_coins(callback: types.CallbackQuery):
            page = int(callback.data.split('_')[2])
            lang = self.database.get_user_language(callback.from_user.id)
            user_coins = self.database.get_user_subscribed_coins(callback.from_user.id)
            await self._safe_edit_text(
                callback.message,
                tr(lang, 'my_coins_header', count=len(user_coins)),
                reply_markup=self.get_paginated_symbols_keyboard('mycoin', page, callback.from_user.id, lang),
            )
            await callback.answer()

        @self.dp.callback_query(F.data == "back_main")
        async def handle_back_main(callback: types.CallbackQuery):
            lang = self.database.get_user_language(callback.from_user.id)
            await self._safe_edit_text(callback.message, tr(lang, 'returning_main'))
            await callback.message.answer(tr(lang, 'choose_section'), reply_markup=self.get_main_keyboard(lang))
            await callback.answer()

        # --- FSM input handlers (registered AFTER all menu buttons & commands so menus always work!) ---

        @self.dp.message(BotStates.waiting_custom_interval)
        async def handle_custom_interval_input(message: Message, state: FSMContext):
            lang = self.database.get_user_language(message.from_user.id)
            parsed = parse_interval_input(message.text or '')
            if parsed is None:
                await message.answer(tr(lang, 'interval_invalid'), reply_markup=self.get_cancel_keyboard(lang))
                return
            await state.clear()
            saved = self.database.set_user_report_interval(message.from_user.id, parsed, message.from_user.username)
            await message.answer(
                tr(lang, 'interval_custom_saved', interval=format_interval(saved, lang)),
                reply_markup=self.get_interval_keyboard(saved, lang),
            )

        @self.dp.message(BotStates.waiting_new_source)
        async def handle_new_source_input(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.get_user_language(message.from_user.id)
            await self._process_new_source_submission(message, message.text or '', lang)

        @self.dp.message(BotStates.waiting_add_coin)
        async def handle_add_coin_input(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.get_user_language(message.from_user.id)
            await self._process_add_coins(message, message.text or '', lang)

        @self.dp.message()
        async def handle_unknown(message: Message):
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            if not user.language_selected:
                await message.answer(
                    tr(DEFAULT_LANGUAGE, 'lang_choose_first'),
                    reply_markup=self.get_language_keyboard(current_lang=DEFAULT_LANGUAGE, is_initial=True),
                )
                return
            await message.answer(tr(user.language, 'unknown_command'), reply_markup=self.get_main_keyboard(user.language))

    async def _process_new_source_submission(self, message: Message, raw_input: str, lang: str):
        normalized = normalize_telegram_source(raw_input)
        if not normalized:
            await message.answer(tr(lang, 'add_source_invalid'))
            return
        name, url = normalized
        source = self.database.add_information_source(name, 'telegram_channel', url, status='candidate')
        status_msg = await message.answer(tr(lang, 'add_source_loading', name=html.escape(name)))

        added_claims = await self.source_manager.ingest_source_posts(source, limit=20)
        decisions = await asyncio.to_thread(self.source_manager.evaluate_and_reconcile_sources)
        refreshed = self.database.get_information_source_by_name(name) or source

        lines = [
            tr(lang, 'add_source_result_hdr', name=html.escape(refreshed.name)) + "\n",
            tr(
                lang,
                'add_source_stats',
                added=added_claims,
                verified=refreshed.verified_claims,
                acc=refreshed.accuracy_rate * 100.0,
                err=refreshed.avg_price_error_pct,
                rel=refreshed.relevance_score,
                status=format_source_status(refreshed.status, lang),
            ),
        ]
        if decisions:
            lines.append("\n" + tr(lang, 'add_source_decisions_hdr'))
            for d in decisions:
                lines.append(
                    f"• [{format_decision_type(d.decision_type, lang)}] "
                    f"{html.escape(format_decision_reason(d.reason, lang))}"
                )
        elif refreshed.verified_claims < Config._SOURCE_MIN_VERIFIED_CLAIMS:
            lines.append("\n" + tr(lang, 'add_source_need_more', min_req=Config._SOURCE_MIN_VERIFIED_CLAIMS))

        await self._safe_edit_text(status_msg, "\n".join(lines), reply_markup=self.get_sources_keyboard(lang))

    # --- Background services (all outbound messages localized per recipient user!) ---

    async def start_scheduled_reports(self):
        while True:
            try:
                due_users = self.database.get_due_report_users()
                for user in due_users:
                    try:
                        report_text = await self.build_user_report(user)
                        await self._send_long_message(user.user_id, report_text)
                        self.database.mark_user_report_sent(user.user_id)
                        await asyncio.sleep(0.2)
                    except Exception as e:
                        logger.error("Error sending scheduled report to %s: %s", user.user_id, str(e))
                await asyncio.sleep(Config.REPORT_SCHEDULER_TICK)
            except Exception as e:
                logger.error("Scheduled report loop error: %s", str(e))
                await asyncio.sleep(60)

    async def start_source_monitoring(self):
        while True:
            try:
                summary = await self.source_manager.run_full_source_cycle()
                if summary['decisions']:
                    logger.info("AI source evaluation made %d decisions", len(summary['decisions']))
                await asyncio.sleep(Config.CHANNEL_MONITORING_INTERVAL)
            except Exception as e:
                logger.error("Source monitoring error: %s", str(e))
                await asyncio.sleep(120)

    async def start_new_coin_monitoring(self):
        while True:
            try:
                discovered = await asyncio.to_thread(self.new_coin_analyzer.discover_and_analyze_new_coins)
                for coin in discovered:
                    if coin.potential_score >= Config.NEW_COIN_AUTO_ADD_SCORE:
                        await self.send_new_coin_alert(coin)
                await asyncio.sleep(Config.NEW_LISTING_SCAN_INTERVAL)
            except Exception as e:
                logger.error("New coin monitoring error: %s", str(e))
                await asyncio.sleep(300)

    async def send_new_coin_alert(self, coin: CoinInfo):
        subscribers = self.database.get_subscribed_users()
        for user in subscribers:
            try:
                lang = user.language
                await self.bot.send_message(
                    user.user_id,
                    self.format_new_coin_card(coin, user.user_id, lang),
                    reply_markup=self.get_coin_action_keyboard(coin.symbol, user.user_id, context='n', lang=lang),
                )
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error("Error sending new coin alert to %s: %s", user.user_id, str(e))

    def should_emit_pattern_alert(self, pattern: PatternSignal, now: Optional[datetime] = None) -> bool:
        current = now or utc_now()
        key = (pattern.symbol.upper(), pattern.pattern_type, pattern.timeframe)
        last_sent = self.monitoring_state.pattern_cooldowns.get(key)
        if last_sent and (current - last_sent).total_seconds() < Config.PATTERN_ALERT_COOLDOWN_SECONDS:
            return False
        if self.database.was_pattern_recently_saved(
            pattern.symbol, pattern.pattern_type, pattern.timeframe, Config.PATTERN_ALERT_COOLDOWN_SECONDS
        ):
            self.monitoring_state.pattern_cooldowns[key] = current
            return False
        self.monitoring_state.pattern_cooldowns[key] = current
        return True

    def should_emit_price_alert(
        self,
        symbol: str,
        current_price: float,
        change_pct: float,
        now: Optional[datetime] = None,
    ) -> bool:
        if abs(change_pct) < Config.PRICE_ALERT_THRESHOLD * 100:
            return False
        current = now or utc_now()
        direction = 'UP' if change_pct > 0 else 'DOWN'
        key = (symbol.upper(), direction)
        prev = self.monitoring_state.price_alert_cooldowns.get(key)
        if prev is not None:
            last_time, last_price = prev
            elapsed = (current - last_time).total_seconds()
            extra_move = abs(current_price - last_price) / last_price if last_price > 0 else 0.0
            if elapsed < Config.PRICE_ALERT_COOLDOWN_SECONDS and extra_move < Config.PRICE_ALERT_THRESHOLD:
                return False
        self.monitoring_state.price_alert_cooldowns[key] = (current, current_price)
        return True

    def should_emit_volume_alert(self, symbol: str, now: Optional[datetime] = None) -> bool:
        current = now or utc_now()
        last_time = self.monitoring_state.volume_alert_cooldowns.get(symbol.upper())
        if last_time and (current - last_time).total_seconds() < Config.VOLUME_ALERT_COOLDOWN_SECONDS:
            return False
        self.monitoring_state.volume_alert_cooldowns[symbol.upper()] = current
        return True

    async def start_pattern_monitoring(self):
        while True:
            try:
                if self.database.get_subscribed_users():
                    await self.check_patterns()
                await asyncio.sleep(Config.PATTERN_CHECK_INTERVAL)
            except Exception as e:
                logger.error("Pattern monitoring error: %s", str(e))
                await asyncio.sleep(60)

    async def check_patterns(self):
        try:
            base_symbols = self.database.get_general_symbols()[:20]
            user_symbols = self.database.get_all_user_subscribed_symbols()
            symbols = list(dict.fromkeys(list(user_symbols) + base_symbols))
            for symbol in symbols:
                try:
                    klines = await asyncio.to_thread(self.binance_api.get_klines, symbol, '1h', 100)
                    if isinstance(klines, list) and len(klines) >= 20:
                        opens = [float(k[1]) for k in klines]
                        highs = [float(k[2]) for k in klines]
                        lows = [float(k[3]) for k in klines]
                        closes = [float(k[4]) for k in klines]
                        volumes = [float(k[5]) for k in klines]

                        patterns = self.pattern_analyzer.detect_patterns(
                            symbol, closes, highs, lows, volumes, '1h', opens=opens
                        )
                        for pattern in patterns:
                            if not self.should_emit_pattern_alert(pattern):
                                continue
                            self.database.save_pattern_signal(pattern)
                            await self.send_pattern_alert(pattern)
                    await asyncio.sleep(0.5)
                except Exception as e:
                    logger.error("Error checking patterns for %s: %s", symbol, str(e))
        except Exception as e:
            logger.error("Error in pattern monitoring: %s", str(e))

    async def send_pattern_alert(self, pattern: PatternSignal):
        for user_id in self.database.get_users_interested_in_symbol(pattern.symbol):
            try:
                lang = self.database.get_user_language(user_id)
                message = tr(
                    lang,
                    'alert_pattern_body',
                    symbol=pattern.symbol,
                    pattern_name=format_pattern_name(pattern.pattern_type, lang),
                    confidence=pattern.confidence,
                    price=pattern.price,
                    timeframe=pattern.timeframe,
                    description=html.escape(self.pattern_analyzer.get_pattern_description(pattern, lang)),
                    time=pattern.timestamp.strftime('%H:%M:%S'),
                )
                await self.bot.send_message(user_id, message)
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error("Error sending pattern alert to %s: %s", user_id, str(e))

    async def train_ml_model_periodically(self):
        while True:
            try:
                logger.info("Training ML model on live Binance history...")
                symbols = self.database.get_general_symbols()[:8]
                await asyncio.to_thread(
                    self.signal_generator.ml_predictor.train_from_exchange,
                    self.binance_api,
                    symbols,
                )
                await asyncio.sleep(Config.MODEL_UPDATE_INTERVAL)
            except Exception as e:
                logger.error("ML training error: %s", str(e))
                await asyncio.sleep(3600)

    async def start_monitoring(self):
        while True:
            try:
                if self.database.get_subscribed_users():
                    await self.check_market_conditions()
                await asyncio.sleep(Config.MONITORING_INTERVAL)
            except Exception as e:
                logger.error("Monitoring error: %s", str(e))
                await asyncio.sleep(60)

    async def check_market_conditions(self):
        try:
            base_symbols = self.database.get_general_symbols()[:30]
            user_symbols = self.database.get_all_user_subscribed_symbols()
            symbols_to_check = list(dict.fromkeys(list(user_symbols) + base_symbols))
            stats = await asyncio.to_thread(self.binance_api.get_multiple_24hr_stats, symbols_to_check)

            for symbol, data in stats.items():
                current_price = data['price']
                current_volume = data.get('quote_volume', data['volume'])
                price_change = data['change']

                if self.should_emit_price_alert(symbol, current_price, price_change):
                    await self.send_price_alert(symbol, current_price, price_change)

                if symbol in self.monitoring_state.last_volumes:
                    last_volume = self.monitoring_state.last_volumes[symbol]
                    if (
                        last_volume > 0
                        and current_volume / last_volume >= Config.VOLUME_CHANGE_THRESHOLD
                        and self.should_emit_volume_alert(symbol)
                    ):
                        await self.send_volume_alert(symbol, current_volume, last_volume)

                self.monitoring_state.last_prices[symbol] = current_price
                self.monitoring_state.last_volumes[symbol] = current_volume
                await asyncio.sleep(0.05)
        except Exception as e:
            logger.error("Error in market monitoring: %s", str(e))

    async def send_price_alert(self, symbol: str, current_price: float, change: float):
        emoji = "🟢" if change > 0 else "🔴"
        for user_id in self.database.get_users_interested_in_symbol(symbol):
            try:
                lang = self.database.get_user_language(user_id)
                direction = tr(lang, 'alert_price_up' if change > 0 else 'alert_price_down')
                message = tr(
                    lang,
                    'alert_price_body',
                    emoji=emoji,
                    symbol=symbol,
                    direction=direction,
                    change=change,
                    price=current_price,
                    time=utc_now().strftime('%H:%M:%S'),
                )
                await self.bot.send_message(user_id, message)
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error("Error sending price alert to %s: %s", user_id, str(e))

    async def send_volume_alert(self, symbol: str, current_volume: float, last_volume: float):
        volume_change = current_volume / last_volume
        for user_id in self.database.get_users_interested_in_symbol(symbol):
            try:
                lang = self.database.get_user_language(user_id)
                message = tr(
                    lang,
                    'alert_volume_body',
                    symbol=symbol,
                    ratio=volume_change,
                    volume=current_volume,
                    time=utc_now().strftime('%H:%M:%S'),
                )
                await self.bot.send_message(user_id, message)
                await asyncio.sleep(0.1)
            except Exception as e:
                logger.error("Error sending volume alert to %s: %s", user_id, str(e))

    async def register_bot_commands(self):
        try:
            await self.bot.set_my_commands([
                BotCommand(command="start", description="Start / Main Menu"),
                BotCommand(command="language", description="Choose or change language"),
                BotCommand(command="interval", description="Set report interval"),
                BotCommand(command="add_coin", description="Add coins not in the default list"),
                BotCommand(command="add_source", description="Add Telegram channel for AI review"),
                BotCommand(command="analyze_post", description="Verify a post against Binance"),
                BotCommand(command="help", description="Show available commands"),
                BotCommand(command="cancel", description="Cancel current action"),
            ])
        except Exception as e:
            logger.warning("Could not register bot commands: %s", e)

    async def run(self):
        logger.info("Starting multilingual crypto trading bot...")
        try:
            await self.register_bot_commands()
            self.monitoring_task = asyncio.create_task(self.start_monitoring())
            self.pattern_monitoring_task = asyncio.create_task(self.start_pattern_monitoring())
            self.model_training_task = asyncio.create_task(self.train_ml_model_periodically())
            self.report_scheduler_task = asyncio.create_task(self.start_scheduled_reports())
            self.source_monitoring_task = asyncio.create_task(self.start_source_monitoring())
            self.new_coin_monitoring_task = asyncio.create_task(self.start_new_coin_monitoring())

            await self.dp.start_polling(self.bot)
        except Exception as e:
            logger.error("Bot error: %s", str(e))
        finally:
            tasks = [
                self.monitoring_task,
                self.pattern_monitoring_task,
                self.model_training_task,
                self.report_scheduler_task,
                self.source_monitoring_task,
                self.new_coin_monitoring_task,
            ]
            for task in tasks:
                if task and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            await self.bot.session.close()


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
            # Graceful shutdown (e.g. SIGTERM / SIGINT) — do not restart in retry loop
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
