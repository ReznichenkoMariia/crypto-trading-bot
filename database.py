import logging
import sqlite3
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

from config import Config, normalize_telegram_source, parse_dt, split_symbol_quote, utc_now
from i18n import DEFAULT_LANGUAGE, normalize_lang
from models import (
    CoinInfo,
    InformationSource,
    PatternSignal,
    SourceClaim,
    SourceDecision,
    TraderSignal,
    UserSettings,
)

logger = logging.getLogger(__name__)


class Database:
    """Thread-safe SQLite store with WAL mode, indexes, migrations, and retention cleanup."""

    def __init__(self, db_path: str = 'trading_bot.db'):
        self.db_path = db_path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self.create_tables()
        self._seed_default_coins()
        self._seed_initial_sources()

    def _configure_pragmas(self):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("PRAGMA busy_timeout = 10000")
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("PRAGMA synchronous = NORMAL")
            self.conn.commit()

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
                    language_selected BOOLEAN DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')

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
                CREATE TABLE IF NOT EXISTS alert_cooldowns (
                    kind TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    direction TEXT NOT NULL DEFAULT '',
                    last_sent_at DATETIME NOT NULL,
                    last_price REAL DEFAULT 0.0,
                    PRIMARY KEY (kind, symbol, direction)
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

            # Deduplicate any pre-existing trader_signals before adding UNIQUE index
            cursor.execute('''
                DELETE FROM trader_signals
                WHERE id NOT IN (
                    SELECT MIN(id) FROM trader_signals
                    GROUP BY channel, symbol, signal_type, timestamp
                )
            ''')

            cursor.execute('''
                CREATE UNIQUE INDEX IF NOT EXISTS idx_trader_signals_dedup
                ON trader_signals(channel, symbol, signal_type, timestamp)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_trader_signals_ts
                ON trader_signals(timestamp)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_pattern_signals_lookup
                ON pattern_signals(symbol, pattern_type, timeframe, timestamp)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_source_claims_source_ts
                ON source_claims(source_id, post_timestamp)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_source_claims_unverified
                ON source_claims(verified_at)
            ''')

            self.conn.commit()

    def _seed_default_coins(self):
        with self._lock:
            cursor = self.conn.cursor()
            for symbol in Config.SYMBOLS:
                base, _ = split_symbol_quote(symbol)
                cursor.execute('''
                    INSERT OR IGNORE INTO coins (symbol, base_asset, is_new_listing, in_general_list, potential_rating)
                    VALUES (?, ?, 0, 1, 'STANDARD')
                ''', (symbol, base))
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

    def cleanup_old_records(self, retention_days: int = Config.DB_RETENTION_DAYS) -> Dict[str, int]:
        """Prunes historical pattern, trader-signal, and stale cooldown rows older than retention_days."""
        cutoff = (utc_now() - timedelta(days=retention_days)).isoformat(sep=' ')
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('DELETE FROM pattern_signals WHERE timestamp < ?', (cutoff,))
            pat_del = cursor.rowcount
            cursor.execute('DELETE FROM trader_signals WHERE timestamp < ?', (cutoff,))
            trd_del = cursor.rowcount
            cursor.execute('DELETE FROM alert_cooldowns WHERE last_sent_at < ?', (cutoff,))
            cd_del = cursor.rowcount
            self.conn.commit()
        return {'pattern_signals': pat_del, 'trader_signals': trd_del, 'alert_cooldowns': cd_del}

    # --- Persistent alert cooldowns ---

    def get_alert_cooldown(
        self, kind: str, symbol: str, direction: str = ''
    ) -> Optional[Tuple[datetime, float]]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(
                'SELECT last_sent_at, last_price FROM alert_cooldowns WHERE kind = ? AND symbol = ? AND direction = ?',
                (kind, symbol.upper(), direction),
            )
            row = cursor.fetchone()
            if not row:
                return None
            dt = parse_dt(row['last_sent_at'])
            if dt is None:
                return None
            return dt, float(row['last_price'] or 0.0)

    def set_alert_cooldown(
        self,
        kind: str,
        symbol: str,
        sent_at: datetime,
        direction: str = '',
        price: float = 0.0,
    ):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT INTO alert_cooldowns (kind, symbol, direction, last_sent_at, last_price)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(kind, symbol, direction) DO UPDATE SET
                    last_sent_at = excluded.last_sent_at,
                    last_price = excluded.last_price
            ''', (kind, symbol.upper(), direction, sent_at.isoformat(sep=' '), float(price)))
            self.conn.commit()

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

    def get_public_coins(self) -> List[CoinInfo]:
        """Returns shared coins (general list + new listings), excluding private custom coins."""
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT * FROM coins
                WHERE (in_general_list = 1 OR is_new_listing = 1)
                  AND potential_rating != 'DELISTED'
                ORDER BY is_new_listing DESC, potential_score DESC, symbol ASC
            ''')
            return [self._row_to_coin(r) for r in cursor.fetchall()]

    def get_user_my_coins_catalog(self, user_id: int) -> List[CoinInfo]:
        """
        Returns coins visible in a user's My Coins menu:
        1. The user's own subscribed coins FIRST (including private custom additions);
        2. Shared general and new-listing coins (never leaking another user's private custom coins).
        """
        with self._lock:
            sub_symbols = self.get_user_subscribed_coins(user_id)
            personal = [
                c for c in (self.get_coin(s) for s in sub_symbols)
                if c is not None and c.potential_rating != 'DELISTED'
            ]
            seen = {c.symbol for c in personal}
            public = [c for c in self.get_public_coins() if c.symbol not in seen]
            return personal + public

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

    def save_trader_signal(self, signal: TraderSignal) -> bool:
        """Inserts a trader signal ignoring exact duplicates (channel, symbol, type, timestamp)."""
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                INSERT OR IGNORE INTO trader_signals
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
            return cursor.rowcount > 0

    def was_pattern_recently_saved(
        self,
        symbol: str,
        pattern_type: str,
        timeframe: str,
        cooldown_seconds: int = Config.PATTERN_ALERT_COOLDOWN_SECONDS,
        now: Optional[datetime] = None,
    ) -> bool:
        current = now or utc_now()
        cutoff = (current - timedelta(seconds=cooldown_seconds)).isoformat(sep=' ')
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
