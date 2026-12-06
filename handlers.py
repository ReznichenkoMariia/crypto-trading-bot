import asyncio
import html
import logging
import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from aiogram import Bot, Dispatcher, F, Router, types
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError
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

from analytics import NewCoinAnalyzer, PatternAnalyzer, TradingSignalGenerator
from binance_api import BinanceAPI
from config import (
    Config,
    TICKER_ALIASES,
    USD_QUOTE_ASSETS,
    format_macd,
    format_price,
    format_quote_price,
    normalize_telegram_source,
    parse_coin_symbols,
    split_symbol_quote,
    utc_now,
)
from database import Database
from i18n import (
    DEFAULT_LANGUAGE,
    SUPPORTED_LANGUAGES,
    format_claim_notes,
    format_coin_summary,
    format_decision_reason,
    format_decision_type,
    format_interval,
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
from models import CoinInfo, MonitoringState, PatternSignal, UserSettings
from sources import SourceRelevanceManager

logger = logging.getLogger(__name__)

_FALLBACK_QUOTES: Tuple[str, ...] = ('USDC', 'FDUSD', 'BTC', 'EUR')


class MenuButtonFilter(BaseFilter):
    """Matches a reply-keyboard button label in any supported language."""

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
        self.db_maintenance_task: Optional[asyncio.Task] = None

        self.setup_handlers()

    # --- Safe Telegram messaging & display helpers ---

    def _is_futures(self, symbol: str, market: Optional[str] = None) -> bool:
        if market == 'futures':
            return True
        return bool(hasattr(self.binance_api, 'is_futures_only') and self.binance_api.is_futures_only(symbol))

    def _format_symbol_title(self, symbol: str, market: Optional[str] = None) -> str:
        safe = html.escape(symbol.upper())
        return f"{safe} [Futures]" if self._is_futures(symbol, market) else safe

    @staticmethod
    def _format_quote_volume(volume: float, symbol: str) -> str:
        _, quote = split_symbol_quote(symbol)
        if quote in USD_QUOTE_ASSETS:
            return f"${volume:,.0f}"
        if quote == 'EUR':
            return f"€{volume:,.0f}"
        return f"{format_price(volume)} {quote}"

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

    async def _send_to_subscriber(
        self,
        user_id: int,
        text: str,
        reply_markup: Optional[Any] = None,
        long_message: bool = False,
    ) -> bool:
        """Delivers outbound alerts/reports and auto-unsubscribes users who blocked the bot."""
        try:
            if long_message:
                await self._send_long_message(user_id, text, reply_markup=reply_markup)
            else:
                await self.bot.send_message(user_id, text, reply_markup=reply_markup)
            return True
        except TelegramForbiddenError:
            self.database.set_user_subscription(user_id, False)
            self.monitoring_state.user_subscriptions.discard(user_id)
            logger.info("Auto-unsubscribed user %s after TelegramForbiddenError (bot blocked/deactivated)", user_id)
            return False
        except TelegramBadRequest as e:
            if 'chat not found' in str(e).lower():
                self.database.set_user_subscription(user_id, False)
                self.monitoring_state.user_subscriptions.discard(user_id)
                logger.info("Auto-unsubscribed user %s (chat not found)", user_id)
                return False
            logger.error("TelegramBadRequest sending to %s: %s", user_id, str(e))
            return False
        except Exception as e:
            logger.error("Error sending outbound message to %s: %s", user_id, str(e))
            return False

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
            # User's subscribed coins first; never leaks another user's private custom coins
            coins = self.database.get_user_my_coins_catalog(user_id) if user_id else self.database.get_public_coins()
        else:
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
        if coin and coin.is_new_listing and Config.is_admin(user_id):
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

    def get_sources_keyboard(self, lang: str = DEFAULT_LANGUAGE, user_id: Optional[int] = None) -> InlineKeyboardMarkup:
        is_admin = True if user_id is None else Config.is_admin(user_id)
        rows: List[List[InlineKeyboardButton]] = []
        if is_admin:
            rows.append([InlineKeyboardButton(text=tr(lang, 'btn_add_channel'), callback_data="src_add")])
            rows.append([
                InlineKeyboardButton(text=tr(lang, 'btn_run_ai_check'), callback_data="src_eval"),
                InlineKeyboardButton(text=tr(lang, 'btn_decisions_history'), callback_data="src_decisions"),
            ])
        else:
            rows.append([InlineKeyboardButton(text=tr(lang, 'btn_decisions_history'), callback_data="src_decisions")])
        rows.append([InlineKeyboardButton(text=tr(lang, 'btn_main_menu'), callback_data="back_main")])
        return InlineKeyboardMarkup(inline_keyboard=rows)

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
            price=format_quote_price(coin.current_price, coin.symbol),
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
        sym = signal['symbol']
        return tr(
            lang,
            'signal_card',
            emoji=emoji,
            symbol=self._format_symbol_title(sym, signal.get('market')),
            signal=format_signal_label(signal['signal'], lang),
            confidence=signal['confidence'],
            price=format_quote_price(signal['price'], sym),
            new_line=new_line,
            rsi=signal['rsi'],
            macd=format_macd(signal['macd']),
            sentiment=format_sentiment_label(signal['trader_sentiment']['sentiment'], lang),
            sent_conf=signal['trader_sentiment']['confidence'],
            ml_signal=format_signal_label(signal['ml_signal'], lang),
            ml_conf=signal['ml_confidence'],
            patterns=patterns_text,
            reasoning="\n".join(reasoning_lines),
            time=utc_now().strftime('%H:%M:%S'),
        )

    # --- Manual coin addition (Spot, Futures fallback, non-USDT pairs, 1000*, aliases) ---

    @staticmethod
    def _is_active_ticker(ticker: Optional[Dict[str, Any]]) -> bool:
        return bool(ticker and ticker.get('price', 0.0) > 0 and ticker.get('count', 0) > 0)

    def _resolve_ticker_symbol(
        self, raw_symbol: str, tickers: Dict[str, Dict[str, Any]]
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
        """
        Resolves a parsed symbol against live Binance Spot + Futures tickers.
        Returns (resolved_symbol, ticker, rename_note).
        """
        base, quote = split_symbol_quote(raw_symbol)

        # 1. Exact pair (e.g. TIAUSDT, FARTCOINUSDT, ETHBTC, BTCUSDC)
        t = tickers.get(raw_symbol)
        if self._is_active_ticker(t):
            return raw_symbol, t, None

        # 2. Direct un-suffixed pair when user typed e.g. ETHBTC without slash (parsed as ETHBTCUSDT)
        if quote == 'USDT' and self._is_active_ticker(tickers.get(base)):
            return base, tickers[base], None

        # 3. Known rebranded ticker alias (e.g. MATIC -> POL, FTM -> S, RNDR -> RENDER)
        aliased_base = TICKER_ALIASES.get(base)
        if aliased_base:
            aliased_sym = f"{aliased_base}{quote}"
            if self._is_active_ticker(tickers.get(aliased_sym)):
                return aliased_sym, tickers[aliased_sym], f"{base} → {aliased_sym}"

        # 4. 1000* Binance Futures contract multiplier (e.g. RATS -> 1000RATSUSDT)
        if not base.startswith('1000'):
            alt_1000 = f"1000{base}{quote}"
            if self._is_active_ticker(tickers.get(alt_1000)):
                return alt_1000, tickers[alt_1000], f"{base} → {alt_1000}"

        # 5. Alternate quote asset fallback when coin is not listed against USDT (USDC/FDUSD/BTC/EUR)
        if quote == 'USDT':
            for alt_q in _FALLBACK_QUOTES:
                for candidate_base in (base, aliased_base) if aliased_base else (base,):
                    alt_sym = f"{candidate_base}{alt_q}"
                    if self._is_active_ticker(tickers.get(alt_sym)):
                        note = f"{base} → {alt_sym}" if candidate_base != base else None
                        return alt_sym, tickers[alt_sym], note

        return None, None, None

    def add_custom_coins_for_user(self, user_id: int, raw_text: str) -> Dict[str, Any]:
        """Validates tickers against Binance (Spot + Futures) and adds them to the user's watchlist."""
        symbols, invalid = parse_coin_symbols(raw_text, limit=Config.MAX_COINS_PER_ADD)
        result: Dict[str, Any] = {
            'added': [],
            'added_labels': [],
            'existing': [],
            'not_found': list(invalid),
            'renamed': [],
            'error': False,
        }
        if not symbols:
            return result

        tickers = self.binance_api.get_all_24hr_tickers()
        if not tickers:
            result['error'] = True
            return result

        user_coins = set(self.database.get_user_subscribed_coins(user_id))
        for sym in symbols:
            resolved_sym, ticker, rename_note = self._resolve_ticker_symbol(sym, tickers)
            if not resolved_sym or not ticker:
                result['not_found'].append(sym)
                continue
            if rename_note and rename_note not in result['renamed']:
                result['renamed'].append(rename_note)
            if resolved_sym in user_coins:
                if resolved_sym not in result['existing']:
                    result['existing'].append(resolved_sym)
                continue
            resolved_base, _ = split_symbol_quote(resolved_sym)
            self.database.register_custom_coin(
                resolved_sym,
                resolved_base,
                current_price=ticker.get('price', 0.0),
                volume_24h_quote=ticker.get('quote_volume', 0.0),
            )
            self.database.subscribe_user_to_coin(user_id, resolved_sym)
            user_coins.add(resolved_sym)
            result['added'].append(resolved_sym)
            label = f"{resolved_sym} [Futures]" if ticker.get('market') == 'futures' else resolved_sym
            result['added_labels'].append(label)
        return result

    @staticmethod
    def format_add_coins_result(result: Dict[str, Any], lang: str = DEFAULT_LANGUAGE) -> str:
        if result.get('error'):
            return tr(lang, 'add_coin_error')
        added = result['added']
        added_labels = result.get('added_labels') or added
        existing = result['existing']
        not_found = result['not_found']
        renamed = result.get('renamed') or []
        if not (added or existing or not_found):
            return tr(lang, 'add_coin_none')
        lines = [tr(lang, 'add_coin_result_hdr') + "\n"]
        if added:
            lines.append(tr(lang, 'add_coin_added', symbols=html.escape(', '.join(added_labels))))
        if renamed:
            lines.append(tr(lang, 'add_coin_renamed', mappings=html.escape(', '.join(renamed))))
        if existing:
            lines.append(tr(lang, 'add_coin_existing', symbols=html.escape(', '.join(existing))))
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
        max_coins = Config.REPORT_MAX_USER_COINS
        extra_count = 0
        if user_coins:
            symbols = user_coins[:max_coins]
            extra_count = max(0, len(user_coins) - len(symbols))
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
            title = self._format_symbol_title(sym, ticker.get('market'))

            if 'error' in sig:
                price_str = format_quote_price(ticker.get('price', 0.0), sym)
                lines.append(f"{change_emoji} <b>{title}</b>: {price_str} ({change:+.2f}%)")
                continue

            sig_emoji = "🟢" if sig['signal'] == 'BUY' else "🔴" if sig['signal'] == 'SELL' else "🟡"
            new_badge = "[NEW] " if sig.get('is_new_listing') else ""
            price_str = format_quote_price(sig['price'], sym)
            lines.append(
                f"{sig_emoji} {new_badge}<b>{title}</b> | <b>{format_signal_label(sig['signal'], lang)}</b> "
                f"({sig['confidence']}) | {price_str} ({change:+.2f}%) | RSI: {sig['rsi']}"
            )

        if extra_count > 0:
            lines.append(tr(lang, 'report_more_coins', extra=extra_count))

        top_new = [c for c in self.database.get_new_coins(limit=5) if c.potential_score >= 55.0][:3]
        if top_new:
            lines.append("\n" + tr(lang, 'report_new_listings'))
            for c in top_new:
                lines.append(tr(
                    lang,
                    'report_new_line',
                    symbol=c.symbol,
                    score=c.potential_score,
                    price=format_quote_price(c.current_price, c.symbol),
                ))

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

        # --- Language selection ---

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

        # --- New Coins ---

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
            lang = self.database.get_user_language(callback.from_user.id)
            if not Config.is_admin(callback.from_user.id):
                await callback.answer(tr(lang, 'admin_only'), show_alert=True)
                return
            symbol = callback.data.split('_', 2)[2]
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
            user = self.database.ensure_user(message.from_user.id, message.from_user.username)
            await message.answer(
                self.format_sources_dashboard(user.language),
                reply_markup=self.get_sources_keyboard(user.language, user_id=user.user_id),
            )

        @self.dp.message(Command("add_source"))
        async def cmd_add_source(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            if not Config.is_admin(message.from_user.id):
                await message.answer(tr(lang, 'admin_only'))
                return
            parts = (message.text or '').split(maxsplit=1)
            if len(parts) < 2:
                await message.answer(tr(lang, 'add_source_usage'))
                return
            await self._process_new_source_submission(message, parts[1], lang)

        @self.dp.message(Command("analyze_post"))
        async def cmd_analyze_post(message: Message, state: FSMContext):
            await state.clear()
            lang = self.database.ensure_user(message.from_user.id, message.from_user.username).language
            if not Config.is_admin(message.from_user.id):
                await message.answer(tr(lang, 'admin_only'))
                return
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
            await self._safe_edit_text(
                status_msg,
                "\n".join(lines),
                reply_markup=self.get_sources_keyboard(lang, user_id=message.from_user.id),
            )

        @self.dp.callback_query(F.data == "src_add")
        async def cb_src_add(callback: types.CallbackQuery, state: FSMContext):
            lang = self.database.get_user_language(callback.from_user.id)
            if not Config.is_admin(callback.from_user.id):
                await callback.answer(tr(lang, 'admin_only'), show_alert=True)
                return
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
            if not Config.is_admin(callback.from_user.id):
                await callback.answer(tr(lang, 'admin_only'), show_alert=True)
                return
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
                reply_markup=self.get_sources_keyboard(lang, user_id=callback.from_user.id),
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
                reply_markup=self.get_sources_keyboard(lang, user_id=callback.from_user.id),
            )
            await callback.answer()

        # --- Pagination ---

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

        # --- AI Signals ---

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
                symbol=self._format_symbol_title(symbol),
                price=format_quote_price(price, symbol),
                change_emoji="🟢" if change >= 0 else "🔴",
                change=change,
                quote_vol=self._format_quote_volume(quote_vol, symbol),
                high=format_quote_price(high, symbol),
                low=format_quote_price(low, symbol),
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
                    title = self._format_symbol_title(symbol, data.get('market'))
                    lines.append(
                        f"{change_emoji} {badge}<b>{title}</b> — {format_quote_price(data['price'], symbol)} "
                        f"({data['change']:+.2f}%) | {vol_lbl}: {self._format_quote_volume(data.get('quote_volume', data['volume']), symbol)}"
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
                ", ".join(user_coins[:8]) + (f" (+{len(user_coins) - 8})" if len(user_coins) > 8 else "")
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

        # --- FSM input handlers (registered after menu buttons & commands) ---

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
            if not Config.is_admin(message.from_user.id):
                await message.answer(tr(lang, 'admin_only'))
                return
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

        await self._safe_edit_text(
            status_msg,
            "\n".join(lines),
            reply_markup=self.get_sources_keyboard(lang, user_id=message.from_user.id),
        )

    # --- Background services ---

    async def start_scheduled_reports(self):
        while True:
            try:
                due_users = self.database.get_due_report_users()
                for user in due_users:
                    report_text = await self.build_user_report(user)
                    sent = await self._send_to_subscriber(user.user_id, report_text, long_message=True)
                    if sent:
                        self.database.mark_user_report_sent(user.user_id)
                    await asyncio.sleep(0.2)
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

    async def start_db_maintenance(self):
        while True:
            try:
                deleted = await asyncio.to_thread(self.database.cleanup_old_records, Config.DB_RETENTION_DAYS)
                total = sum(deleted.values())
                if total > 0:
                    logger.info("DB cleanup removed %d stale rows: %s", total, deleted)
                await asyncio.sleep(Config.DB_CLEANUP_INTERVAL)
            except Exception as e:
                logger.error("DB maintenance error: %s", str(e))
                await asyncio.sleep(3600)

    async def send_new_coin_alert(self, coin: CoinInfo):
        for user in self.database.get_subscribed_users():
            lang = user.language
            await self._send_to_subscriber(
                user.user_id,
                self.format_new_coin_card(coin, user.user_id, lang),
                reply_markup=self.get_coin_action_keyboard(coin.symbol, user.user_id, context='n', lang=lang),
            )
            await asyncio.sleep(0.1)

    def should_emit_pattern_alert(self, pattern: PatternSignal, now: Optional[datetime] = None) -> bool:
        current = now or utc_now()
        key = (pattern.symbol.upper(), pattern.pattern_type, pattern.timeframe)
        last_sent = self.monitoring_state.pattern_cooldowns.get(key)
        if last_sent and (current - last_sent).total_seconds() < Config.PATTERN_ALERT_COOLDOWN_SECONDS:
            return False
        if self.database.was_pattern_recently_saved(
            pattern.symbol,
            pattern.pattern_type,
            pattern.timeframe,
            Config.PATTERN_ALERT_COOLDOWN_SECONDS,
            now=current,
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
        sym_u = symbol.upper()
        direction = 'UP' if change_pct > 0 else 'DOWN'
        key = (sym_u, direction)
        prev = self.monitoring_state.price_alert_cooldowns.get(key)
        if prev is None:
            prev = self.database.get_alert_cooldown('price', sym_u, direction)
            if prev is not None:
                self.monitoring_state.price_alert_cooldowns[key] = prev
        if prev is not None:
            last_time, last_price = prev
            elapsed = (current - last_time).total_seconds()
            extra_move = abs(current_price - last_price) / last_price if last_price > 0 else 0.0
            if elapsed < Config.PRICE_ALERT_COOLDOWN_SECONDS and extra_move < Config.PRICE_ALERT_THRESHOLD:
                return False
        self.monitoring_state.price_alert_cooldowns[key] = (current, current_price)
        self.database.set_alert_cooldown('price', sym_u, current, direction=direction, price=current_price)
        return True

    def should_emit_volume_alert(self, symbol: str, now: Optional[datetime] = None) -> bool:
        current = now or utc_now()
        sym_u = symbol.upper()
        last_time = self.monitoring_state.volume_alert_cooldowns.get(sym_u)
        if last_time is None:
            persisted = self.database.get_alert_cooldown('volume', sym_u)
            if persisted is not None:
                last_time = persisted[0]
                self.monitoring_state.volume_alert_cooldowns[sym_u] = last_time
        if last_time and (current - last_time).total_seconds() < Config.VOLUME_ALERT_COOLDOWN_SECONDS:
            return False
        self.monitoring_state.volume_alert_cooldowns[sym_u] = current
        self.database.set_alert_cooldown('volume', sym_u, current)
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
            lang = self.database.get_user_language(user_id)
            message = tr(
                lang,
                'alert_pattern_body',
                symbol=self._format_symbol_title(pattern.symbol),
                pattern_name=format_pattern_name(pattern.pattern_type, lang),
                confidence=pattern.confidence,
                price=format_quote_price(pattern.price, pattern.symbol),
                timeframe=pattern.timeframe,
                description=html.escape(self.pattern_analyzer.get_pattern_description(pattern, lang)),
                time=pattern.timestamp.strftime('%H:%M:%S'),
            )
            await self._send_to_subscriber(user_id, message)
            await asyncio.sleep(0.1)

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
                market = data.get('market')

                if self.should_emit_price_alert(symbol, current_price, price_change):
                    await self.send_price_alert(symbol, current_price, price_change, market=market)

                if symbol in self.monitoring_state.last_volumes:
                    last_volume = self.monitoring_state.last_volumes[symbol]
                    if (
                        last_volume > 0
                        and current_volume / last_volume >= Config.VOLUME_CHANGE_THRESHOLD
                        and self.should_emit_volume_alert(symbol)
                    ):
                        await self.send_volume_alert(symbol, current_volume, last_volume, market=market)

                self.monitoring_state.last_prices[symbol] = current_price
                self.monitoring_state.last_volumes[symbol] = current_volume
                await asyncio.sleep(0.05)
        except Exception as e:
            logger.error("Error in market monitoring: %s", str(e))

    async def send_price_alert(
        self, symbol: str, current_price: float, change: float, market: Optional[str] = None
    ):
        emoji = "🟢" if change > 0 else "🔴"
        for user_id in self.database.get_users_interested_in_symbol(symbol):
            lang = self.database.get_user_language(user_id)
            direction = tr(lang, 'alert_price_up' if change > 0 else 'alert_price_down')
            message = tr(
                lang,
                'alert_price_body',
                emoji=emoji,
                symbol=self._format_symbol_title(symbol, market),
                direction=direction,
                change=change,
                price=format_quote_price(current_price, symbol),
                time=utc_now().strftime('%H:%M:%S'),
            )
            await self._send_to_subscriber(user_id, message)
            await asyncio.sleep(0.1)

    async def send_volume_alert(
        self, symbol: str, current_volume: float, last_volume: float, market: Optional[str] = None
    ):
        volume_change = current_volume / last_volume
        for user_id in self.database.get_users_interested_in_symbol(symbol):
            lang = self.database.get_user_language(user_id)
            message = tr(
                lang,
                'alert_volume_body',
                symbol=self._format_symbol_title(symbol, market),
                ratio=volume_change,
                volume=self._format_quote_volume(current_volume, symbol),
                time=utc_now().strftime('%H:%M:%S'),
            )
            await self._send_to_subscriber(user_id, message)
            await asyncio.sleep(0.1)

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
            self.db_maintenance_task = asyncio.create_task(self.start_db_maintenance())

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
                self.db_maintenance_task,
            ]
            for task in tasks:
                if task and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            await self.bot.session.close()
