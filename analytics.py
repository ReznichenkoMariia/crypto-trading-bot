import json
import logging
import math
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from binance_api import BinanceAPI
from config import Config, split_symbol_quote, utc_now
from database import Database
from i18n import DEFAULT_LANGUAGE, format_pattern_desc, format_pattern_name
from models import CoinInfo, PatternSignal

logger = logging.getLogger(__name__)


# ============================================================================
# SHARED TECHNICAL INDICATORS (consistent across ML & rule-based signals)
# ============================================================================

def calc_rsi(prices: Sequence[float], period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    deltas = np.diff(np.asarray(prices, dtype=float))
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains[-period:]))
    avg_loss = float(np.mean(losses[-period:]))
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def calc_macd(prices: Sequence[float], fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float]:
    if len(prices) < slow + signal:
        return 0.0, 0.0
    series = pd.Series(prices, dtype=float)
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return float(macd.iloc[-1]), float(signal_line.iloc[-1])


def calc_bollinger_bands(
    prices: Sequence[float], period: int = 20, std_dev: int = 2
) -> Tuple[float, float, float]:
    if len(prices) < period:
        return 0.0, 0.0, 0.0
    series = pd.Series(prices, dtype=float)
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    return float((sma + std * std_dev).iloc[-1]), float(sma.iloc[-1]), float((sma - std * std_dev).iloc[-1])


# ============================================================================
# NEW COIN DISCOVERY & POTENTIAL ANALYZER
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

        # Include active USD-M Futures symbols so user-added futures-only coins are not pruned
        futures_loaded = False
        if hasattr(self.binance_api, 'get_futures_exchange_info'):
            futures_info = self.binance_api.get_futures_exchange_info()
            if isinstance(futures_info, dict) and isinstance(futures_info.get('symbols'), list):
                futures_loaded = True
                for info in futures_info['symbols']:
                    sym = (info.get('symbol') or '').upper()
                    if sym and '_' not in sym and info.get('status') == 'TRADING':
                        all_trading_symbols.add(sym)

        if len(all_trading_symbols) >= self.min_symbols_for_prune:
            pruned = self.database.mark_delisted_coins(all_trading_symbols, include_custom=futures_loaded)
            if pruned:
                logger.info("Pruned delisted Binance symbols from active lists: %s", ', '.join(pruned))

        all_tickers = self.binance_api.get_all_24hr_tickers()
        known_catalog = self.database.get_known_exchange_symbols()
        tracked_coins = {c.symbol for c in self.database.get_all_tracked_coins()}

        baseline_known = tracked_coins & set(eligible_pairs.keys())
        if baseline_known - known_catalog:
            self.database.record_exchange_symbols(baseline_known)
            known_catalog |= baseline_known

        uninspected = [s for s in eligible_pairs if s not in known_catalog]
        liquid_uninspected = [
            s for s in uninspected
            if all_tickers.get(s, {}).get('quote_volume', 0.0) >= Config.NEW_COIN_MIN_QUOTE_VOLUME
        ]
        liquid_uninspected.reverse()
        candidates_to_inspect = liquid_uninspected[:Config.NEW_COIN_MAX_BOOTSTRAP_CHECKS]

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

        if inspected_symbols:
            self.database.record_exchange_symbols(inspected_symbols)
        return newly_detected

    def analyze_coin_potential(
        self,
        symbol: str,
        base_asset: Optional[str] = None,
        ticker_24h: Optional[Dict[str, Any]] = None,
        known_first_kline: Optional[Tuple[datetime, float]] = None,
    ) -> Optional[CoinInfo]:
        symbol_u = symbol.upper()
        inferred_base, _ = split_symbol_quote(symbol_u)
        base = (base_asset or inferred_base).upper()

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
        return format_pattern_desc(pattern.pattern_type, lang, level=pattern.level, symbol=pattern.symbol)


# ============================================================================
# ML PREDICTOR (scale-invariant cross-asset features)
# ============================================================================

class MLPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.last_training: Optional[datetime] = None

    def _features_from_arrays(self, closes: np.ndarray, volumes: np.ndarray) -> Optional[np.ndarray]:
        """Builds 11 scale-invariant features so one model generalizes from BTC to micro-cap tokens."""
        if len(closes) < 35:
            return None
        price = float(closes[-1])
        if price <= 0:
            return None

        rsi = calc_rsi(closes)
        macd, signal_line = calc_macd(closes)
        upper_bb, middle_bb, lower_bb = calc_bollinger_bands(closes)
        if middle_bb <= 0:
            return None

        macd_rel = macd / price
        signal_rel = signal_line / price
        macd_hist_rel = (macd - signal_line) / price
        bb_width = (upper_bb - lower_bb) / middle_bb
        bb_pos = (price - lower_bb) / (upper_bb - lower_bb) if upper_bb > lower_bb else 0.5
        price_vs_sma = (price - middle_bb) / middle_bb

        mean_20 = float(np.mean(closes[-20:]))
        volatility = float(np.std(closes[-20:])) / mean_20 if mean_20 > 0 else 0.0
        vol_mean = float(np.mean(volumes[-20:]))
        volume_ratio = float(volumes[-1]) / vol_mean if vol_mean > 0 else 1.0
        price_change_1h = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] > 0 else 0.0
        price_change_24h = (closes[-1] - closes[-24]) / closes[-24] if len(closes) > 24 and closes[-24] > 0 else 0.0

        features = np.array([
            rsi / 100.0,
            macd_rel,
            signal_rel,
            macd_hist_rel,
            bb_width,
            bb_pos,
            price_vs_sma,
            volatility,
            volume_ratio,
            price_change_1h,
            price_change_24h,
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

    _calculate_rsi = staticmethod(calc_rsi)
    _calculate_macd = staticmethod(calc_macd)
    _calculate_bollinger_bands = staticmethod(calc_bollinger_bands)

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
# TRADING SIGNAL GENERATOR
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
            is_futures = bool(
                hasattr(self.binance_api, 'is_futures_only') and self.binance_api.is_futures_only(symbol_u)
            )

            result = {
                'symbol': symbol_u,
                'signal': final_signal,
                'confidence': confidence,
                'reasoning_items': reasoning_items,
                'price': current_price,
                'rsi': round(rsi, 2),
                'macd': macd,
                'trader_sentiment': trader_analysis,
                'ml_signal': ml_signal,
                'ml_confidence': round(ml_confidence, 2),
                'pattern_types': [p.pattern_type for p in patterns],
                'is_new_listing': bool(coin_info.is_new_listing) if coin_info else False,
                'potential_score': coin_info.potential_score if coin_info else 0.0,
                'market': 'futures' if is_futures else 'spot',
                'timestamp': utc_now().isoformat(),
                'timeframe': timeframe,
            }

            self.cache[cache_key] = result
            self.cache_time[cache_key] = current_time
            return result
        except Exception as e:
            logger.error("Error generating signal for %s: %s", symbol_u, str(e))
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

    calculate_rsi = staticmethod(calc_rsi)
    calculate_macd = staticmethod(calc_macd)
    calculate_bollinger_bands = staticmethod(calc_bollinger_bands)
