import hashlib
import hmac
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode

import requests

from config import Config, utc_now

logger = logging.getLogger(__name__)


class BinanceAPI:
    """Thread-safe Binance client using Spot (/api/v3) with automatic USD-M Futures (/fapi/v1) fallback."""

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

    def is_futures_only(self, symbol: str) -> bool:
        with self._bulk_lock:
            return symbol.upper() in self._futures_only_symbols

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

    def get_multiple_24hr_stats(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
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
                    'market': 'futures' if self.is_futures_only(symbol) else 'spot',
                }
        return results
