import asyncio
import hashlib
import json
import logging
import math
import re
from datetime import datetime
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Set, Tuple

import aiohttp
import numpy as np

from binance_api import BinanceAPI
from config import Config, TICKER_ALIASES, normalize_telegram_source, parse_dt, utc_now
from database import Database
from i18n import DEFAULT_LANGUAGE, get_language_label
from models import InformationSource, SourceClaim, SourceDecision, TraderSignal

logger = logging.getLogger(__name__)


class _TelegramChannelHTMLParser(HTMLParser):
    """Depth-tracking HTML parser for public Telegram web previews (t.me/s/<channel>)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.posts: List[Dict[str, Any]] = []
        self._post_id: Optional[str] = None
        self._msg_div_depth: int = 0
        self._text_div_depth: int = 0
        self._text_parts: List[str] = []
        self._post_time: Optional[str] = None

    def _flush(self):
        if self._post_id is None:
            return
        raw_text = ''.join(self._text_parts)
        lines = [line.strip() for line in raw_text.splitlines()]
        clean_text = re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()
        if len(clean_text) >= 8:
            post_dt = parse_dt(self._post_time) if self._post_time else utc_now()
            self.posts.append({
                'post_id': self._post_id,
                'text': clean_text,
                'timestamp': post_dt or utc_now(),
            })
        self._post_id = None
        self._msg_div_depth = 0
        self._text_div_depth = 0
        self._text_parts = []
        self._post_time = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]):
        attr_map = {k: (v or '') for k, v in attrs}
        if tag == 'div' and 'data-post' in attr_map and attr_map['data-post']:
            self._flush()
            self._post_id = attr_map['data-post']
            self._msg_div_depth = 1
            self._text_div_depth = 0
            self._text_parts = []
            self._post_time = None
            return

        if self._post_id is None:
            return

        if tag == 'div':
            self._msg_div_depth += 1
            classes = set(attr_map.get('class', '').split())
            if self._text_div_depth == 0 and 'tgme_widget_message_text' in classes and 'js-message_reply_text' not in classes:
                self._text_div_depth = 1
            elif self._text_div_depth > 0:
                self._text_div_depth += 1
                self._text_parts.append('\n')
        elif self._text_div_depth > 0 and tag in ('br', 'p', 'li', 'blockquote', 'pre'):
            self._text_parts.append('\n')
        elif tag == 'time' and self._post_time is None and attr_map.get('datetime'):
            self._post_time = attr_map['datetime']

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]):
        if self._text_div_depth > 0 and tag == 'br':
            self._text_parts.append('\n')

    def handle_data(self, data: str):
        if self._text_div_depth > 0:
            self._text_parts.append(data)

    def handle_endtag(self, tag: str):
        if self._post_id is None or tag != 'div':
            return
        if self._text_div_depth > 0:
            self._text_div_depth -= 1
            if self._text_div_depth == 0:
                self._text_parts.append('\n')
        self._msg_div_depth -= 1
        if self._msg_div_depth <= 0:
            self._flush()

    def finalize(self) -> List[Dict[str, Any]]:
        self._flush()
        return self.posts


class TelegramChannelParser:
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
        parser = _TelegramChannelHTMLParser()
        parser.feed(raw_html)
        parser.close()
        return parser.finalize()[-limit:]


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
                if len(base) >= 1:
                    lookup.setdefault(base, sym)
                    lookup.setdefault(sym, sym)
        for old_ticker, new_base in TICKER_ALIASES.items():
            target = lookup.get(new_base) or f"{new_base}USDT"
            lookup.setdefault(old_ticker, target)
            lookup.setdefault(f"{old_ticker}USDT", target)
        return lookup

    def extract_symbols_from_text(self, text: str) -> List[str]:
        lookup = self._build_symbol_lookup()
        found: List[str] = []
        seen: Set[str] = set()

        explicit_patterns = [
            re.compile(r'\b([A-Z0-9]{1,12})[/\-_]USDT\b'),
            re.compile(r'\b([A-Z0-9]{1,12}USDT)\b'),
            re.compile(r'[\$#]([A-Za-z0-9]{1,12})\b'),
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

        exchange_snapshot: Dict[str, Dict[str, Any]] = {}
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
        exchange_snapshot: Dict[str, Dict[str, Any]],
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
        exchange_snapshot: Dict[str, Dict[str, Any]],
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
        """Compares candidate sources against active sources: REPLACED / PROMOTED / KEPT_OLD / DEACTIVATED."""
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
