import json
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from config import format_price, format_quote_price

DEFAULT_LANGUAGE = 'en'

SUPPORTED_LANGUAGES: List[Tuple[str, str]] = [
    ('en', '🇬🇧 English'),
    ('uk', '🇺🇦 Українська'),
    ('ru', '🇷🇺 Русский'),
    ('es', '🇪🇸 Español'),
    ('de', '🇩🇪 Deutsch'),
    ('fr', '🇫🇷 Français'),
    ('pt', '🇵🇹 Português'),
    ('tr', '🇹🇷 Türkçe'),
    ('zh', '🇨🇳 中文'),
    ('ja', '🇯🇵 日本語'),
]

LANGUAGE_LABELS: Dict[str, str] = dict(SUPPORTED_LANGUAGES)
SUPPORTED_LANG_CODES: Set[str] = set(LANGUAGE_LABELS.keys())

_LOCALES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'locales')
_TRANSLATIONS: Dict[str, Dict[str, str]] = {}


def _load_translations():
    if _TRANSLATIONS:
        return
    for code, _ in SUPPORTED_LANGUAGES:
        path = os.path.join(_LOCALES_DIR, f'{code}.json')
        if os.path.isfile(path):
            with open(path, 'r', encoding='utf-8') as f:
                _TRANSLATIONS[code] = json.load(f)
        else:
            _TRANSLATIONS[code] = {}


def reload_translations():
    _TRANSLATIONS.clear()
    _load_translations()


def normalize_lang(lang: Optional[str]) -> str:
    if not lang:
        return DEFAULT_LANGUAGE
    code = str(lang).strip().lower().split('-')[0].split('_')[0]
    return code if code in SUPPORTED_LANG_CODES else DEFAULT_LANGUAGE


def get_language_label(lang: Optional[str]) -> str:
    return LANGUAGE_LABELS.get(normalize_lang(lang), LANGUAGE_LABELS[DEFAULT_LANGUAGE])


def tr(lang: Optional[str], key: str, **kwargs: Any) -> str:
    """Returns a localized string for `lang` (falling back to English)."""
    _load_translations()
    code = normalize_lang(lang)
    template = _TRANSLATIONS.get(code, {}).get(key)
    if template is None:
        template = _TRANSLATIONS.get(DEFAULT_LANGUAGE, {}).get(key, key)
    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError, IndexError):
            return template
    return template


def get_all_button_texts(key: str) -> Set[str]:
    """Returns all localized labels for a reply-keyboard button across every language."""
    _load_translations()
    result: Set[str] = set()
    for code in SUPPORTED_LANG_CODES:
        val = _TRANSLATIONS.get(code, {}).get(key)
        if val:
            result.add(val)
    return result


def get_all_menu_button_texts() -> Set[str]:
    """Returns every reply-keyboard button label across all languages (for FSM cancellation)."""
    keys = (
        'btn_prices', 'btn_signals', 'btn_new_coins', 'btn_sources',
        'btn_stats', 'btn_traders', 'btn_subscription', 'btn_interval', 'btn_language',
    )
    all_texts: Set[str] = set()
    for k in keys:
        all_texts |= get_all_button_texts(k)
    return all_texts


def format_interval(minutes: int, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    u_min = tr(lang, 'unit_min')
    u_hour = tr(lang, 'unit_hour')
    u_day = tr(lang, 'unit_day')
    if minutes < 60:
        return f"{minutes} {u_min}"
    if minutes % 1440 == 0:
        return f"{minutes // 1440} {u_day}"
    hours = minutes // 60
    rem = minutes % 60
    if rem == 0:
        return f"{hours} {u_hour}"
    return f"{hours} {u_hour} {rem} {u_min}"


def parse_interval_input(text: str) -> Optional[int]:
    """
    Parses user-entered report interval into minutes.
    Supports multilingual suffixes: m/min/мин/хв/м/dk/分, h/hr/ч/час/год/std/sa/小时/時間, d/day/д/дн/день/t/j/g/天/日.
    """
    cleaned = text.strip().lower().replace(' ', '')
    match = re.fullmatch(
        r'(\d+)(m|min|мин|хв|м|dk|分钟|分|h|hr|час|ч|год|std|sa|小时|時間|d|day|дн|день|д|t|j|g|天|日)?',
        cleaned,
    )
    if not match:
        return None
    value = int(match.group(1))
    unit = match.group(2) or 'm'
    if unit in ('m', 'min', 'мин', 'хв', 'м', 'dk', '分钟', '分'):
        return value
    if unit in ('h', 'hr', 'час', 'ч', 'год', 'std', 'sa', '小时', '時間'):
        return value * 60
    if unit in ('d', 'day', 'дн', 'день', 'д', 't', 'j', 'g', '天', '日'):
        return value * 1440
    return None


def format_pattern_name(pattern_type: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    key = f'pat_name_{pattern_type}'
    translated = tr(lang, key)
    return translated if translated != key else pattern_type


def format_pattern_desc(
    pattern_type: str,
    lang: Optional[str] = DEFAULT_LANGUAGE,
    level: Optional[float] = None,
    symbol: str = 'USDT',
) -> str:
    key = f'pat_desc_{pattern_type}'
    if level is not None and pattern_type in ('SUPPORT', 'RESISTANCE'):
        return tr(lang, key, level=format_quote_price(level, symbol))
    translated = tr(lang, key, level='')
    return translated if translated != key else pattern_type


def format_signal_label(signal: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    return tr(lang, f'signal_{signal.upper()}')


def format_sentiment_label(sentiment: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    return tr(lang, f'sent_{sentiment.upper()}')


def format_rating_label(rating: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    return tr(lang, f'rating_{rating.upper()}')


def format_source_status(status: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    return tr(lang, f'src_status_{status.lower()}')


def format_decision_type(decision_type: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    return tr(lang, f'dtype_{decision_type.upper()}')


def format_coin_summary(summary_raw: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    """Renders structured JSON coin potential metrics in `lang` (fallback to raw text for legacy rows)."""
    if not summary_raw:
        return ''
    if summary_raw.lstrip().startswith('{'):
        try:
            data = json.loads(summary_raw)
            return tr(
                lang,
                'newcoin_summary_tpl',
                age_days=float(data.get('age_days', 0)),
                quote_volume=float(data.get('quote_volume', 0)),
                spread_pct=float(data.get('spread_pct', 0)),
                bid_pct=float(data.get('bid_ratio', 0.5)) * 100.0,
                since_listing_pct=float(data.get('since_listing_pct', 0)),
                change_24h=float(data.get('change_24h', 0)),
                vol_accel=float(data.get('vol_accel', 1.0)),
            )
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return summary_raw


def format_decision_reason(reason_raw: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    """Renders structured JSON source decision explanations in `lang` (fallback to raw text for legacy rows)."""
    if not reason_raw:
        return ''
    if reason_raw.lstrip().startswith('{'):
        try:
            data = json.loads(reason_raw)
            code = data.get('code', '')
            old_name = data.get('old_name') or tr(lang, 'dec_active_pool')
            return tr(
                lang,
                f'dec_reason_{code}',
                new_name=data.get('new_name', ''),
                old_name=old_name,
                new_score=float(data.get('new_score', 0.0)),
                old_score=float(data.get('old_score', 0.0)),
                acc=float(data.get('acc', 0.0)),
            )
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return reason_raw


def format_claim_notes(notes_raw: str, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    """Renders structured JSON exchange-verification notes in `lang`."""
    if not notes_raw:
        return ''
    if notes_raw.lstrip().startswith('{'):
        try:
            data = json.loads(notes_raw)
            parts: List[str] = []
            if data.get('claimed_price') is not None and data.get('exchange_price') is not None:
                parts.append(tr(
                    lang,
                    'note_price_cmp',
                    claimed=format_price(float(data['claimed_price'])),
                    exchange=format_price(float(data['exchange_price'])),
                    err=float(data.get('price_error_pct', 0.0)),
                ))
            if data.get('target_dir') == 'BUY' and data.get('target_price') is not None:
                parts.append(tr(
                    lang,
                    'note_target_buy',
                    target=format_price(float(data['target_price'])),
                    high=format_price(float(data.get('window_high', 0.0))),
                ))
            elif data.get('target_dir') == 'SELL' and data.get('target_price') is not None:
                parts.append(tr(
                    lang,
                    'note_target_sell',
                    target=format_price(float(data['target_price'])),
                    low=format_price(float(data.get('window_low', 0.0))),
                ))
            if data.get('actual_change_pct') is not None:
                parts.append(tr(lang, 'note_exchange_move', chg=float(data['actual_change_pct'])))
            return '; '.join(parts)
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    return notes_raw


def format_reasoning_item(item: Any, lang: Optional[str] = DEFAULT_LANGUAGE) -> str:
    """Renders structured signal reasoning items in `lang`."""
    if isinstance(item, dict):
        code = item.get('code', '')
        if code == 'pattern':
            return tr(lang, 'reason_pattern', name=format_pattern_name(item.get('pattern_type', ''), lang))
        if code == 'ml_forecast':
            return tr(
                lang,
                'reason_ml_forecast',
                sig=format_signal_label(item.get('sig', 'HOLD'), lang),
                conf=float(item.get('conf', 0.5)),
            )
        params = {k: v for k, v in item.items() if k != 'code'}
        return tr(lang, f'reason_{code}', **params)
    return str(item)
