from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from config import utc_now
from i18n import DEFAULT_LANGUAGE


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
