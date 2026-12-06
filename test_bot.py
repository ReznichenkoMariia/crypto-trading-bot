import json
import os
import string
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta

import bot as trading_bot
import i18n


class FakeBinanceAPI:
    """Mock primary Binance exchange for deterministic tests."""

    def __init__(self):
        self.price_windows = {}
        self.exchange_symbols = []
        self.futures_exchange_symbols = []
        self.tickers_24h = {}
        self.first_klines = {}
        self.klines_map = {}
        self.order_books = {}

    def get_price_window_from_timestamp(self, symbol, start_dt, horizon_hours):
        return self.price_windows.get(symbol.upper())

    def get_multiple_24hr_stats(self, symbols):
        return {s: self.tickers_24h[s] for s in symbols if s in self.tickers_24h}

    def get_all_24hr_tickers(self, force_refresh=False):
        return dict(self.tickers_24h)

    def get_24hr_ticker(self, symbol):
        t = self.tickers_24h.get(symbol.upper())
        if not t:
            return {'error': 'not found'}
        return {
            'lastPrice': str(t['price']),
            'priceChangePercent': str(t['change']),
            'volume': str(t['volume']),
            'quoteVolume': str(t['quote_volume']),
            'highPrice': str(t['high']),
            'lowPrice': str(t['low']),
            'count': t['count'],
        }

    def get_exchange_info(self):
        return {'symbols': self.exchange_symbols}

    def get_futures_exchange_info(self):
        return {'symbols': self.futures_exchange_symbols}

    def get_first_listing_kline(self, symbol):
        return self.first_klines.get(symbol.upper())

    def get_klines(self, symbol, interval='1h', limit=100, start_time=None, end_time=None):
        return self.klines_map.get(symbol.upper(), self._default_klines())

    def get_order_book(self, symbol, limit=20):
        return self.order_books.get(symbol.upper(), {'bids': [], 'asks': []})

    @staticmethod
    def _default_klines(base_price=100.0, count=50):
        rows = []
        price = base_price
        for i in range(count):
            o = price
            c = price * (1.0 + (0.005 if i % 2 == 0 else -0.002))
            h = max(o, c) * 1.004
            l = min(o, c) * 0.996
            vol = 1000.0 + i * 25.0
            qvol = vol * c
            rows.append([i * 3600000, str(o), str(h), str(l), str(c), str(vol), 0, str(qvol)])
            price = c
        return rows


def _extract_placeholders(template: str):
    formatter = string.Formatter()
    return {field_name for _, field_name, _, _ in formatter.parse(template) if field_name is not None}


class TestCryptoTradingBot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, 'test_bot.db')
        self.db = trading_bot.Database(db_path=self.db_path)
        self.fake_binance = FakeBinanceAPI()

    def tearDown(self):
        self.db.close()
        self.tmpdir.cleanup()

    # 1. All 10 locales parity, placeholder parity & multilingual interval parsing
    def test_all_10_locales_complete_and_valid(self):
        i18n.reload_translations()
        self.assertEqual(i18n.DEFAULT_LANGUAGE, 'en')
        codes = [c for c, _ in i18n.SUPPORTED_LANGUAGES]
        self.assertEqual(len(codes), 10)
        for required in ('en', 'uk', 'ru', 'es', 'de', 'fr', 'pt', 'tr', 'zh', 'ja'):
            self.assertIn(required, codes)

        locales_dir = os.path.join(os.path.dirname(os.path.abspath(i18n.__file__)), 'locales')
        with open(os.path.join(locales_dir, 'en.json'), 'r', encoding='utf-8') as f:
            en_data = json.load(f)

        en_keys = set(en_data.keys())
        for code in codes:
            with open(os.path.join(locales_dir, f'{code}.json'), 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.assertEqual(set(data.keys()), en_keys, f"Key mismatch in {code}.json")
            for k, en_val in en_data.items():
                self.assertTrue(data[k].strip(), f"Empty translation for {code}.{k}")
                self.assertEqual(
                    _extract_placeholders(data[k]),
                    _extract_placeholders(en_val),
                    f"Placeholder mismatch in {code}.{k}",
                )

        # Multilingual button matching (ES & PT both use 'Idioma') & interval parsing
        lang_btns = i18n.get_all_button_texts('btn_language')
        self.assertGreaterEqual(len(lang_btns), 9)
        for expected_btn in ('Language', 'Мова', 'Язык', 'Idioma', 'Sprache', 'Langue', 'Dil', '语言', '言語'):
            self.assertIn(expected_btn, lang_btns)
        self.assertEqual(i18n.parse_interval_input('45'), 45)
        self.assertEqual(i18n.parse_interval_input('30хв'), 30)
        self.assertEqual(i18n.parse_interval_input('2год'), 120)
        self.assertEqual(i18n.parse_interval_input('3ч'), 180)
        self.assertEqual(i18n.parse_interval_input('1d'), 1440)
        self.assertEqual(i18n.parse_interval_input('2天'), 2880)
        self.assertEqual(i18n.parse_interval_input('4時間'), 240)
        self.assertIsNone(i18n.parse_interval_input('abc'))

    # 2. Default English, first-launch language selection, anytime switch & legacy DB migration
    def test_language_defaults_switching_and_legacy_migration(self):
        user = self.db.ensure_user(1001, 'new_user')
        self.assertEqual(user.language, 'en')
        self.assertFalse(user.language_selected)

        # User picks Ukrainian on first launch
        self.db.set_user_language(1001, 'uk')
        user = self.db.get_user_settings(1001)
        self.assertEqual(user.language, 'uk')
        self.assertTrue(user.language_selected)

        # User changes language anytime to Japanese, then back to English
        self.db.set_user_language(1001, 'ja')
        self.assertEqual(self.db.get_user_language(1001), 'ja')
        self.db.set_user_language(1001, 'en')
        self.assertEqual(self.db.get_user_language(1001), 'en')

        # Legacy DB migration (missing report_interval_minutes, last_report_at, language, language_selected)
        legacy_path = os.path.join(self.tmpdir.name, 'legacy.db')
        conn = sqlite3.connect(legacy_path)
        conn.execute('''
            CREATE TABLE users (
                user_id INTEGER PRIMARY KEY,
                username TEXT,
                subscribed BOOLEAN DEFAULT FALSE,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        conn.execute("INSERT INTO users (user_id, username, subscribed) VALUES (555, 'old_user', 1)")
        conn.commit()
        conn.close()

        migrated = trading_bot.Database(db_path=legacy_path)
        try:
            u = migrated.get_user_settings(555)
            self.assertTrue(u.subscribed)
            self.assertEqual(u.report_interval_minutes, trading_bot.Config.DEFAULT_REPORT_INTERVAL_MINUTES)
            self.assertEqual(u.language, 'en')
            self.assertFalse(u.language_selected)
        finally:
            migrated.close()

    # 3. Report interval scheduler
    def test_report_interval_scheduler(self):
        self.assertEqual(
            self.db.set_user_report_interval(101, 1),
            trading_bot.Config.MIN_REPORT_INTERVAL_MINUTES,
        )
        self.assertEqual(
            self.db.set_user_report_interval(101, 999999),
            trading_bot.Config.MAX_REPORT_INTERVAL_MINUTES,
        )

        self.db.set_user_subscription(101, True, 'alice')
        self.db.set_user_report_interval(101, 30)
        self.db.set_user_subscription(102, True, 'bob')
        self.db.set_user_report_interval(102, 120)
        self.db.set_user_subscription(103, False, 'charlie')

        t0 = datetime(2026, 12, 5, 12, 0, 0)
        self.assertEqual({u.user_id for u in self.db.get_due_report_users(now=t0)}, {101, 102})
        self.db.mark_user_report_sent(101, sent_at=t0)
        self.db.mark_user_report_sent(102, sent_at=t0)

        self.assertEqual(self.db.get_due_report_users(now=t0 + timedelta(minutes=20)), [])
        self.assertEqual({u.user_id for u in self.db.get_due_report_users(now=t0 + timedelta(minutes=35))}, {101})
        self.assertEqual({u.user_id for u in self.db.get_due_report_users(now=t0 + timedelta(minutes=125))}, {101, 102})

    # 4. Telegram parser, multilingual NLP & exchange primary-source margin verification
    async def test_telegram_parser_and_ai_exchange_margin_verification(self):
        sample_html = '''
        <div class="tgme_widget_message" data-post="alpha_signals/101">
          <div class="tgme_widget_message_text">🚀 $BTCUSDT LONG entry: 95200 target: 98000 strong breakout!</div>
          <time datetime="2026-12-05T10:00:00+00:00"></time>
        </div>
        <div class="tgme_widget_message" data-post="alpha_signals/102">
          <div class="tgme_widget_message_text">📉 #ETH шорт вхід 3800 ціль 3400 падіння</div>
          <time datetime="2026-12-05T11:00:00+00:00"></time>
        </div>
        '''
        parser = trading_bot.TelegramChannelParser()
        posts = parser.parse_html_posts(sample_html)
        self.assertEqual(len(posts), 2)

        self.fake_binance.tickers_24h['BTCUSDT'] = {
            'price': 98000.0, 'change': 3.2, 'volume': 50000, 'quote_volume': 4e9,
            'high': 98500, 'low': 94500, 'count': 200000,
        }
        self.fake_binance.price_windows['BTCUSDT'] = {
            'price_at_post': 95000.0, 'price_after': 97800.0, 'window_high': 98200.0, 'window_low': 94800.0,
        }
        self.fake_binance.tickers_24h['ETHUSDT'] = {
            'price': 3450.0, 'change': 4.5, 'volume': 80000, 'quote_volume': 2e9,
            'high': 3500, 'low': 3280, 'count': 150000,
        }
        self.fake_binance.price_windows['ETHUSDT'] = {
            'price_at_post': 3300.0, 'price_after': 3450.0, 'window_high': 3490.0, 'window_low': 3290.0,
        }

        analyzer = trading_bot.AISourceAnalyzer(self.fake_binance, self.db)
        src = self.db.add_information_source('@alpha_signals', 'telegram_channel', 'https://t.me/s/alpha_signals', status='candidate')

        btc_claims = await analyzer.analyze_post(src, posts[0]['post_id'], posts[0]['text'], posts[0]['timestamp'])
        self.assertEqual(len(btc_claims), 1)
        btc_claim = btc_claims[0]
        btc_claim.id = self.db.save_source_claim(btc_claim)
        ok = analyzer.verify_claim_against_exchange(btc_claim, now=datetime(2026, 12, 5, 15, 0, 0))
        self.assertTrue(ok)
        self.assertTrue(btc_claim.within_margin)

        # Structured verification notes render cleanly in multiple languages!
        en_notes = i18n.format_claim_notes(btc_claim.verification_notes, 'en')
        uk_notes = i18n.format_claim_notes(btc_claim.verification_notes, 'uk')
        ru_notes = i18n.format_claim_notes(btc_claim.verification_notes, 'ru')
        self.assertIn('Binance', en_notes)
        self.assertIn('Ціна джерела', uk_notes)
        self.assertIn('Цена источника', ru_notes)

        # Ukrainian post extraction & out-of-margin detection
        eth_claims = await analyzer.analyze_post(src, posts[1]['post_id'], posts[1]['text'], posts[1]['timestamp'])
        self.assertEqual(len(eth_claims), 1)
        self.assertEqual(eth_claims[0].claimed_direction, 'SELL')
        eth_claims[0].id = self.db.save_source_claim(eth_claims[0])
        analyzer.verify_claim_against_exchange(eth_claims[0], now=datetime(2026, 12, 5, 15, 0, 0))
        self.assertFalse(eth_claims[0].within_margin)

    # 5. Source relevance evaluation, old-vs-new replacement, and localized decision rendering
    async def test_source_replacement_and_multilingual_decision_rendering(self):
        manager = trading_bot.SourceRelevanceManager(self.db, self.fake_binance)
        now = datetime(2026, 12, 5, 18, 0, 0)

        self.fake_binance.price_windows['BTCUSDT'] = {
            'price_at_post': 100000.0, 'price_after': 103000.0, 'window_high': 103500.0, 'window_low': 99800.0,
        }
        old_src = self.db.add_information_source('@old_noisy', 'telegram_channel', 'https://t.me/s/old_noisy', status='active')
        for i in range(4):
            self.db.save_source_claim(trading_bot.SourceClaim(
                id=None, source_id=old_src.id, source_name=old_src.name,
                external_post_id=f'old/{i}', symbol='BTCUSDT', claimed_direction='SELL',
                claimed_price=112000.0, target_price=92000.0, ai_confidence=0.8, ai_quality_score=0.4,
                ai_summary='Wrong sell', raw_text='BTC SHORT', post_timestamp=now - timedelta(hours=6 + i),
            ))

        new_src = self.db.add_information_source('@new_accurate', 'telegram_channel', 'https://t.me/s/new_accurate', status='candidate')
        for i in range(4):
            self.db.save_source_claim(trading_bot.SourceClaim(
                id=None, source_id=new_src.id, source_name=new_src.name,
                external_post_id=f'new/{i}', symbol='BTCUSDT', claimed_direction='BUY',
                claimed_price=100400.0, target_price=103200.0, ai_confidence=0.85, ai_quality_score=0.9,
                ai_summary='Accurate buy', raw_text='BTC LONG', post_timestamp=now - timedelta(hours=5 + i),
            ))

        decisions = manager.evaluate_and_reconcile_sources(now=now)
        rep = [d for d in decisions if d.decision_type == 'REPLACED']
        self.assertEqual(len(rep), 1)
        self.assertEqual(self.db.get_information_source_by_name('@old_noisy').status, 'archived')
        self.assertEqual(self.db.get_information_source_by_name('@new_accurate').status, 'active')

        # Verify decision reason renders natively in EN, UK, RU, ES, JA
        self.assertIn('outperformed', i18n.format_decision_reason(rep[0].reason, 'en'))
        self.assertIn('перевершило', i18n.format_decision_reason(rep[0].reason, 'uk'))
        self.assertIn('превзошел', i18n.format_decision_reason(rep[0].reason, 'ru'))
        self.assertIn('superó', i18n.format_decision_reason(rep[0].reason, 'es'))
        self.assertIn('入れ替えました', i18n.format_decision_reason(rep[0].reason, 'ja'))

    # 6. New coin discovery, delisted pruning, progressive inspection & multilingual coin summary
    def test_new_coin_discovery_delisted_pruning_and_multilingual_summary(self):
        now = trading_bot.utc_now()
        # Simulate a delisted coin currently in general list
        self.db.upsert_coin(trading_bot.CoinInfo(symbol='DEADCOINUSDT', base_asset='DEADCOIN', in_general_list=True))
        self.assertIn('DEADCOINUSDT', self.db.get_general_symbols())

        self.fake_binance.exchange_symbols = [
            {'symbol': 'BTCUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'baseAsset': 'BTC'},
            {'symbol': 'USDCUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'baseAsset': 'USDC'},
            {'symbol': 'NOVAGEMSUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'baseAsset': 'NOVAGEMS'},
            {'symbol': 'OLDCOINUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'baseAsset': 'OLDCOIN'},
        ]
        self.fake_binance.tickers_24h = {
            'BTCUSDT': {'price': 96000.0, 'change': 2.0, 'volume': 20000, 'quote_volume': 1.9e9, 'high': 97000, 'low': 94000, 'count': 500000},
            'NOVAGEMSUSDT': {'price': 2.50, 'change': 18.5, 'volume': 40_000_000, 'quote_volume': 100_000_000.0, 'high': 2.65, 'low': 2.05, 'count': 250_000},
            'OLDCOINUSDT': {'price': 10.0, 'change': 2.0, 'volume': 5_000_000, 'quote_volume': 50_000_000.0, 'high': 10.5, 'low': 9.8, 'count': 50_000},
        }
        self.fake_binance.first_klines = {
            'NOVAGEMSUSDT': (now - timedelta(days=5), 1.80),
            'OLDCOINUSDT': (now - timedelta(days=400), 5.0),
        }
        self.fake_binance.order_books = {
            'NOVAGEMSUSDT': {
                'bids': [['2.499', '50000'], ['2.495', '80000']],
                'asks': [['2.501', '30000'], ['2.505', '40000']],
            }
        }
        nova_klines = []
        p = 2.10
        for i in range(24):
            o, c = p, p * 1.008
            qvol = 1_000_000.0 if i < 18 else 3_000_000.0
            nova_klines.append([i * 3600000, str(o), str(c * 1.005), str(o * 0.995), str(c), '1000', 0, str(qvol)])
            p = c
        self.fake_binance.klines_map['NOVAGEMSUSDT'] = nova_klines

        analyzer = trading_bot.NewCoinAnalyzer(self.fake_binance, self.db, min_symbols_for_prune=1)
        discovered = analyzer.discover_and_analyze_new_coins()

        # Delisted coin automatically pruned!
        self.assertNotIn('DEADCOINUSDT', self.db.get_general_symbols())
        self.assertEqual(self.db.get_coin('DEADCOINUSDT').potential_rating, 'DELISTED')

        # New high-potential coin discovered and auto-added to general list
        self.assertEqual([c.symbol for c in discovered], ['NOVAGEMSUSDT'])
        nova = self.db.get_coin('NOVAGEMSUSDT')
        self.assertTrue(nova.in_general_list)
        self.assertEqual(nova.potential_rating, 'HIGH')

        # Multilingual rendering of exchange summary
        self.assertIn('Age:', i18n.format_coin_summary(nova.potential_summary, 'en'))
        self.assertIn('Вік на біржі', i18n.format_coin_summary(nova.potential_summary, 'uk'))
        self.assertIn('Возраст на бирже', i18n.format_coin_summary(nova.potential_summary, 'ru'))
        self.assertIn('上线天数', i18n.format_coin_summary(nova.potential_summary, 'zh'))

    # 7. Anti-spam alert cooldowns + full localized UI & reports across languages
    async def test_alert_cooldowns_and_multilingual_bot_rendering(self):
        dummy_token = '123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk'
        tg_bot = trading_bot.TelegramBot(dummy_token, database=self.db, binance_api=self.fake_binance)
        try:
            t0 = datetime(2026, 12, 5, 12, 0, 0)
            pat = trading_bot.PatternSignal('BTCUSDT', 'SUPPORT', '1h', 0.8, 95000.0, t0, level=94500.0)
            self.assertTrue(tg_bot.should_emit_pattern_alert(pat, now=t0))
            self.db.save_pattern_signal(pat)
            # Duplicate 5 minutes later MUST be suppressed!
            self.assertFalse(tg_bot.should_emit_pattern_alert(pat, now=t0 + timedelta(minutes=5)))
            # After 5 hours (> 4h cooldown) it can fire again
            self.assertTrue(tg_bot.should_emit_pattern_alert(pat, now=t0 + timedelta(hours=5)))

            # Price alert cooldown
            self.assertTrue(tg_bot.should_emit_price_alert('BTCUSDT', 95000.0, 4.0, now=t0))
            # 5 minutes later at nearly same price -> suppressed!
            self.assertFalse(tg_bot.should_emit_price_alert('BTCUSDT', 95200.0, 4.2, now=t0 + timedelta(minutes=5)))
            # Additional >= 3% move -> allowed even within cooldown!
            self.assertTrue(tg_bot.should_emit_price_alert('BTCUSDT', 98500.0, 7.5, now=t0 + timedelta(minutes=10)))

            # Volume alert cooldown
            self.assertTrue(tg_bot.should_emit_volume_alert('BTCUSDT', now=t0))
            self.assertFalse(tg_bot.should_emit_volume_alert('BTCUSDT', now=t0 + timedelta(minutes=10)))
            self.assertTrue(tg_bot.should_emit_volume_alert('BTCUSDT', now=t0 + timedelta(hours=4)))

            # Validate keyboards & reports across ALL 10 languages
            self.fake_binance.tickers_24h['BTCUSDT'] = {
                'price': 96000.0, 'change': 2.5, 'volume': 10000, 'quote_volume': 960_000_000.0,
                'high': 97000.0, 'low': 93000.0, 'count': 100000,
            }
            self.db.set_user_subscription(42, True, 'polyglot')
            self.db.subscribe_user_to_coin(42, 'BTCUSDT')

            for code, _ in i18n.SUPPORTED_LANGUAGES:
                self.db.set_user_language(42, code)
                user = self.db.get_user_settings(42)

                keyboards = [
                    tg_bot.get_language_keyboard(code, is_initial=True),
                    tg_bot.get_language_keyboard(code, is_initial=False),
                    tg_bot.get_paginated_symbols_keyboard('price', 0, 42, code),
                    tg_bot.get_paginated_symbols_keyboard('enhanced', 0, 42, code),
                    tg_bot.get_paginated_symbols_keyboard('mycoin', 0, 42, code),
                    tg_bot.get_new_coins_keyboard(0, 42, code),
                    tg_bot.get_coin_action_keyboard('BTCUSDT', 42, 'n', code),
                    tg_bot.get_interval_keyboard(60, code),
                    tg_bot.get_sources_keyboard(code),
                    tg_bot.get_cancel_keyboard(code),
                ]
                for kb in keyboards:
                    for row in kb.inline_keyboard:
                        for btn in row:
                            if btn.callback_data:
                                self.assertLessEqual(len(btn.callback_data.encode('utf-8')), 64)

                report = await tg_bot.build_user_report(user)
                self.assertIn('BTCUSDT', report)
                sig = tg_bot.signal_generator.generate_enhanced_signal('BTCUSDT', '1h')
                card = tg_bot.format_enhanced_signal_card(sig, code)
                self.assertIn('BTCUSDT', card)
                dash = tg_bot.format_sources_dashboard(code)
                self.assertIn('Binance', dash)
        finally:
            await tg_bot.bot.session.close()

    # 8. Manual addition of coins outside the default list (incl. 1-letter, 1000* and Futures-only)
    async def test_manual_coin_addition(self):
        valid, invalid = trading_bot.parse_coin_symbols('tia, $ENA fet/usdt JUPUSDT s tia usdt 123 ???')
        self.assertEqual(valid, ['TIAUSDT', 'ENAUSDT', 'FETUSDT', 'JUPUSDT', 'SUSDT'])
        self.assertEqual(invalid, ['usdt', '123', '???'])

        self.fake_binance.tickers_24h = {
            'BTCUSDT': {'price': 96000.0, 'change': 1.0, 'volume': 1, 'quote_volume': 1e9, 'high': 1, 'low': 1, 'count': 1000, 'market': 'spot'},
            'TIAUSDT': {'price': 5.2, 'change': 3.1, 'volume': 1, 'quote_volume': 4e7, 'high': 5.5, 'low': 5.0, 'count': 9000, 'market': 'spot'},
            'ENAUSDT': {'price': 0.8, 'change': -1.2, 'volume': 1, 'quote_volume': 2e7, 'high': 0.9, 'low': 0.7, 'count': 8000, 'market': 'spot'},
            'FARTCOINUSDT': {'price': 1.15, 'change': 12.4, 'volume': 1, 'quote_volume': 8e7, 'high': 1.25, 'low': 0.98, 'count': 45000, 'market': 'futures'},
            '1000RATSUSDT': {'price': 0.09, 'change': 5.0, 'volume': 1, 'quote_volume': 1e7, 'high': 0.1, 'low': 0.08, 'count': 12000, 'market': 'futures'},
            'HALTEDUSDT': {'price': 1.0, 'change': 0.0, 'volume': 0, 'quote_volume': 0.0, 'high': 1, 'low': 1, 'count': 0, 'market': 'spot'},
        }
        tg_bot = trading_bot.TelegramBot(
            '123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk', database=self.db, binance_api=self.fake_binance
        )
        try:
            result = tg_bot.add_custom_coins_for_user(77, 'TIA ena halted NOPECOIN')
            self.assertEqual(result['added'], ['TIAUSDT', 'ENAUSDT'])
            self.assertEqual(result['not_found'], ['HALTEDUSDT', 'NOPECOINUSDT'])
            self.assertFalse(result['error'])

            # Coin is tracked and in the user's list, but not pushed into the shared general list
            tia = self.db.get_coin('TIAUSDT')
            self.assertIsNotNone(tia)
            self.assertFalse(tia.in_general_list)
            self.assertNotIn('TIAUSDT', self.db.get_general_symbols())
            self.assertIn('TIAUSDT', self.db.get_user_subscribed_coins(77))

            # Adding again reports it as already present
            again = tg_bot.add_custom_coins_for_user(77, 'tiausdt')
            self.assertEqual(again['existing'], ['TIAUSDT'])
            self.assertEqual(again['added'], [])

            # Added coins appear first in the user's Prices keyboard, with an "Add coin" button
            kb = tg_bot.get_paginated_symbols_keyboard('price', 0, 77, 'en')
            callbacks = [b.callback_data for row in kb.inline_keyboard for b in row]
            self.assertEqual(callbacks[0], 'price_ENAUSDT')
            self.assertIn('price_TIAUSDT', callbacks[:2])
            self.assertIn('coin_add', callbacks)
            # Other users do not see someone else's custom coins
            other_cbs = [b.callback_data for row in tg_bot.get_paginated_symbols_keyboard('price', 0, 78, 'en').inline_keyboard for b in row]
            self.assertNotIn('price_TIAUSDT', other_cbs)

            # Futures-only coin & 1000* contract alias resolution
            fut_res = tg_bot.add_custom_coins_for_user(77, 'FARTCOIN rats')
            self.assertEqual(fut_res['added'], ['FARTCOINUSDT', '1000RATSUSDT'])
            fut_dup = tg_bot.add_custom_coins_for_user(77, 'rats')
            self.assertEqual(fut_dup['existing'], ['1000RATSUSDT'])

            # Futures-only coin is NOT pruned as DELISTED during new-coin exchange scan
            self.fake_binance.exchange_symbols = [
                {'symbol': 'BTCUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'baseAsset': 'BTC'},
            ]
            self.fake_binance.futures_exchange_symbols = [
                {'symbol': 'FARTCOINUSDT', 'status': 'TRADING', 'quoteAsset': 'USDT', 'baseAsset': 'FARTCOIN'},
            ]
            analyzer = trading_bot.NewCoinAnalyzer(self.fake_binance, self.db, min_symbols_for_prune=1)
            analyzer.discover_and_analyze_new_coins()
            self.assertNotEqual(self.db.get_coin('FARTCOINUSDT').potential_rating, 'DELISTED')

            # Exchange unavailable -> error message, nothing added
            self.fake_binance.tickers_24h = {}
            failed = tg_bot.add_custom_coins_for_user(77, 'SUI')
            self.assertTrue(failed['error'])

            for code, _ in i18n.SUPPORTED_LANGUAGES:
                text = tg_bot.format_add_coins_result(result, code)
                self.assertIn('TIAUSDT', text)
                self.assertIn('NOPECOINUSDT', text)
                self.assertIn('10', i18n.tr(code, 'add_coin_prompt', max=10))
                self.assertIn('/add_coin', i18n.tr(code, 'help_text'))
        finally:
            await tg_bot.bot.session.close()

    # 9. BinanceAPI Spot-first + USD-M Futures automatic fallback
    def test_binance_api_futures_fallback(self):
        api = object.__new__(trading_bot.BinanceAPI)
        api.api_key = ''
        api.api_secret = ''
        api.base_url = 'https://api.binance.com/api/v3'
        api.futures_base_url = 'https://fapi.binance.com/fapi/v1'
        api._bulk_lock = trading_bot.threading.Lock()
        api._bulk_cache = {}
        api._bulk_cache_ts = 0.0
        api._futures_only_symbols = set()

        calls = []

        def fake_req(endpoint, params=None, signed=False, base_url=None, quiet_400=False):
            target = base_url or api.base_url
            calls.append((target, endpoint, dict(params or {})))
            if endpoint == 'ticker/24hr' and not params:
                if target == api.base_url:
                    return [
                        {'symbol': 'BTCUSDT', 'lastPrice': '96000', 'priceChangePercent': '2.0',
                         'volume': '100', 'quoteVolume': '9600000', 'highPrice': '97000', 'lowPrice': '95000', 'count': 5000},
                    ]
                return [
                    {'symbol': 'BTCUSDT', 'lastPrice': '96050', 'priceChangePercent': '2.1',
                     'volume': '200', 'quoteVolume': '19200000', 'highPrice': '97050', 'lowPrice': '95050', 'count': 8000},
                    {'symbol': 'BTCUSDT_261225', 'lastPrice': '99000', 'priceChangePercent': '1.0',
                     'volume': '10', 'quoteVolume': '990000', 'highPrice': '99500', 'lowPrice': '98500', 'count': 50},
                    {'symbol': 'FARTCOINUSDT', 'lastPrice': '1.23', 'priceChangePercent': '9.5',
                     'volume': '500000', 'quoteVolume': '615000', 'highPrice': '1.30', 'lowPrice': '1.10', 'count': 3200},
                ]
            if endpoint == 'ticker/24hr' and params.get('symbol') == 'KASUSDT':
                if target == api.base_url:
                    return {'error': '400 Bad Request', 'status_code': 400}
                return {'symbol': 'KASUSDT', 'lastPrice': '0.15', 'priceChangePercent': '4.2', 'count': 1200}
            return {'error': 'not found', 'status_code': 400}

        api._make_request = fake_req

        tickers = api.get_all_24hr_tickers(force_refresh=True)
        self.assertEqual(tickers['BTCUSDT']['price'], 96000.0)
        self.assertEqual(tickers['BTCUSDT']['market'], 'spot')
        self.assertEqual(tickers['FARTCOINUSDT']['price'], 1.23)
        self.assertEqual(tickers['FARTCOINUSDT']['market'], 'futures')
        self.assertNotIn('BTCUSDT_261225', tickers)
        self.assertIn('FARTCOINUSDT', api._futures_only_symbols)

        # Uncached futures-only symbol falls back from Spot 400 to Futures and caches routing
        calls.clear()
        kas = api.get_24hr_ticker('KASUSDT')
        self.assertEqual(kas['lastPrice'], '0.15')
        self.assertEqual(len(calls), 2)
        self.assertIn('KASUSDT', api._futures_only_symbols)

        calls.clear()
        kas2 = api.get_24hr_ticker('KASUSDT')
        self.assertEqual(kas2['lastPrice'], '0.15')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], api.futures_base_url)

    # 10. Adaptive formatting, aliases, non-USDT pairs, My Coins isolation & report truncation note
    async def test_formatting_aliases_isolation_and_report_overflow(self):
        # Micro-cap & high-value formatting (no $0.0000 and no scientific notation)
        self.assertEqual(trading_bot.format_quote_price(0.00001234, 'PEPEUSDT'), '$0.00001234')
        self.assertEqual(trading_bot.format_quote_price(104523.45, 'BTCUSDT'), '$104,523.45')
        self.assertEqual(trading_bot.format_quote_price(0.0581, 'FARTCOINUSDT'), '$0.0581')
        self.assertEqual(trading_bot.format_quote_price(0.0362, 'ETHBTC'), '0.0362 BTC')
        self.assertEqual(trading_bot.format_macd(0.00000123), '0.00000123')
        self.assertIn('$0.00001234', i18n.format_pattern_desc('SUPPORT', 'en', level=0.00001234, symbol='PEPEUSDT'))

        self.fake_binance.tickers_24h = {
            'POLUSDT': {'price': 0.55, 'change': 2.0, 'volume': 1, 'quote_volume': 5e7, 'high': 0.6, 'low': 0.5, 'count': 5000, 'market': 'spot'},
            'SUSDT': {'price': 0.72, 'change': 4.1, 'volume': 1, 'quote_volume': 4e7, 'high': 0.75, 'low': 0.68, 'count': 6000, 'market': 'spot'},
            'ETHBTC': {'price': 0.0362, 'change': -0.5, 'volume': 1, 'quote_volume': 1200, 'high': 0.037, 'low': 0.035, 'count': 9000, 'market': 'spot'},
            'EURCOINUSDC': {'price': 1.08, 'change': 0.2, 'volume': 1, 'quote_volume': 2e6, 'high': 1.09, 'low': 1.07, 'count': 800, 'market': 'spot'},
            'FARTCOINUSDT': {'price': 0.0581, 'change': 8.5, 'volume': 1, 'quote_volume': 8e7, 'high': 0.06, 'low': 0.05, 'count': 30000, 'market': 'futures'},
        }
        tg_bot = trading_bot.TelegramBot(
            '123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk', database=self.db, binance_api=self.fake_binance
        )
        try:
            res = tg_bot.add_custom_coins_for_user(10, 'MATIC ftm ETH/BTC EURCOIN FARTCOIN')
            self.assertEqual(res['added'], ['POLUSDT', 'SUSDT', 'ETHBTC', 'EURCOINUSDC', 'FARTCOINUSDT'])
            self.assertIn('MATIC → POLUSDT', res['renamed'])
            self.assertIn('FTM → SUSDT', res['renamed'])
            rendered = tg_bot.format_add_coins_result(res, 'en')
            self.assertIn('FARTCOINUSDT [Futures]', rendered)
            self.assertIn('MATIC → POLUSDT', rendered)

            # My Coins puts user 10's subscribed coins FIRST and hides private coins from user 20
            kb10 = tg_bot.get_paginated_symbols_keyboard('mycoin', 0, 10, 'en')
            cbs10 = [b.callback_data for row in kb10.inline_keyboard for b in row]
            self.assertIn('toggle_sub_FARTCOINUSDT_m_0', cbs10[:5])

            kb20 = tg_bot.get_paginated_symbols_keyboard('mycoin', 0, 20, 'en')
            cbs20 = [b.callback_data for row in kb20.inline_keyboard for b in row]
            self.assertNotIn('toggle_sub_FARTCOINUSDT_m_0', cbs20)
            self.assertNotIn('toggle_sub_ETHBTC_m_0', cbs20)

            # Report overflow note when user subscribes to >10 coins
            for sym in trading_bot.Config.SYMBOLS[:12]:
                self.db.subscribe_user_to_coin(30, sym)
            u30 = self.db.get_user_settings(30)
            report = await tg_bot.build_user_report(u30)
            self.assertIn('2 more coins', report)
        finally:
            await tg_bot.bot.session.close()

    # 11. Nested HTML divs, trader_signals dedup, persistent cooldowns, WAL, retention & admin guard
    async def test_parser_nested_divs_dedup_persistence_admin_and_forbidden(self):
        nested_html = '''
        <div class="tgme_widget_message" data-post="chan/501">
          <div class="tgme_widget_message_text">
            $BTCUSDT LONG
            <div class="quote_block">entry: 95000</div>
            target: 99500 breakout confirmed
          </div>
          <time datetime="2026-12-05T10:00:00+00:00"></time>
        </div>
        '''
        posts = trading_bot.TelegramChannelParser().parse_html_posts(nested_html)
        self.assertEqual(len(posts), 1)
        self.assertIn('entry: 95000', posts[0]['text'])
        self.assertIn('target: 99500', posts[0]['text'])

        # SQLite WAL mode & trader_signals deduplication
        mode = self.db.conn.execute('PRAGMA journal_mode').fetchone()[0]
        self.assertEqual(mode.lower(), 'wal')
        ts_now = trading_bot.utc_now()
        sig = trading_bot.TraderSignal('@chan', 'BTCUSDT', 'BUY', 0.8, 'Long', ts_now, 95000.0)
        self.assertTrue(self.db.save_trader_signal(sig))
        self.assertFalse(self.db.save_trader_signal(sig))
        self.assertEqual(len(self.db.get_recent_trader_signals(hours=1)), 1)

        # Retention cleanup removes stale rows and keeps recent ones
        old_ts = ts_now - timedelta(days=45)
        self.db.save_trader_signal(trading_bot.TraderSignal('@chan', 'ETHUSDT', 'SELL', 0.7, 'Old', old_ts, 3000.0))
        self.db.save_pattern_signal(trading_bot.PatternSignal('ETHUSDT', 'HAMMER', '1h', 0.7, 3000.0, old_ts))
        deleted = self.db.cleanup_old_records(retention_days=30)
        self.assertEqual(deleted['trader_signals'], 1)
        self.assertEqual(deleted['pattern_signals'], 1)
        self.assertEqual(len(self.db.get_recent_trader_signals(hours=1)), 1)

        # Persistent price & volume alert cooldowns survive bot restart
        t0 = datetime(2026, 12, 5, 12, 0, 0)
        bot1 = trading_bot.TelegramBot(
            '123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk', database=self.db, binance_api=self.fake_binance
        )
        try:
            self.assertTrue(bot1.should_emit_price_alert('BTCUSDT', 95000.0, 4.0, now=t0))
            self.assertTrue(bot1.should_emit_volume_alert('BTCUSDT', now=t0))
        finally:
            await bot1.bot.session.close()

        bot2 = trading_bot.TelegramBot(
            '123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk', database=self.db, binance_api=self.fake_binance
        )
        try:
            # Fresh in-memory MonitoringState still suppresses alert via SQLite cooldown table
            self.assertFalse(bot2.should_emit_price_alert('BTCUSDT', 95100.0, 4.1, now=t0 + timedelta(minutes=20)))
            self.assertFalse(bot2.should_emit_volume_alert('BTCUSDT', now=t0 + timedelta(minutes=20)))

            # ADMIN_IDS enforcement (and cleanup after test)
            prev_admins = list(trading_bot.Config.ADMIN_IDS)
            try:
                trading_bot.Config.ADMIN_IDS = [999]
                self.assertTrue(trading_bot.Config.is_admin(999))
                self.assertFalse(trading_bot.Config.is_admin(123))
                user_cbs = [b.callback_data for r in bot2.get_sources_keyboard('en', user_id=123).inline_keyboard for b in r]
                admin_cbs = [b.callback_data for r in bot2.get_sources_keyboard('en', user_id=999).inline_keyboard for b in r]
                self.assertNotIn('src_add', user_cbs)
                self.assertIn('src_add', admin_cbs)
            finally:
                trading_bot.Config.ADMIN_IDS = prev_admins

            # TelegramForbiddenError auto-unsubscribes blocked user
            from aiogram.exceptions import TelegramForbiddenError
            from aiogram.methods import SendMessage
            self.db.set_user_subscription(505, True, 'blocked_user')

            async def raise_forbidden(*args, **kwargs):
                raise TelegramForbiddenError(method=SendMessage(chat_id=505, text='x'), message='Forbidden: bot was blocked')

            bot2.bot.send_message = raise_forbidden
            ok = await bot2._send_to_subscriber(505, 'test alert')
            self.assertFalse(ok)
            self.assertFalse(self.db.get_user_settings(505).subscribed)
        finally:
            await bot2.bot.session.close()

    # 12. RSI edge case, MACD parity & scale-invariant ML features
    def test_rsi_all_gains_and_ml_training(self):
        import numpy as np
        self.assertEqual(trading_bot.TradingSignalGenerator.calculate_rsi([float(i) for i in range(1, 25)]), 100.0)

        # MACD formula parity between MLPredictor and TradingSignalGenerator (adjust=False)
        series = [100.0 + (i % 7) * 0.8 + i * 0.2 for i in range(60)]
        self.assertEqual(
            trading_bot.MLPredictor._calculate_macd(series),
            trading_bot.TradingSignalGenerator.calculate_macd(series),
        )

        # Scale invariance: multiplying prices by 10,000x yields identical ML feature vector
        predictor = trading_bot.MLPredictor()
        closes_low = np.array(series, dtype=float) * 0.0005
        closes_high = np.array(series, dtype=float) * 5.0
        vols = np.linspace(1000.0, 2000.0, len(series))
        f_low = predictor._features_from_arrays(closes_low, vols)
        f_high = predictor._features_from_arrays(closes_high, vols)
        self.assertTrue(np.allclose(f_low, f_high, rtol=1e-9, atol=1e-12))

        klines = []
        price = 100.0
        for i in range(160):
            o = price
            delta = 0.015 if (i // 5) % 2 == 0 else -0.014
            c = price * (1.0 + delta)
            klines.append([i * 3600000, str(o), str(max(o, c) * 1.005), str(min(o, c) * 0.995), str(c), str(1000 + i * 10), 0, '100000'])
            price = c
        self.fake_binance.klines_map['BTCUSDT'] = klines
        self.assertTrue(predictor.train_from_exchange(self.fake_binance, ['BTCUSDT']))
        feats = predictor.prepare_features('BTCUSDT', self.fake_binance)
        sig, conf = predictor.predict(feats)
        self.assertIn(sig, ('BUY', 'SELL'))
        self.assertGreaterEqual(conf, 0.5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
