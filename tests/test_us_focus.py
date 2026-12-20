import json
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

from requests import ReadTimeout

from agent.evidence import build_catalog
from agent.run_daily import run_market
from agent.subscription_roles import SubscriptionRoles
from agent.us_forecast import VERSION, feedback, forecast_path, forecast_window, reference_session, settle_forecasts, validate_lock
from agent.analysis import write_log
from agent.us_focus import SYMBOLS, fetch_histories, gather_forecast
from evals.experiments import canonical_hash
from servers.us_research_sources import (BACKUP_PRICE_SOURCE, PRICE_SOURCE, parse_issuer_feed,
                                         parse_nasdaq_bars, parse_stock_analysis_bars)


class USFocusTests(unittest.IsolatedAsyncioTestCase):
    def test_backup_uses_close_and_verifies_instrument_table_and_prices(self):
        end = date(2026, 12, 18)
        dates = [(end - timedelta(days=i)).isoformat() for i in range(65)]
        columns = [dates, [123]*65, [130]*65, [120]*65, [125]*65, [124]*65, [1000]*65]

        def page(values):
            adjusted = '"a",' if len(values) == 7 else ''
            return ('<link rel="canonical" href="https://stockanalysis.com/stocks/nvda/history/"/>'
                    '<div>NASDAQ: NVDA · Real-Time Price · USD</div>'
                    'cols:["t","o","h","l","c",' + adjusted + '"v"],v:' + json.dumps(values)).encode()

        for table in (columns, columns[:5] + columns[-1:]):
            bar = parse_stock_analysis_bars(page(table), 'NVDA', end.isoformat())[-1]
            self.assertEqual((bar['close'], bar['volume']), (125, 1000))
        precise = page(columns[:-1] + [[265504113.00000003]*65])
        self.assertEqual(parse_stock_analysis_bars(precise, 'NVDA', end.isoformat())[-1]['volume'], 265504113)
        for raw in (page(columns).replace(b'NVDA', b'AMD'), page(columns) * 2,
                    page(columns[:-1] + [[1000.1]*65]),
                    page([dates[:1]] + columns[1:]), page([dates[:1]*65] + columns[1:]),
                    page(columns[:-1] + [[0]*65]), page(columns[:4] + [[131]*65] + columns[5:]),
                    page(columns[:4] + [[float('nan')]*65] + columns[5:])):
            with self.assertRaises(ValueError):
                parse_stock_analysis_bars(raw, 'NVDA', end.isoformat())
        with self.assertRaises(ValueError):
            parse_stock_analysis_bars(page(columns), 'NVDA', '2026-12-17')

    async def test_primary_lag_allowed_and_one_timeout_switches_entire_batch(self):
        completed = ['2026-12-16', '2026-12-17', '2026-12-18']
        bars = [{'date': (date(2026, 12, 17)-timedelta(days=i)).isoformat()} for i in range(60)]
        backup_bars = bars + [{'date': completed[-1]}]
        with patch('agent.us_focus.nasdaq_bars', return_value=bars) as primary, \
                patch('agent.us_focus.stock_analysis_bars', return_value=backup_bars) as backup:
            day, _, source = await fetch_histories(completed)
            self.assertEqual((day, source), (completed[-2], PRICE_SOURCE))
            backup.assert_not_called()
            def partial_failure(symbol, session, *, require_session):
                if symbol == 'AMD':
                    raise ReadTimeout()
                return bars
            primary.side_effect = partial_failure
            day, batch, source = await fetch_histories(completed)
            self.assertEqual((day, source), (completed[-1], BACKUP_PRICE_SOURCE))
            self.assertEqual(batch, dict.fromkeys(SYMBOLS, backup_bars))
            self.assertEqual(backup.call_count, 3)

    async def test_backup_reaches_indicators_and_settlement_without_model(self):
        now = datetime(2026, 12, 18, 17, tzinfo=ZoneInfo('America/New_York'))
        window, _ = forecast_window(now)
        bars = [{'date': (now.date()-timedelta(days=i)).isoformat(), 'close': 200-i, 'volume': 1000}
                for i in reversed(range(65))]
        with patch('agent.us_focus.nasdaq_bars', side_effect=ReadTimeout()), \
                patch('agent.us_focus.stock_analysis_bars', return_value=bars), \
                patch('agent.us_focus.settle_forecasts') as settle, \
                patch('agent.us_focus.forecast_path') as path, \
                patch('agent.us_focus.issuer_news', return_value={'information_cutoff_at': now.isoformat()}), \
                patch('agent.us_focus.feedback', return_value={}):
            path.return_value.exists.return_value = False
            day, snapshot, news = await gather_forecast(window)
        self.assertEqual(day, '2026-12-18')
        self.assertEqual(news['forecast']['target_session'], '2026-12-21')
        self.assertEqual([row['data_source'] for row in snapshot], [BACKUP_PRICE_SOURCE]*3)
        self.assertEqual(settle.call_args.kwargs['price_source'], BACKUP_PRICE_SOURCE)

    async def test_stale_primary_and_broken_backup_stop_before_research(self):
        with patch('agent.us_focus.nasdaq_bars', return_value=[{'date': '2026-12-16'}]), \
                patch('agent.us_focus.stock_analysis_bars', side_effect=ReadTimeout('private details')):
            with self.assertRaisesRegex(RuntimeError, 'Nasdaq.*Stock Analysis.*ReadTimeout') as error:
                await fetch_histories(['2026-12-17', '2026-12-18'])
            self.assertNotIn('private details', str(error.exception))

    async def test_us_technical_role_uses_real_snapshot_without_account_or_model(self):
        context = {'date': '2026-11-25', 'symbols': ['NVDA'], 'account': None,
                   'research_cutoff_at': '2026-11-27T08:00:00-05:00',
                   'regular_close_at': '2026-11-25T16:00:00-05:00',
                   'snapshot': [{'symbol': 'NVDA', 'date': '2026-11-25', 'close': 149.30,
                                 'volume': 100_000, 'data_source': PRICE_SOURCE}],
                   'fundamentals': [], 'forecast': {'horizon_days': 1}, 'forecast_feedback': {}}
        with patch('agent.subscription_roles.SubscriptionClient') as client:
            client.return_value.complete = AsyncMock()
            roles = SubscriptionRoles(context, 'us', '', 'test')
            result = json.loads(await roles.call('technical-analyst', ''))
            client.return_value.complete.assert_not_awaited()
        evidence = result['claims'][0]['evidence']
        self.assertEqual(len(evidence['supporting_ids']), 1)
        self.assertEqual(evidence['contradicting_ids'], [])
        self.assertIsNone(roles.context['paper_account'])

    def test_calendar_skips_thanksgiving_and_recognizes_early_close(self):
        zone = ZoneInfo('America/New_York')
        holiday = datetime(2026, 11, 26, 17, 30, tzinfo=zone)
        self.assertEqual(forecast_window(holiday), (None, 'us_exchange_holiday'))
        early = datetime(2026, 11, 27, 13, 5, tzinfo=zone)
        window, reason = forecast_window(early)
        self.assertIsNone(reason)
        self.assertEqual(window['target_session'], '2026-11-30')
        self.assertEqual(window['completed']['2026-11-27'], early.replace(minute=0))
        self.assertEqual(forecast_window(early.replace(hour=12))[1], 'us_regular_session_still_open')
        preopen, reason = forecast_window(early.replace(hour=8))
        self.assertIsNone(reason)
        self.assertEqual(preopen['target_session'], '2026-11-27')
        self.assertEqual(preopen['target_close_at'], '2026-11-27T13:00:00-05:00')

    def test_forecast_uses_latest_common_close_with_one_session_lag(self):
        histories = {'NVDA': [{'date': '2026-11-25'}, {'date': '2026-11-27'}],
                     'AMD': [{'date': '2026-11-25'}]}
        completed = ['2026-11-24', '2026-11-25', '2026-11-27']
        self.assertEqual(reference_session(histories, completed), '2026-11-25')
        histories['AMD'] = [{'date': '2026-11-24'}]
        self.assertIsNone(reference_session(histories, completed))

    def test_only_a_frozen_forecast_with_target_close_enters_feedback(self):
        target = '2026-11-27'
        frozen = {'protocol': VERSION, 'target_session': target, 'reference_session': '2026-11-25',
                  'information_cutoff_at': target + 'T08:00:00-05:00',
                  'target_open_at': target + 'T09:30:00-05:00', 'target_close_at': target + 'T13:00:00-05:00',
                  'horizon_days': 1, 'references': {'NVDA': {'close': 150, 'baseline_direction': 'down'}}}
        report_at = target + 'T08:05:00-05:00'
        with self.assertRaises(ValueError):
            validate_lock(frozen, frozen['target_open_at'])
        dataset = {'news_screen': {'forecast': frozen}, 'snapshot': [{'symbol': 'NVDA', 'close': 150}]}
        report = {'us_forecast': {**frozen, 'locked_at': report_at}, 'market': 'us',
                  'execution_mode': 'shadow', 'execution': {'orders_submitted': 0},
                  'input_dataset': dataset, 'dataset_fingerprint': canonical_hash(dataset),
                  'data_sources': [PRICE_SOURCE],
                  'predictions': [{'symbol': 'NVDA', 'direction': 'up', 'confidence': .6}]}
        with tempfile.TemporaryDirectory() as folder:
            logs = Path(folder)
            receipts = logs / 'receipts'
            write_log(forecast_path(target, logs), report)
            outcome = receipts / f'{target}.json'
            actual = {'NVDA': [{'date': target, 'close': 153}]}
            observed = target + 'T15:00:00-05:00'
            settle_forecasts(actual, target + 'T12:59:00-05:00', log_dir=logs, outcomes=receipts)
            settle_forecasts({'NVDA': []}, observed, log_dir=logs, outcomes=receipts)
            self.assertFalse(outcome.exists())
            settle_forecasts(actual, observed, log_dir=logs, outcomes=receipts)
            stored = outcome.read_bytes()
            self.assertEqual(json.loads(stored)['rows'][0]['return_from_reference_pct'], 2)
            self.assertEqual(feedback(report_at, 1, outcomes=receipts)['sample_count'], 0)
            self.assertEqual(feedback(observed, 2, outcomes=receipts)['sample_count'], 0)
            learned = feedback(observed, 1, outcomes=receipts)
            self.assertEqual((learned['sample_count'], learned['accuracy'], learned['baseline_accuracy']), (1, 1, 0))
            self.assertEqual(learned['calibration_review']['status'], 'insufficient_data')
            actual['NVDA'][0]['close'] = 151
            settle_forecasts(actual, observed, log_dir=logs, outcomes=receipts)
            self.assertEqual(outcome.read_bytes(), stored)

    async def test_us_focus_cannot_invoke_paper_execution_or_access_data_on_holiday(self):
        with patch('agent.run_daily.McpHost') as host:
            with self.assertRaises(ValueError):
                await run_market('us', False, framework='langgraph', model_access='subscription', us_focus=True)
            with patch('agent.us_forecast.forecast_window', return_value=(None, 'us_exchange_holiday')):
                result = await run_market('us', False, shadow=True, framework='langgraph',
                                          model_access='subscription', us_focus=True)
            self.assertEqual(result['status'], 'skipped')
            host.assert_not_called()

    def test_nasdaq_requires_same_symbol_and_exact_session(self):
        right = date(2026, 11, 23)
        bars = [{'date': (right-timedelta(days=i)).strftime('%m/%d/%Y'), 'open':'$150.12',
                 'close':'$165.05', 'high':'$169.13', 'low':'$148.95', 'volume':'100,500'} for i in range(65)]
        payload = {'data': {'symbol':'NVDA', 'tradesTable': {'rows': bars}}}
        self.assertEqual(parse_nasdaq_bars(payload, 'NVDA', right.isoformat())[-1]['close'], 165.05)
        with self.assertRaises(ValueError):
            parse_nasdaq_bars(payload, 'AMD', right.isoformat())
        with self.assertRaises(ValueError):
            parse_nasdaq_bars(payload, 'NVDA', '2026-11-24')
        self.assertEqual(parse_nasdaq_bars(payload, 'NVDA', '2026-11-24', require_session=False)[-1]['date'],
                         right.isoformat())

    def test_issuer_provenance_and_after_close_information_boundary(self):
        posted = 'Mon, 23 Nov 2026 21:20:00 GMT'
        raw = (f'<rss><channel><item><title>NVIDIA and Microsoft Expand Computing</title>'
               f'<link>https://blogs.nvidia.com/blog/event/</link><pubDate>{posted}</pubDate></item>'
               f'<item><title>Third-party rumor</title><link>https://example.com/rumor</link>'
               f'<pubDate>{posted}</pubDate></item></channel></rss>').encode()
        cutoff = '2026-11-23T17:30:00-05:00'
        rows = parse_issuer_feed(raw, 'NVDA', datetime.fromisoformat(cutoff))
        self.assertEqual([row['symbol'] for row in rows], ['NVDA', 'MSFT'])
        event = {**rows[-1], 'data_quality':'live', 'first_seen_at':'2026-11-23T17:25:00-05:00'}
        ctx = {'date':'2026-11-23','symbols':['MSFT'],'snapshot':[],'fundamentals':[],
               'news':[{'top_events':[event]}], 'research_cutoff_at':cutoff,
               'regular_close_at':'2026-11-23T16:00:00-05:00'}
        record = build_catalog(ctx, 'us')['records'][0]
        self.assertTrue(record['eligible'])
        self.assertEqual(record['source_tier'], 'issuer_communication')
        self.assertEqual(record['payload']['source'], 'NVIDIA Blog')
        event['first_seen_at'] = '2026-11-23T17:31:00-05:00'
        self.assertFalse(build_catalog(ctx, 'us')['records'][0]['eligible'])
