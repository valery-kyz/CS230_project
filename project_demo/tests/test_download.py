"""Verify order, reruns, and source evidence using synthetic endpoint caches."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from nba_lineup_demo.download import acquire, boxscores, profiles, stints
from nba_lineup_demo.download.catalog import build_queries


class DownloadTests(unittest.TestCase):
    def test_stages_run_in_order_and_single_stage_only_runs_once(self):
        calls = []

        def collect(name, result):
            def run(raw_dir):
                calls.append((name, raw_dir))
                return result

            return run

        raw_dir = Path('example')
        with (
            patch.object(profiles, 'collect', collect('profiles', 0)),
            patch.object(stints, 'collect', collect('stints', 1)),
            patch.object(boxscores, 'collect', collect('boxscores', 0)),
            self.assertLogs('nba_lineup_demo.download', level='ERROR'),
        ):
            self.assertEqual(acquire(raw_dir), 1)
            self.assertEqual(calls, [(stage, raw_dir) for stage in ('profiles', 'stints', 'boxscores')])
            calls.clear()
            self.assertEqual(acquire(raw_dir, 'boxscores'), 0)
            self.assertEqual(calls, [('boxscores', raw_dir)])

    def test_cached_collector_output_can_be_prepared_after_retry(self):
        from tests.fixtures import write_fixture

        with tempfile.TemporaryDirectory() as directory:
            fixture_dir = Path(directory) / 'fixture'
            write_fixture(fixture_dir)
            fixtures = fixture_dir / 'raw_9seasons'
            raw_dir = Path(directory) / 'collected'

            self._cache_profiles(fixtures, raw_dir)
            inventory = pd.read_parquet(fixtures / 'stints/discovered_games.parquet')
            repeat_phase = inventory.duplicated(['season', 'season_type'], keep=False)
            excluded_id, retry_id = inventory.loc[
                repeat_phase & inventory.game_id.ne('0000000001'), 'game_id'
            ].iloc[:2]
            repair_pbp, repair_rotation = self._cache_game_inputs(fixtures, raw_dir, excluded_id, retry_id)

            with (
                patch.object(stints.leaguegamefinder, 'LeagueGameFinder', self._discovery(inventory)),
                patch.object(profiles, 'fetch_query', side_effect=AssertionError('unexpected profile request')) as fetch_profile,
                patch.object(stints.gamerotation, 'GameRotation', side_effect=AssertionError('unexpected rotation request')) as fetch_rotation,
                patch.object(stints.playbyplayv3, 'PlayByPlayV3', side_effect=TimeoutError('fixture fetch failed')) as fetch_pbp,
                patch.object(boxscores.boxscoretraditionalv3, 'BoxScoreTraditionalV3', side_effect=AssertionError('unexpected box-score request')) as fetch_boxscore,
                patch.object(stints.time, 'sleep'),
                self.assertLogs('nba_lineup_demo.download', level='ERROR'),
            ):
                self.assertEqual(acquire(raw_dir), 1)
                self.assertTrue(fetch_pbp.called)
                self.assertEqual({call.kwargs['game_id'] for call in fetch_pbp.call_args_list}, {retry_id})
                evidence_path = raw_dir / 'stints/source_game_exclusions.json'
                evidence = json.loads(evidence_path.read_text())
                self.assertEqual([row['game_id'] for row in evidence], [excluded_id])
                self.assertEqual(evidence[0]['reason'], stints.NO_EXACT_LINEUP)
                collected = pd.read_parquet(raw_dir / 'boxscores/player_game_games.parquet')
                self.assertNotIn(excluded_id, set(collected.game_id))
                self.assertNotIn(retry_id, set(collected.game_id))
                self.assertEqual(set(collected.game_id), set(inventory.game_id) - {excluded_id, retry_id})

                pbp_path, pbp = repair_pbp
                pbp.to_parquet(pbp_path, index=False)
                fetch_pbp.reset_mock()
                self.assertEqual(acquire(raw_dir, 'stints'), 0)
                self.assertEqual(acquire(raw_dir, 'boxscores'), 0)
                fetch_pbp.assert_not_called()
                fetch_profile.assert_not_called()
                fetch_rotation.assert_not_called()
                fetch_boxscore.assert_not_called()

                from nba_lineup_demo.data.prepare import prepare

                output_dir = Path(directory) / 'prepared'
                prepare(raw_dir, output_dir)
                for split in ('train', 'validation', 'test'):
                    self.assertTrue((output_dir / f'{split}.npz').is_file())
                actual = pd.read_parquet(output_dir / 'games.parquet')
                self.assertEqual(set(actual.game_id), set(inventory.game_id) - {excluded_id})

                rotation_path, repaired = repair_rotation
                repaired.to_parquet(rotation_path, index=False)
                self.assertEqual(acquire(raw_dir, 'stints'), 0)
                self.assertEqual(json.loads(evidence_path.read_text()), [])

    @staticmethod
    def _cache_profiles(fixtures, raw_dir):
        frame = pd.read_parquet(fixtures / 'profiles/profiles.parquet')
        cache = raw_dir / 'cache/profiles'
        for query in build_queries():
            season = frame.loc[frame.season.eq(query.season)]
            values = pd.DataFrame({'PLAYER_ID': season.player_id})
            if query.group != 'positions':
                prefix = f'{query.prefix}_'
                columns = [name for name in frame if name.startswith(prefix)]
                values = values.join(season[columns].rename(columns=lambda name: name.removeprefix(prefix)))
                if not columns:
                    values['FIXTURE_VALUE'] = 1.0
            profiles.save_cached(cache, query, values)

    @staticmethod
    def _discovery(inventory):
        def find_games(*, season_nullable, season_type_nullable, **_):
            sampled = inventory.loc[
                inventory.season.eq(season_nullable) & inventory.season_type.eq(season_type_nullable)
            ]
            rows = []
            for game in sampled.itertuples():
                for side, matchup in (('home', 'HME vs. AWY'), ('away', 'AWY @ HME')):
                    rows.append({
                        'GAME_ID': game.game_id,
                        'GAME_DATE': game.game_date,
                        'TEAM_ID': getattr(game, f'{side}_team_id'),
                        'TEAM_ABBREVIATION': 'HME' if side == 'home' else 'AWY',
                        'MATCHUP': matchup,
                    })
            return SimpleNamespace(league_game_finder_results=SimpleNamespace(get_data_frame=lambda: pd.DataFrame(rows)))

        return find_games

    @staticmethod
    def _cache_game_inputs(fixtures, raw_dir, excluded_id, retry_id):
        games = pd.read_parquet(fixtures / 'stints/nba_games.parquet')
        intervals = pd.read_parquet(fixtures / 'stints/nba_5v5_stints.parquet')
        players = pd.read_parquet(fixtures / 'boxscores/player_game_stats.parquet')
        repair_pbp = None
        repair_rotation = None
        for game in games.itertuples():
            rotation_dir = raw_dir / 'stints/cache' / game.season
            box_dir = raw_dir / 'boxscores/cache' / game.season
            game_intervals = intervals.loc[intervals.game_id.eq(game.game_id)]
            for side in ('home', 'away'):
                rotation = []
                for interval in game_intervals.itertuples():
                    for slot in range(1, 6):
                        player = getattr(interval, f'{side}_player_{slot}_id')
                        rotation.append({
                            'TEAM_ID': getattr(game, f'{side}_team_id'),
                            'PERSON_ID': player,
                            'PLAYER_FIRST': 'Player',
                            'PLAYER_LAST': str(player),
                            'IN_TIME_REAL': interval.start_tenths,
                            'OUT_TIME_REAL': interval.end_tenths,
                        })
                rotation = pd.DataFrame(rotation)
                rotation_path = rotation_dir / f'{game.game_id}_rotation_{side}.parquet'
                if game.game_id == excluded_id and side == 'home':
                    repair_rotation = (rotation_path, rotation)
                    rotation = rotation.loc[rotation.PERSON_ID.isin(rotation.PERSON_ID.unique()[:4])]
                rotation_dir.mkdir(parents=True, exist_ok=True)
                rotation.to_parquet(rotation_path, index=False)

            duration = game_intervals.end_tenths.max()
            pbp = pd.DataFrame([{
                'clock': 'PT00M00.00S',
                'period': 4 + (duration - 28800) // 3000,
                'scoreHome': game.pbp_final_home,
                'scoreAway': game.pbp_final_away,
            }])
            pbp_path = rotation_dir / f'{game.game_id}_pbp.parquet'
            if game.game_id == retry_id:
                # A schema-valid empty response is an unresolved fetch, not source evidence.
                pbp.iloc[:0].to_parquet(pbp_path, index=False)
                repair_pbp = (pbp_path, pbp)
            else:
                pbp.to_parquet(pbp_path, index=False)

            box = players.loc[players.game_id.eq(game.game_id), ['game_id', 'player_id', 'team_id', 'minutes', 'pts']]
            box = box.rename(columns={'game_id': 'gameId', 'player_id': 'personId', 'team_id': 'teamId', 'pts': 'points'})
            box['position'] = ''
            box_dir.mkdir(parents=True, exist_ok=True)
            box.to_parquet(box_dir / f'{game.game_id}_boxscore_traditional.parquet', index=False)
        return repair_pbp, repair_rotation
