"""Coordination contract tests; all fixtures are synthetic and use only stdlib."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agents.camera_agent import CameraAgent
from agents.models import CoordinationConfig
from agents.coordination import resolve_view
from agents.matcher import MatcherAgent, MockPairScorer
from agents.observer import ObserverAgent
from demos.pipeline_demo import run_pipeline
from agents.models import LocalTrack, MatchRequest, MatchResult, TrackBelief, TrackSample, canonical_pair
from tracking.track_utils import load_scenario
from agents.workspace import TupleCentre


def track(camera=1, local_id=1, embedding=(1., 0.), start=0., end=2.):
    return LocalTrack(camera, local_id, start, end, embedding)


class TrackPipelineTests(unittest.TestCase):
    def test_complete_demo_persists_converged_views_and_real_intermediate_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'run'
            result = run_pipeline(folder)
            self.assertEqual((result['tracks'], result['requests'], result['matcher_calls']), (6, 2, 2))
            self.assertEqual((result['groups'], result['linked_groups']), (4, 2))
            index = json.loads((folder / 'index.json').read_text())
            states = [json.loads((folder / entry['file']).read_text()) for entry in index['snapshots']]
            final = states[-1]
            self.assertEqual([b['state'] for b in final['beliefs']].count('rejected'), 2)
            self.assertEqual(final['identity_views'][0]['groups'], final['identity_views'][1]['groups'])
            middle = next(s for s in states if s['results'])
            self.assertTrue(any(b['state'] == 'pending' for b in middle['beliefs']))
            self.assertFalse(any('person_id' in t or 'global_id' in t for t in final['tracks']))
            self.assertTrue(result['idle_poll_idempotent'])
            html = (folder / 'index.html').read_text(encoding='utf-8')
            self.assertIn('SIMULATED TRACKS', html)
            self.assertNotIn('__PAYLOAD__', html)
            with self.assertRaises(FileExistsError):
                run_pipeline(folder)

    def test_ambiguous_pair_is_deduplicated_and_both_authors_consume_result(self):
        ws = TupleCentre()
        first, second = CameraAgent(1, ws), CameraAgent(2, ws)
        first.receive_track(track(embedding=(1, 0)))
        second.receive_track(track(2, embedding=(.8, .6)))
        first.compare_tracks(); second.compare_tracks()
        self.assertEqual(len(ws.inspect_requests()), 1)
        scorer = MockPairScorer(default=.91)
        matcher = MatcherAgent(ws, scorer)
        matcher.poll(); matcher.poll()
        self.assertEqual(scorer.calls, 1)
        self.assertTrue(all(b.state == 'pending' for b in ws.inspect_track_beliefs()))
        first.consume_matcher_results()
        self.assertEqual([b.state for b in ws.inspect_track_beliefs()], ['accepted', 'pending'])
        second.consume_matcher_results()
        for camera in (first, second):
            camera.refresh_identity_view()
        revision = ws.revision
        first.consume_matcher_results(); second.consume_matcher_results(); first.refresh_identity_view()
        self.assertEqual(ws.revision, revision)

    def test_high_similarity_competition_requires_review(self):
        ws = TupleCentre()
        camera = CameraAgent(1, ws)
        for item in (track(), track(2, 1), track(2, 2, (.999, .001))):
            ws.publish_track(item)
        camera.compare_tracks()
        self.assertEqual(len(ws.inspect_requests()), 2)
        self.assertTrue(all(b.state == 'pending' for b in ws.inspect_track_beliefs()))

    def test_competition_from_other_local_tracks_also_requires_review(self):
        ws = TupleCentre()
        camera = CameraAgent(1, ws)
        for item in (track(), track(1, 2), track(2, 1)):
            ws.publish_track(item)
        camera.compare_tracks()
        self.assertEqual(len(ws.inspect_requests()), 2)

    def test_hungarian_assignment_keeps_only_the_higher_scoring_competitor(self):
        # Same ambiguous-competition setup as test_high_similarity_competition_requires_
        # review, but B1/B2 are made non-overlapping in time so resolve_view's same-
        # camera-simultaneous-tracks safety net (which would otherwise also catch a
        # double accept here) cannot mask the difference between the two Matcher modes.
        a, b1 = track(), track(2, 1)
        b2 = track(2, 2, (.999, .001), start=3., end=5.)
        scores = {canonical_pair(a.key, b1.key): .85, canonical_pair(a.key, b2.key): .82}

        ws = TupleCentre()
        for item in (a, b1, b2):
            ws.publish_track(item)
        camera = CameraAgent(1, ws)
        camera.compare_tracks()
        self.assertEqual(len(ws.inspect_requests()), 2)
        MatcherAgent(ws, MockPairScorer(scores)).poll()
        camera.consume_matcher_results()
        self.assertEqual({b.state for b in ws.inspect_track_beliefs()}, {'accepted'})

        ws = TupleCentre()
        for item in (a, b1, b2):
            ws.publish_track(item)
        camera = CameraAgent(1, ws)
        camera.compare_tracks()
        results = {r.pair: r for r in MatcherAgent(ws, MockPairScorer(scores), assignment='hungarian').poll()}
        self.assertEqual(results[canonical_pair(a.key, b1.key)].score, .85)
        lost = results[canonical_pair(a.key, b2.key)]
        self.assertIsNone(lost.score)
        self.assertIn('one-to-one', lost.reason)
        camera.consume_matcher_results()
        beliefs = {b.pair: b.state for b in ws.inspect_track_beliefs()}
        self.assertEqual(beliefs[canonical_pair(a.key, b1.key)], 'accepted')
        self.assertEqual(beliefs[canonical_pair(a.key, b2.key)], 'unresolved')

    def test_clustering_assignment_unifies_three_cameras_and_abstains_the_loser(self):
        # a (camera 1) genuinely matches both b (camera 2, strong) and c (camera 3, only
        # reachable through b's evidence, not compared to a directly -- b and c sit later
        # in time than a, close enough to each other but far enough from a that a-c falls
        # outside max_time_gap and no request for it is ever created). A distractor d
        # (camera 2) also competes weakly for a. Clustering should unify {a, b, c} via
        # b as the bridge and abstain on the weaker a-d competitor, same convention as
        # Hungarian (score=None), not a fabricated rejection. c's embedding is kept off
        # b's exactly so b-c clears review_threshold but not local_acceptance, forcing it
        # to the Matcher instead of being locally auto-accepted before clustering runs.
        a = track(1, 1, (1, 0), start=0., end=2.)
        b = track(2, 1, (1, 0), start=3., end=5.)
        c = track(3, 1, (.8, .6), start=6., end=8.)
        d = track(2, 2, (.998, .002), start=0., end=2.)
        scores = {
            canonical_pair(a.key, b.key): .85,
            canonical_pair(a.key, d.key): .70,
            canonical_pair(b.key, c.key): .80,
        }
        ws = TupleCentre()
        for item in (a, b, c, d):
            ws.publish_track(item)
        agents = {camera: CameraAgent(camera, ws) for camera in (1, 2, 3)}
        for camera in agents.values():
            camera.compare_tracks()
        self.assertEqual(canonical_pair(a.key, c.key) in {r.pair for r in ws.inspect_requests()}, False)

        matcher = MatcherAgent(ws, MockPairScorer(scores), assignment='clustering', cluster_threshold=.75)
        results = {r.pair: r for r in matcher.poll()}
        self.assertEqual(results[canonical_pair(a.key, b.key)].score, .85)
        self.assertEqual(results[canonical_pair(b.key, c.key)].score, .80)
        lost = results[canonical_pair(a.key, d.key)]
        self.assertIsNone(lost.score)
        self.assertIn('cluster', lost.reason.lower())

        for camera in agents.values():
            camera.consume_matcher_results()
        for camera in agents.values():
            camera.refresh_identity_view()
        group = next(g for g in ws.inspect_identity_views()[0].groups if a.key in g.members)
        self.assertEqual(set(group.members), {a.key, b.key, c.key})

    def test_time_and_embedding_compatibility(self):
        ws = TupleCentre()
        camera = CameraAgent(1, ws)
        for item in (track(), track(2, start=5, end=6), track(3, embedding=(1, 0, 0))):
            ws.publish_track(item)
        self.assertEqual(camera.compare_tracks(), ())
        self.assertEqual(ws.inspect_requests(), ())
        ws.publish_track(track(2, 2, start=4, end=5))  # inclusive maximum gap
        self.assertEqual(len(camera.compare_tracks()), 1)

    def test_scorer_failure_leaves_request_retryable(self):
        class InvalidScorer:
            name = 'invalid_test'
            def score(self, first, second):
                return float('nan')
        ws = TupleCentre()
        ws.publish_track(track()); ws.publish_track(track(2))
        ws.publish_request(MatchRequest(((1, 1), (2, 1))))
        with self.assertRaises(ValueError):
            MatcherAgent(ws, InvalidScorer()).poll()
        self.assertEqual(len(ws.inspect_requests(pending_only=True)), 1)
        self.assertEqual(ws.inspect_results(), ())
        MatcherAgent(ws, MockPairScorer(default=.1)).poll()
        self.assertEqual(ws.inspect_requests(pending_only=True), ())

    def test_no_duplicate_or_mutated_track_publication(self):
        ws = TupleCentre()
        original = track()
        ws.publish_track(original)
        revision = ws.revision
        ws.publish_track(original)
        self.assertEqual(ws.revision, revision)
        with self.assertRaises(ValueError):
            ws.publish_track(replace(original, end_time=3))
        with self.assertRaises(ValueError):
            CameraAgent(2, ws).receive_track(original)
        with self.assertRaises(ValueError):
            ws.publish_result(MatchResult(((1, 1), (2, 1)), .8, 'test'))

    def test_simultaneous_tracks_cannot_merge_transitively(self):
        tracks = (track(1, 1), track(1, 2), track(2, 1))
        beliefs = tuple(TrackBelief(1, canonical_pair(t.key, (2, 1)), .99, 'accepted') for t in tracks[:2])
        view = resolve_view(1, tracks, beliefs)
        self.assertEqual(len(view.groups), 3)
        self.assertEqual(len(view.conflicts), 2)
        self.assertIn('simultaneous', view.conflicts[0].reason)
        # Non-overlapping fragments from one camera can be linked through a peer.
        later = (tracks[0], replace(tracks[1], start_time=3, end_time=4), tracks[2])
        self.assertEqual(len(resolve_view(1, later, beliefs).groups), 1)

    def test_negative_belief_prevents_a_transitive_merge(self):
        tracks = (track(1), track(2), track(3))
        beliefs = (TrackBelief(1, ((1, 1), (2, 1)), .9, 'accepted'),
                   TrackBelief(2, ((2, 1), (3, 1)), .9, 'accepted'),
                   TrackBelief(1, ((1, 1), (3, 1)), .8, 'rejected'))
        view = resolve_view(1, tracks, beliefs)
        self.assertEqual(len(view.groups), 3)
        self.assertEqual(len(view.conflicts), 2)
        self.assertEqual(view, resolve_view(1, tuple(reversed(tracks)), tuple(reversed(beliefs))))

    def test_observer_does_not_decide_or_repeat_unchanged_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = TupleCentre()
            observer = ObserverAgent(ws, Path(tmp) / 'run')
            observer.poll('Initial')
            self.assertIsNone(observer.poll())
            self.assertEqual(ws.revision, 0)
            ws.publish_track(track())
            path = observer.poll('Track received')
            self.assertEqual(json.loads(path.read_text())['tracks'][0]['camera_id'], 1)
            self.assertEqual(ws.inspect_identity_views(), ())
            self.assertFalse(list(path.parent.glob('*.tmp')))

    def test_validation_rejects_invalid_input_before_artifact_publication(self):
        for changes in ({'camera_id': 0}, {'start_time': 3}, {'end_time': float('inf')},
                        {'embedding': (0, 0)}, {'embedding': (float('nan'), 1)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(track(), **changes)
        with self.assertRaises(ValueError):
            TrackSample('f', 0, (1, 1, 0, 2))
        with self.assertRaises(ValueError):
            replace(track(), samples=(TrackSample('f', 3, (0, 0, 1, 1)),))
        for changes in ({'review_threshold': .95}, {'matcher_acceptance': 2},
                        {'max_time_gap': -1}, {'ambiguity_margin': float('nan')}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                CoordinationConfig(**changes)

    def test_json_scenarios_load_and_conflicts_are_visible_end_to_end(self):
        root = Path(__file__).resolve().parents[1]
        tracks, scores = load_scenario(root / 'examples/conflicting_matches.json')
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(Path(tmp) / 'run', tracks=tracks, mock_scores=scores)
            self.assertEqual((result['groups'], result['linked_groups'], result['conflicts']), (3, 0, 2))
            self.assertEqual(result['matcher_calls'], 2)

    def test_scenario_rejects_gt_fields_duplicate_keys_and_unknown_score_pairs(self):
        root = Path(__file__).resolve().parents[1]
        source = json.loads((root / 'examples/coordination.json').read_text())
        for failure in ('gt', 'duplicate', 'unknown'):
            data = json.loads(json.dumps(source))
            if failure == 'gt':
                data['tracks'][0]['person_id'] = 123
            elif failure == 'duplicate':
                data['tracks'].append(data['tracks'][0])
            else:
                data['mock_scores'][0]['pair'][0] = [99, 999]
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'scenario.json'
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    load_scenario(path)

    def test_three_camera_scenario_converges_without_extra_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_pipeline(Path(tmp) / 'run', tracks=(track(1), track(2), track(3)))
            self.assertEqual((result['cameras'], result['groups'], result['matcher_calls']), (3, 1, 0))

    def test_identity_view_exposes_stale_evidence_until_camera_refreshes(self):
        ws = TupleCentre()
        camera = CameraAgent(1, ws)
        camera.receive_track(track())
        old = camera.refresh_identity_view()
        ws.publish_track(track(2))
        self.assertLess(old.evidence_revision, ws.identity_revision)
        current = camera.refresh_identity_view()
        self.assertEqual(current.evidence_revision, ws.identity_revision)
        revision = ws.revision
        camera.refresh_identity_view()
        self.assertEqual(ws.revision, revision)

    def test_observer_write_failure_does_not_advance_poll_cursor(self):
        with tempfile.TemporaryDirectory() as tmp:
            observer = ObserverAgent(TupleCentre(), Path(tmp) / 'run')
            with patch('agents.observer.atomic_json', side_effect=OSError('Simulated disk failure')):
                with self.assertRaises(OSError):
                    observer.poll()
            self.assertEqual(observer.entries, [])
            self.assertIsNotNone(observer.poll())


if __name__ == '__main__':
    unittest.main()
