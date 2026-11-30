from contextlib import redirect_stdout
from io import StringIO
import os
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import sounddevice as sd

from src.voice.audio import Audio


class SmartTurnTests(unittest.TestCase):
    def listen(self, scores, activity, *, enabled=True, load_error=None, timeout=None):
        detector = Mock()
        detector.probability.side_effect = iter(activity)
        turn = Mock()
        turn.probability.side_effect = scores
        stream = MagicMock()
        stream.__enter__.return_value = stream
        level = iter(range(1, 5000))
        stream.read.side_effect = lambda n: (np.full((n, 1), next(level), np.float32), False)
        barge_in = Mock()
        console = StringIO()
        settings = {'ULTRON_LISTEN_DIAGNOSTICS': '1'}
        if enabled is not None:
            settings['ULTRON_SMART_TURN'] = str(int(enabled))
        if timeout is not None:
            settings['ULTRON_SILENCE_TIMEOUT_SECONDS'] = timeout
        with patch.dict(os.environ, settings, clear=True), \
             patch('src.voice.speech_vad.StreamingSilero', return_value=detector), \
             patch('src.voice.smart_turn.load_smart_turn', return_value=turn,
                   side_effect=load_error) as load, \
             patch.object(sd, 'query_devices', return_value={'default_samplerate': 16000}), \
             patch.object(sd, 'InputStream', return_value=stream), redirect_stdout(console):
            recording = Audio().listen_once(on_speech=barge_in)
        barge_in.assert_called_once()
        return recording.reshape(-1, 480)[:, 0], console.getvalue(), turn, load

    def test_completes_at_first_eligible_pause(self):
        frames, log, turn, _ = self.listen([.99], [.9] * 3 + [.01] * 24)
        self.assertEqual(len(frames), 27)
        self.assertIn('reason=smart_turn_complete', log)
        self.assertIn('pause=0.720s', log)
        turn.probability.assert_called_once()

    def test_resumed_speech_preserves_recording_and_rearms_evaluation(self):
        activity = [.01] * 2 + [.9] * 3 + [.01] * 75 + [.9] * 8 + [.01] * 24
        frames, log, turn, _ = self.listen([.2, .99], activity)
        np.testing.assert_array_equal(frames, np.arange(1, len(activity) + 1))
        self.assertIn('reason=smart_turn_complete', log)
        self.assertEqual(turn.probability.call_count, 2)

    def test_incomplete_turn_reaches_three_second_pause_cap(self):
        frames, log, turn, _ = self.listen([.2], [.9] * 3 + [.01] * 100)
        self.assertEqual(len(frames), 103)
        self.assertIn('reason=smart_turn_pause_limit', log)
        turn.probability.assert_called_once()

    def test_opt_out_load_failure_and_scoring_failure_use_silero_timeout(self):
        for enabled, error, scores in [(None, None, []), (False, None, []),
                                       (True, FileNotFoundError(), []),
                                       (True, None, [RuntimeError()])]:
            with self.subTest(enabled=enabled, load_error=error, scores=scores):
                frames, log, _, load = self.listen(scores, [.9] * 3 + [.01] * 67,
                                                   enabled=enabled, load_error=error)
                self.assertEqual(len(frames), 70)
                self.assertIn('reason=silence_timeout', log)
                self.assertEqual(load.call_count, int(bool(enabled)))

    def test_configured_silence_timeout_applies_after_smart_turn_failure(self):
        frames, log, turn, _ = self.listen([RuntimeError()], [.9] * 3 + [.01] * 30,
                                           timeout='0.9')
        self.assertEqual(len(frames), 33)
        self.assertIn('reason=silence_timeout', log)
        self.assertIn('silence_timeout=0.9s', log)
        turn.probability.assert_called_once()

    def test_recording_cap_applies_with_smart_turn_enabled(self):
        frames, log, turn, _ = self.listen([], [.9] * 4003)
        self.assertEqual(len(frames), 4003)
        self.assertIn('reason=recording_limit', log)
        self.assertIn('recorded=120.000s', log)
        turn.probability.assert_not_called()
