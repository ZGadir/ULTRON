from contextlib import redirect_stdout
from io import StringIO
import os
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import sounddevice as sd

from src.voice.audio import Audio
from src.voice.speech_vad import StreamingSilero


class StreamingSileroTests(unittest.TestCase):
    def test_frames_keep_context_and_recurrent_state_per_listener(self):
        session = Mock()
        session.get_inputs.return_value = [Mock(name=key) for key in ('input', 'h', 'c')]
        for item, key in zip(session.get_inputs.return_value, ('input', 'h', 'c')):
            item.name = key
        state = np.ones((1, 1, 128), dtype=np.float32)
        session.run.return_value = np.array([[.75]]), state, state
        with patch('faster_whisper.vad.get_vad_model', return_value=Mock(session=session)):
            detector = StreamingSilero(16000)
            fresh = StreamingSilero(16000)
        ramp = np.arange(480, dtype=np.float32)
        self.assertIsNone(detector.probability(ramp))
        self.assertEqual(detector.probability(ramp + 480), .75)
        self.assertEqual(detector.probability(ramp + 960), .75)
        first, second = [call.args[1] for call in session.run.call_args_list]
        np.testing.assert_array_equal(first['input'][0, :64], np.zeros(64))
        np.testing.assert_array_equal(second['input'][0], np.arange(448, 1024))
        self.assertIs(second['h'], state)
        self.assertIs(second['c'], state)
        self.assertFalse(fresh.h.any())


class ListenerVADTests(unittest.TestCase):
    def capture(self, detector, levels, settings=None):
        samples = iter(levels)
        stream = MagicMock()
        stream.__enter__.return_value = stream
        stream.read.side_effect = lambda n: (np.full((n, 1), next(samples), np.float32), False)
        on_speech = Mock()
        console = StringIO()
        env = {'ULTRON_LISTEN_DIAGNOSTICS': '1', **(settings or {})}
        with patch.dict(os.environ, env, clear=True), \
             patch('src.voice.speech_vad.StreamingSilero', return_value=detector) as factory, \
             patch.object(sd, 'query_devices', return_value={'default_samplerate': 16000}), \
             patch.object(sd, 'InputStream', return_value=stream), redirect_stdout(console):
            result = Audio().listen_once(on_speech=on_speech)
        on_speech.assert_called_once()
        if env.get('ULTRON_VAD') == 'rms':
            factory.assert_not_called()
        else:
            factory.assert_called_once_with(16000)
        return result, console.getvalue()

    def test_silero_keeps_quiet_speech_and_pause_in_same_capture(self):
        scores = [.01, .9, None, .8, .7] + [.04] * 60 + [.4] + [.01] * 67
        detector = Mock()
        detector.probability.side_effect = scores
        levels = [.001, .002, .003, .004, .005] + [.0] * 60 + [.006] + [.0] * 67
        result, log = self.capture(detector, levels)
        np.testing.assert_allclose(result.reshape(-1, 480)[:5, 0], levels[:5])
        self.assertEqual(len(result), len(levels) * 480)
        self.assertIn('reason=silence_timeout', log)
        self.assertIn('below_threshold=2.010s', log)
        self.assertIn('detector=silero', log)
        self.assertIn('peak_probability=0.9', log)
        self.assertIn('onset_probability=0.7', log)

    def test_scoring_failure_falls_back_without_losing_preroll(self):
        detector = Mock()
        detector.probability.side_effect = [.01, RuntimeError('inference failed')]
        result, log = self.capture(detector, [.002] + [.1] * 3 + [.0] * 67)
        self.assertAlmostEqual(float(result[0]), .002)
        self.assertIn('detector=rms fallback=RuntimeError', log)
        self.assertIn('reason=silence_timeout', log)

    def test_invalid_silence_timeout_uses_default(self):
        for value in ('invalid', '0', '-1', 'nan', 'inf'):
            with self.subTest(value=value):
                result, log = self.capture(None, [.1] * 3 + [.0] * 67, {
                    'ULTRON_VAD': 'rms', 'ULTRON_SILENCE_TIMEOUT_SECONDS': value,
                })
                self.assertEqual(len(result), 70 * 480)
                self.assertIn('silence_timeout=2s', log)

    def test_default_limit_bounds_active_speech_and_preserves_preroll(self):
        detector = Mock()
        detector.probability.return_value = .985
        result, log = self.capture(detector, [.001] * 4003)
        self.assertEqual(len(result), 120 * 16000 + 3 * 480)
        self.assertIn('recorded=120.000s', log)
        self.assertIn('reason=recording_limit', log)

    def test_rms_override_and_configured_limit_trim_last_block(self):
        result, log = self.capture(None, [.1] * 37, {
            'ULTRON_VAD': 'rms', 'ULTRON_RECORDING_LIMIT_SECONDS': '1'
        })
        self.assertEqual(len(result), 16000 + 3 * 480)
        self.assertIn('recorded=1.000s', log)
        self.assertIn('detector=rms', log)
