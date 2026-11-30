import os
import queue
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import sounddevice as sd

from src.ui.window import Window
from src.voice.audio import Audio
from src.voice.segments import speech_segments


class SegmentTests(unittest.TestCase):
    def test_natural_boundaries(self):
        text = 'Dr. Lee said, “Try 3.14.” Wait... really?!\n\nYes'
        self.assertEqual(speech_segments(text),
                         ['Dr. Lee said, “Try 3.14.”', 'Wait... really?!', 'Yes'])
        self.assertEqual(speech_segments('Ask J. R. Jones about the U.S. team. OK?'),
                         ['Ask J. R. Jones about the U.S. team.', 'OK?'])
        self.assertEqual(speech_segments('First paragraph\n\nThen another'),
                         ['First paragraph', 'Then another'])

    def test_short_and_empty(self):
        self.assertEqual(speech_segments(' **Fine.** '), ['Fine.'])
        self.assertEqual(speech_segments(' ** '), [])
        self.assertEqual(speech_segments('Sure'), ['Sure'])


class ManualStream:
    """The test advances the output device one block at a time."""
    def __init__(self):
        self.opened = threading.Event()
        self.abort = Mock()

    def open(self, **options):
        self.callback = options['callback']
        self.finished = options['finished_callback']
        return self

    def __enter__(self):
        self.opened.set()
        return self

    def __exit__(self, *args):
        pass

    def pull(self, frames):
        block = np.zeros((frames, 1), dtype=np.float32)
        try:
            self.callback(block, frames, None, None)
        except (sd.CallbackStop, sd.CallbackAbort):
            self.finished()
        return block[:, 0].tolist()


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.audio = Audio()
        self.device = ManualStream()
        self.open = self.enter_patch(patch.object(sd, 'OutputStream', side_effect=self.device.open))
        self.pool = ThreadPoolExecutor(1)
        self.cancel = threading.Event()
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.cancel.set)

    def enter_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def speak(self, text, pause=None):
        return self.pool.submit(self.audio.speak, text, 'ULTRON', self.cancel, pause)

    def test_resume_uses_nearby_phrase_boundary_once_on_same_stream(self):
        pause = threading.Event()
        # At 1 kHz the 80 quiet samples separate two spoken phrases.
        speech = [1.] * 100 + [0.] * 80 + [2.] * 100 + [3.] * 20
        self.audio._synthesise = Mock(return_value=(speech, 1000))
        reply = self.speak('One sentence.', pause)
        self.assertTrue(self.device.opened.wait(2))
        self.assertEqual(self.device.pull(190), speech[:190])
        pause.set()
        self.assertEqual(self.device.pull(8), [0.] * 8)
        pause.clear()
        self.assertEqual(self.device.pull(20), speech[180:200])
        pause.set()
        self.assertEqual(self.device.pull(8), [0.] * 8)
        pause.clear()
        self.assertEqual(self.device.pull(100), speech[200:])
        self.assertTrue(reply.result(2))
        self.open.assert_called_once()
        self.audio._synthesise.assert_called_once()

    def observe_buffers(self):
        published = queue.Queue()
        original = queue.SimpleQueue

        class ObservedBuffer(original):
            def put(self, item):
                super().put(item)
                published.put(True)

        self.enter_patch(patch.object(queue, 'SimpleQueue', ObservedBuffer))
        return published

    def test_order_and_one_segment_ahead(self):
        published = self.observe_buffers()
        third = threading.Event()
        second = threading.Event()
        def synth(part, voice):
            index = ['One.', 'Two.', 'Three.'].index(part) + 1
            if index == 2:
                second.set()
            if index == 3:
                third.set()
            return [index] * 3, 24000
        self.audio._synthesise = synth
        reply = self.speak('One. Two. Three.')
        self.assertTrue(self.device.opened.wait(2))
        published.get(timeout=2)
        self.assertFalse(second.is_set())
        self.assertEqual(self.device.pull(1), [1])
        self.assertTrue(second.wait(2))
        published.get(timeout=2)
        self.assertFalse(third.wait(.05))
        # Consume the two remaining samples plus the beginning of segment two.
        self.assertEqual(self.device.pull(3), [1, 1, 2])
        self.assertTrue(third.wait(2))
        published.get(timeout=2)
        self.assertEqual(self.device.pull(2), [2, 2])
        self.assertEqual(self.device.pull(3), [3, 3, 3])
        self.assertTrue(reply.result(2))
        self.open.assert_called_once()

    def test_cancel_during_first_or_next_synthesis(self):
        for blocked in ('One.', 'Two.'):
            with self.subTest(blocked=blocked):
                entered = threading.Event()
                release = threading.Event()
                calls = []
                def synth(part, voice):
                    calls.append(part)
                    if part == blocked:
                        entered.set()
                        if not release.wait(2):
                            raise TimeoutError()
                    return [7, 7], 24000
                self.audio._synthesise = synth
                self.cancel.clear()
                self.device.opened.clear()
                reply = self.speak('One. Two. Three.')
                if blocked == 'Two.':
                    self.assertTrue(self.device.opened.wait(2))
                    self.assertEqual(self.device.pull(1), [7])
                self.assertTrue(entered.wait(2))
                self.cancel.set()
                if blocked == 'Two.':
                    self.assertEqual(self.device.pull(4), [0] * 4)
                release.set()
                self.assertFalse(reply.result(2))
                self.assertEqual(calls[-1], blocked)
                if blocked == 'One.':
                    self.open.assert_not_called()

    def test_queued_speech_discarded(self):
        published = self.observe_buffers()
        self.audio._synthesise = Mock(return_value=([4, 4], 24000))
        reply = self.speak('One. Two.')
        self.assertTrue(self.device.opened.wait(2))
        self.device.pull(1)
        published.get(timeout=2)
        published.get(timeout=2)
        self.assertEqual(self.audio._synthesise.call_count, 2)
        self.cancel.set()
        self.assertEqual(self.device.pull(4), [0] * 4)
        self.assertFalse(reply.result(2))
        self.check_new_turn()

    def check_new_turn(self):
        self.cancel.clear()
        self.device.opened.clear()
        self.audio._synthesise = Mock(return_value=([9], 24000))
        reply = self.speak('New turn.')
        self.assertTrue(self.device.opened.wait(2))
        self.assertEqual(self.device.pull(2), [9, 0])
        self.assertTrue(reply.result(2))

    def test_synthesis_failure_aborts_then_recovers(self):
        self.audio._synthesise = Mock(side_effect=[([1, 1], 24000), ValueError('bad reference')])
        reply = self.speak('One. Two.')
        self.assertTrue(self.device.opened.wait(2))
        self.device.pull(1)
        with self.assertRaisesRegex(ValueError, 'bad reference'):
            reply.result(2)
        self.device.abort.assert_called()
        self.check_new_turn()


class BargeInTest(unittest.TestCase):
    def test_repeated_noise_then_genuine_interruption_discards_old_reply(self):
        audio = Audio()
        output = ManualStream()
        audio._synthesise = Mock(return_value=(np.arange(1, 9), 24000))
        audio.whisper = Mock()
        audio.whisper.transcribe.side_effect = [
            ([], None),
            ([Mock(text='[background noise]'), Mock(
                text='Thank you.', no_speech_prob=.9, avg_logprob=-.9)], None),
            ([Mock(text='Please explain that.', no_speech_prob=.1, avg_logprob=-.2)], None),
        ]
        captured = np.ones(8000, dtype=np.float32)
        played = []

        def listen(stop_event, on_speech, idle_stop_event):
            self.assertTrue(output.opened.wait(2))
            played.extend(output.pull(1))
            on_speech()
            self.assertEqual(output.pull(2), [0, 0])
            return captured

        audio.listen_once = Mock(side_effect=listen)
        window = Mock(audio=audio, hands_free_stop=threading.Event(), events=queue.Queue())
        with patch.object(sd, 'OutputStream', side_effect=output.open) as play:
            text = Window.speak_with_barge_in(window, 'First.', 'ULTRON')
        self.assertEqual(text, 'Please explain that.')
        self.assertEqual(played, [1, 2, 3])
        self.assertEqual(audio.listen_once.call_count, 3)
        self.assertEqual(audio.whisper.transcribe.call_count, 3)
        audio._synthesise.assert_called_once()
        play.assert_called_once()
        output.abort.assert_called()

    def test_short_commands_pass_interruption_transcription(self):
        audio = Audio()
        audio.whisper = Mock()
        for command in ('Stop.', 'Wait!'):
            with self.subTest(command=command):
                audio.whisper.transcribe.return_value = (
                    [Mock(text=command, no_speech_prob=.1, avg_logprob=-.2)], None
                )
                self.assertEqual(audio.transcribe(np.ones(2000), interruption=True), command)

    def test_confirmed_interruption_starts_new_turn_without_retranscription(self):
        window = Mock(hands_free_stop=threading.Event(), events=queue.Queue())
        window.audio.listen_once.return_value = np.ones(480)
        window.audio.transcribe.return_value = 'First question.'
        window.respond.side_effect = ['Wait.', None]
        settings = ('gemma3:4b', 35, 'ULTRON', False)
        Window.hands_free_turn(window, settings)
        self.assertEqual([call.args[0] for call in window.respond.call_args_list],
                         ['First question.', 'Wait.'])
        window.audio.transcribe.assert_called_once()

    def test_single_listener_retains_preroll_and_interruption(self):
        audio = Audio()
        output = ManualStream()
        audio._synthesise = Mock(return_value=([1] * 128, 24000))
        audio.transcribe = Mock(return_value='wait')
        microphone = MagicMock()
        microphone.__enter__.return_value = microphone
        levels = iter([.001, .002, .1, .2, .3, .4] + [0.] * 67)

        def read(frames):
            self.assertTrue(output.opened.wait(2))
            return np.full((frames, 1), next(levels), np.float32), False

        microphone.read.side_effect = read
        window = Mock(audio=audio, hands_free_stop=threading.Event(), events=queue.Queue())
        with patch.dict(os.environ, {'ULTRON_VAD': 'rms'}, clear=True), \
             patch.object(sd, 'query_devices', return_value={'default_samplerate': 16000}), \
             patch.object(sd, 'InputStream', return_value=microphone) as listen, \
             patch.object(sd, 'OutputStream', side_effect=output.open) as play:
            transcript = Window.speak_with_barge_in(window, 'First. Second.', 'ULTRON')
        listen.assert_called_once()
        play.assert_called_once()
        self.assertEqual(transcript, 'wait')
        audio.transcribe.assert_called_once()
        args, kwargs = audio.transcribe.call_args
        captured = args[0]
        self.assertEqual(kwargs, {'interruption': True})
        np.testing.assert_allclose(captured.reshape(-1, 480)[:6, 0],
                                   [.001, .002, .1, .2, .3, .4])
        self.assertEqual(len(captured), 73 * 480)
        audio._synthesise.assert_called_once_with('First.', 'ULTRON')
        output.abort.assert_called()

    def test_disabling_hands_free_lets_reply_finish_without_restarting_capture(self):
        window = Mock(hands_free=True, busy=True, audio=Audio(),
                      hands_free_stop=threading.Event(), events=queue.Queue())
        listening = threading.Event()
        request_pause = threading.Event()
        paused = threading.Event()
        output = ManualStream()
        window.audio._synthesise = Mock(side_effect=[([1, 1], 24000), ([2, 2], 24000)])

        def listen(stop_event, on_speech, idle_stop_event):
            listening.set()
            self.assertTrue(request_pause.wait(2))
            on_speech()
            paused.set()
            self.assertTrue(stop_event.wait(2))
            on_speech()  # A stale onset discovered as the microphone shuts down.
            return np.array([], dtype=np.float32)

        window.audio.listen_once = Mock(side_effect=listen)
        with patch.object(sd, 'OutputStream', side_effect=output.open), ThreadPoolExecutor(1) as pool:
            reply = pool.submit(Window.speak_with_barge_in, window, 'First. Second.', 'ULTRON')
            try:
                self.assertTrue(listening.wait(2))
                self.assertTrue(output.opened.wait(2))
                self.assertEqual(output.pull(1), [1])
                request_pause.set()
                self.assertTrue(paused.wait(2))
                self.assertEqual(output.pull(1), [0])
                Window.toggle_hands_free(window)
                self.assertFalse(reply.done())
                for _ in range(100):
                    if output.pull(1) == [1]:
                        break
                    threading.Event().wait(.01)
                else:
                    self.fail('Playback did not resume after the toggle.')
                for _ in range(100):
                    if output.pull(2) == [2, 2]:
                        break
                    threading.Event().wait(.01)
                else:
                    self.fail('Playback did not reach the second sentence.')
                self.assertIsNone(reply.result(2))
            finally:
                # Release the simulated worker even if an assertion fails.
                request_pause.set()
                window.hands_free_stop.set()
                output.finished()
        output.abort.assert_not_called()
        window.audio.listen_once.assert_called_once()
        window.events.put(('done', None))
        Window.poll(window)
        window.start_hands_free_turn.assert_not_called()
        window.set_busy.assert_called_with(False)
