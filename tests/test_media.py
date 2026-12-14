"""Audio decoding: ComfyUI's AUDIO is {"waveform": (batch, channels, samples), "sample_rate"}.

These tests decode real files with PyAV, so they need `av` and `torch` (both
ship with ComfyUI) and are skipped in a bare environment.
"""

from __future__ import annotations

import struct
import tempfile
import unittest
import wave
from pathlib import Path

from py import hiapi_media as media

try:  # ComfyUI ships these; the plugin's own test venv may not.
    import av  # noqa: F401
    import torch  # noqa: F401

    HAVE_AUDIO_DEPS = True
except ImportError:  # pragma: no cover - depends on the environment
    HAVE_AUDIO_DEPS = False


def write_pcm_wav(path, channels, samples=64, sample_rate=8000, left=1000, right=2000, step=7):
    """A tiny interleaved 16-bit WAV, exactly the layout PyAV decodes as (1, n*ch)."""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        data = bytearray()
        for index in range(samples):
            data += struct.pack("<h", left + index * step)
            if channels > 1:
                data += struct.pack("<h", right + index * step)
        handle.writeframes(bytes(data))


@unittest.skipUnless(HAVE_AUDIO_DEPS, "needs av and torch (ComfyUI runtime)")
class AudioShapeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_stereo_interleaved_wav_becomes_planar_float(self):
        path = self.dir / "stereo.wav"
        write_pcm_wav(path, channels=2, samples=64, left=1000, right=2000)
        audio = media.audio_tensor_from_file(path)
        waveform = audio["waveform"]

        self.assertEqual(tuple(waveform.shape), (1, 2, 64))
        self.assertEqual(audio["sample_rate"], 8000)
        self.assertAlmostEqual(float(waveform[0, 0, 0]), 1000 / 32768, places=6)
        self.assertAlmostEqual(float(waveform[0, 1, 0]), 2000 / 32768, places=6)
        # The two channels must stay separate, not be interleaved into one track.
        self.assertNotEqual(float(waveform[0, 0, 1]), float(waveform[0, 1, 1]))
        self.assertAlmostEqual(float(waveform[0, 0, 1]), 1007 / 32768, places=6)
        self.assertAlmostEqual(float(waveform[0, 1, 1]), 2007 / 32768, places=6)

    def test_mono_wav_keeps_one_channel(self):
        path = self.dir / "mono.wav"
        write_pcm_wav(path, channels=1, samples=32, left=500)
        audio = media.audio_tensor_from_file(path)
        self.assertEqual(tuple(audio["waveform"].shape), (1, 1, 32))
        self.assertAlmostEqual(float(audio["waveform"][0, 0, 0]), 500 / 32768, places=6)

    def test_sample_rate_comes_from_the_file(self):
        path = self.dir / "sr.wav"
        write_pcm_wav(path, channels=1, samples=8, sample_rate=24000)
        self.assertEqual(media.audio_tensor_from_file(path)["sample_rate"], 24000)


if __name__ == "__main__":
    unittest.main()
