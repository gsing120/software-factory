import csv
import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from software_factory.lipsync import (
    CHANNELS, LICENCE_RECEIPT, VISEMES, Audio, analyze, bake_curve,
    classify_audio_only, decode_wav, editor_integration_spec,
    grapheme_to_phonemes, lipsync, read_wav, synth_noise, synth_phrase,
    synth_vowel, write_wav,
)
from software_factory.rigging import FACS_52_NAMES


class WavTest(unittest.TestCase):
    def test_pcm16_roundtrip_stereo_downmix(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.wav"
            write_wav(p, Audio(16000, [0.0, 0.5, -0.5, 0.25] * 100))
            back = read_wav(p)
        self.assertEqual(back.sample_rate, 16000)
        self.assertEqual(len(back.samples), 400)
        self.assertAlmostEqual(max(back.samples), 0.5, places=2)

    def test_float_wav_fallback(self):
        sr, n = 16000, 1600
        raw = b"".join(struct.pack("<f", 0.3 * math.sin(i / 10))
                       for i in range(n))
        fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
        data = (b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVE"
                + b"fmt " + struct.pack("<I", 16) + fmt
                + b"data" + struct.pack("<I", len(raw)) + raw)
        audio = decode_wav(data)
        self.assertEqual(len(audio.samples), n)
        self.assertLessEqual(max(abs(s) for s in audio.samples), 0.31)

    def test_rejects_non_wav(self):
        with self.assertRaises(ValueError):
            decode_wav(b"not audio at all........")


class AnalysisTest(unittest.TestCase):
    def test_vowel_voiced_fricative_noisy_silence_quiet(self):
        sr = 16000
        audio = Audio(sr, [0.0] * 1600
                      + synth_vowel(sr, 0.3, 120, [730, 1090])
                      + synth_noise(sr, 0.3)
                      + [0.0] * 1600)
        frames = analyze(audio)
        mid_vowel = frames[len(frames) // 3]
        fric = frames[2 * len(frames) // 3]
        self.assertTrue(mid_vowel.voiced)
        self.assertGreater(mid_vowel.f0, 70)
        self.assertLess(mid_vowel.flatness, fric.flatness)
        self.assertGreater(fric.centroid, mid_vowel.centroid)
        self.assertFalse(frames[0].voiced)

    def test_audio_only_visemes_on_synthetic_phrase(self):
        frames = classify_audio_only(analyze(synth_phrase()))
        seen = {f.viseme for f in frames}
        self.assertIn("sil", seen)
        self.assertTrue(seen & {"SS", "CH", "FF"})   # frication found
        self.assertTrue(seen & {"aa", "E", "ih", "oh"})  # vowels found


class G2PTest(unittest.TestCase):
    def test_lexicon_and_rules(self):
        self.assertEqual(grapheme_to_phonemes("mama"),
                         ["M", "AA", "M", "AH"])
        self.assertIn("SH", grapheme_to_phonemes("fish"))
        self.assertIn("TH", grapheme_to_phonemes("think"))
        self.assertIn("NG", grapheme_to_phonemes("morning"))
        # silent-e lengthens: "name" via lexicon, "cake" via rules
        self.assertIn("EY", grapheme_to_phonemes("cake"))
        self.assertEqual(grapheme_to_phonemes(""), [])


class CurveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audio = synth_phrase()
        cls.curve = lipsync(cls.audio, "mama see fish", fps=30)

    def test_transcript_segments_ordered_and_timed(self):
        vis = [s.viseme for s in self.curve.segments]
        self.assertEqual(vis[0], "PP")          # m
        self.assertIn("aa", vis)
        self.assertIn("SS", vis)                # s
        self.assertIn("FF", vis)                # f
        self.assertIn("CH", vis)                # sh
        starts = [s.start for s in self.curve.segments]
        self.assertEqual(starts, sorted(starts))
        self.assertLessEqual(self.curve.segments[-1].end,
                             self.audio.duration + 0.05)

    def test_channels_bounded_and_facs_named(self):
        facs = set(FACS_52_NAMES)
        derived = {"tongueHeight", "tongueBack", "teethUpper", "teethLower"}
        for ch in CHANNELS:
            self.assertTrue(ch in facs or ch in derived, ch)
        for frame in self.curve.frames:
            for v in frame.values():
                self.assertTrue(0.0 <= v <= 1.0 and math.isfinite(v))

    def test_closure_seals_and_vowel_opens(self):
        close = max(f["mouthClose"] for f in self.curve.frames)
        jaw = max(f["jawOpen"] for f in self.curve.frames)
        self.assertGreaterEqual(close, 0.7)     # PP seal reached
        self.assertGreaterEqual(jaw, 0.45)      # aa jaw drop reached
        # jaw is shut at the strongest closure frame
        i = max(range(len(self.curve.frames)),
                key=lambda k: self.curve.frames[k]["mouthClose"])
        self.assertLess(self.curve.frames[i]["jawOpen"], 0.25)

    def test_coarticulation_is_smooth(self):
        for ch in ("jawOpen", "mouthFunnel", "mouthStretchLeft"):
            deltas = [abs(b[ch] - a[ch]) for a, b in
                      zip(self.curve.frames, self.curve.frames[1:])]
            self.assertLess(max(deltas), 0.45, ch)  # no teleporting lips

    def test_tongue_and_teeth_channels_live(self):
        self.assertGreater(max(f["teethUpper"] for f in self.curve.frames),
                           0.4)
        self.assertGreater(max(f["teethLower"] for f in self.curve.frames),
                           0.3)
        th = lipsync(self.audio, "think", fps=30)
        self.assertGreater(max(f["tongueOut"] for f in th.frames), 0.25)

    def test_audio_only_mode_also_bakes(self):
        curve = lipsync(self.audio, None, fps=24)
        self.assertIn("audio-only", curve.meta["mode"])
        self.assertGreater(len(curve.frames), 20)
        self.assertTrue(set(curve.visemes) <= set(VISEMES))

    def test_silence_stays_neutral(self):
        curve = lipsync(Audio(16000, [0.0] * 16000), None)
        self.assertLess(max(f["jawOpen"] for f in curve.frames), 0.1)

    def test_json_csv_export(self):
        doc = json.loads(self.curve.to_json())
        self.assertEqual(doc["format"], "rattle-lipsync/1")
        self.assertEqual(doc["channels"], list(CHANNELS))
        self.assertEqual(len(doc["frames"]), len(self.curve.frames))
        rows = list(csv.reader(io.StringIO(self.curve.to_csv())))
        self.assertEqual(rows[0][:2], ["time", "viseme"])
        self.assertEqual(len(rows) - 1, len(self.curve.frames))

    def test_deterministic(self):
        again = lipsync(self.audio, "mama see fish", fps=30)
        self.assertEqual(again.to_json(), self.curve.to_json())


class SpecTest(unittest.TestCase):
    def test_editor_spec_and_licence(self):
        spec = editor_integration_spec()
        self.assertIn("jawOpen", spec["channel_map"])
        self.assertIn("one clock", spec["load"])
        text = json.dumps(LICENCE_RECEIPT).lower()
        self.assertIn("no mhfrt", text)
        self.assertIn("clean-room", text)

    def test_bake_empty_segments(self):
        curve = bake_curve([], 1.0)
        self.assertEqual(len(curve.frames), 31)
        self.assertTrue(all(v == "sil" for v in curve.visemes))


if __name__ == "__main__":
    unittest.main()
