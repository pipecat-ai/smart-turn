import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark_pauses import (
    Pause,
    evaluate,
    first_completion,
    load_audio,
    read_manifest,
)


class PauseBenchmarkTest(unittest.TestCase):
    def test_probes_receive_only_audio_through_the_probe(self):
        pause = Pause(Path("speech.wav"), "hi", "mid_turn", 500, 800)
        audio = np.zeros(16000, dtype=np.float32)
        lengths = []

        def predict(prefix):
            lengths.append(len(prefix))
            return 0.9 if len(prefix) == 12800 else 0.5

        self.assertEqual(
            first_completion(pause, audio, 16000, predict, 200, 100, 2000, 0.5), 300
        )
        self.assertEqual(lengths, [11200, 12800])

    def test_metrics_count_misses_and_report_delay_only_for_detected_endings(self):
        pauses = [
            Pause(Path("mid.wav"), "hi", "mid_turn", 500, 700),
            Pause(Path("end.wav"), "hi", "end_of_turn", 500, 800),
            Pause(Path("late.wav"), "en-IN", "end_of_turn", 500, 800),
        ]
        audio = np.zeros(16000, dtype=np.float32)
        with patch("benchmark_pauses.load_audio", return_value=(audio, 16000)):
            scores = iter([0.9, 0.1, 0.9, 0.1, 0.1])
            report = evaluate(pauses, lambda _: next(scores), 200, 100, 2000, 0.5)
        self.assertEqual(
            report["overall"],
            {
                "mid_turn_pauses": 1,
                "mid_turn_cutoffs": 1,
                "end_of_turn_pauses": 2,
                "end_of_turn_detections": 1,
                "median_detected_end_delay_ms": 300,
            },
        )
        self.assertIsNone(
            report["by_language"]["en-IN"]["median_detected_end_delay_ms"]
        )

    def test_read_manifest_and_resample_telephony_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio_path = root / "speech.wav"
            with wave.open(str(audio_path), "wb") as wav:
                wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                wav.writeframes(np.zeros(8000, dtype="<i2").tobytes())
            manifest = root / "pauses.csv"
            manifest.write_text(
                "audio,language,kind,pause_start_ms,pause_end_ms\n"
                "speech.wav,en-IN,mid_turn,400,700\n",
                encoding="utf-8",
            )
            self.assertEqual(
                read_manifest(manifest),
                [Pause(audio_path, "en-IN", "mid_turn", 400, 700)],
            )
            audio, rate = load_audio(audio_path)
            self.assertEqual(rate, 8000)
            self.assertEqual(len(audio), 8000)
            audio[4800:] = 1.0

            def predict(prefix):
                self.assertEqual(len(prefix), 9600)
                self.assertFalse(prefix.any())
                return 0.9

            pause = read_manifest(manifest)[0]
            self.assertEqual(
                first_completion(pause, audio, rate, predict, 200, 100, 2000, 0.5),
                200,
            )

    def test_reports_invalid_annotation_boundaries(self):
        audio = np.zeros(16000, dtype=np.float32)
        pause = Pause(Path("speech.wav"), "hi", "mid_turn", 800, 1200)
        with self.assertRaisesRegex(ValueError, "ends after the recording"):
            first_completion(pause, audio, 16000, lambda _: 0.5, 200, 100, 2000, 0.5)


if __name__ == "__main__":
    unittest.main()
