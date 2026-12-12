"""Evaluate Smart Turn on annotated pauses using the CPU ONNX provider."""

import argparse
import csv
import json
import wave
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import numpy as np

from audio_utils import truncate_audio_to_last_n_seconds

SAMPLING_RATE = 16000
AUDIO_SECONDS = 8


@dataclass(frozen=True)
class Pause:
    audio: Path
    language: str
    kind: str
    start_ms: int
    end_ms: int


@dataclass
class PauseMetrics:
    mid_turn_pauses: int = 0
    mid_turn_cutoffs: int = 0
    end_of_turn_pauses: int = 0
    end_delays_ms: list[int] = field(default_factory=list)

    def record(self, kind, detection_ms):
        if kind == "mid_turn":
            self.mid_turn_pauses += 1
            self.mid_turn_cutoffs += detection_ms is not None
        else:
            self.end_of_turn_pauses += 1
            if detection_ms is not None:
                self.end_delays_ms.append(detection_ms)

    def summary(self):
        return {
            "mid_turn_pauses": self.mid_turn_pauses,
            "mid_turn_cutoffs": self.mid_turn_cutoffs,
            "end_of_turn_pauses": self.end_of_turn_pauses,
            "end_of_turn_detections": len(self.end_delays_ms),
            "median_detected_end_delay_ms": (
                median(self.end_delays_ms) if self.end_delays_ms else None
            ),
        }


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as manifest:
        reader = csv.DictReader(manifest)
        columns = {"audio", "language", "kind", "pause_start_ms", "pause_end_ms"}
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected columns {', '.join(sorted(columns))}")
        pauses = []
        for row in reader:
            try:
                audio = row["audio"].strip()
                language = row["language"].strip()
                kind = row["kind"].strip()
                start = int(row["pause_start_ms"])
                end = int(row["pause_end_ms"])
                if not audio or not language or kind not in {"mid_turn", "end_of_turn"}:
                    raise ValueError("expected audio, language, and a valid pause kind")
                if not 0 <= start < end:
                    raise ValueError("expected 0 <= pause_start_ms < pause_end_ms")
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
            pauses.append(Pause(path.parent / audio, language, kind, start, end))
    if not pauses:
        raise ValueError(f"{path}: no pauses to evaluate")
    return pauses


def load_audio(path):
    with wave.open(str(path)) as wav:
        rate = wav.getframerate()
        if (
            wav.getnchannels() != 1
            or wav.getsampwidth() != 2
            or rate not in (8000, 16000)
        ):
            raise ValueError(f"{path}: expected 8 or 16 kHz mono PCM16 WAV")
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    return audio.astype(np.float32) / 32768, rate


def first_completion(
    pause, audio, rate, predict, first_probe_ms, step_ms, max_wait_ms, threshold
):
    samples_per_ms = rate // 1000
    end_sample = pause.end_ms * samples_per_ms
    if end_sample > len(audio):
        raise ValueError(f"{pause.audio}: annotated pause ends after the recording")
    last_probe = min(max_wait_ms, pause.end_ms - pause.start_ms)
    if last_probe < first_probe_ms:
        raise ValueError(
            f"{pause.audio}: annotated pause is shorter than the first probe"
        )

    if rate != SAMPLING_RATE:
        from scipy.signal import resample_poly

    for delay in range(first_probe_ms, last_probe + 1, step_ms):
        sample = (pause.start_ms + delay) * samples_per_ms
        prefix = audio[:sample]
        # Resample the available prefix only: a filter on the full recording
        # would read samples beyond the time at which the model is evaluated.
        if rate != SAMPLING_RATE:
            prefix = resample_poly(prefix, up=SAMPLING_RATE // rate, down=1)
        if predict(prefix) > threshold:
            return delay
    return None


def evaluate(pauses, predict, first_probe_ms, step_ms, max_wait_ms, threshold):
    totals = PauseMetrics()
    per_language = defaultdict(PauseMetrics)
    for pause in pauses:
        audio, rate = load_audio(pause.audio)
        detection = first_completion(
            pause, audio, rate, predict, first_probe_ms, step_ms, max_wait_ms, threshold
        )
        totals.record(pause.kind, detection)
        per_language[pause.language].record(pause.kind, detection)
    return {
        "overall": totals.summary(),
        "by_language": {
            language: metrics.summary()
            for language, metrics in sorted(per_language.items())
        },
    }


def make_predictor(model):
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    extractor = WhisperFeatureExtractor(chunk_length=AUDIO_SECONDS)

    def predict(audio):
        audio = truncate_audio_to_last_n_seconds(audio, n_seconds=AUDIO_SECONDS)
        features = extractor(
            audio,
            sampling_rate=SAMPLING_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=AUDIO_SECONDS * SAMPLING_RATE,
            truncation=True,
            do_normalize=True,
        ).input_features.astype(np.float32, copy=False)
        return session.run(None, {"input_features": features})[0].item()

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV of annotated pauses")
    parser.add_argument(
        "--model", required=True, type=Path, help="Smart Turn CPU ONNX file"
    )
    parser.add_argument("--first-probe-ms", type=int, default=200)
    parser.add_argument("--step-ms", type=int, default=100)
    parser.add_argument("--max-wait-ms", type=int, default=2000)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not (0 < args.first_probe_ms <= args.max_wait_ms and args.step_ms > 0):
        parser.error("expected 0 < first probe <= max wait and step > 0")
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    try:
        pauses = read_manifest(args.manifest)
        report = evaluate(
            pauses,
            make_predictor(args.model),
            args.first_probe_ms,
            args.step_ms,
            args.max_wait_ms,
            args.threshold,
        )
    except (OSError, ValueError, wave.Error) as error:
        parser.error(str(error))
    report["settings"] = {
        "model": args.model.name,
        "first_probe_ms": args.first_probe_ms,
        "step_ms": args.step_ms,
        "max_wait_ms": args.max_wait_ms,
        "threshold": args.threshold,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
