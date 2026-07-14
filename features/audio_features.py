# features/audio_features.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class AudioFeatures:
    """Holds all extracted audio features for one speech segment."""

    duration_seconds: float = 0.0

    # ── Pitch (F0) — Leakage Theory ──
    pitch_mean: float = 0.0
    pitch_std: float = 0.0
    pitch_range: float = 0.0
    pitch_variability: float = 0.0   # coefficient of variation

    # ── Energy — Leakage Theory ──
    energy_mean: float = 0.0
    energy_std: float = 0.0
    energy_variation: float = 0.0

    # ── Pauses — Cognitive Load Theory ──
    pause_count: int = 0
    pause_rate: float = 0.0           # pauses per second
    mean_pause_duration: float = 0.0
    silence_ratio: float = 0.0        # fraction of time silent
    response_delay: float = 0.0       # silence before speech starts

    # ── Speaking rate — Cognitive Load Theory ──
    speaking_rate_wps: float = 0.0    # words per second

    # ── Spectral / stress proxy — Leakage Theory ──
    spectral_flux_mean: float = 0.0
    spectral_flux_std: float = 0.0

    # ── Composite scores ──
    voice_stress_score: float = 0.0   # 0-1
    audio_cognitive_load: float = 0.0  # 0-1


class AudioFeatureExtractor:
    """
    Extracts behavioral audio features from speech.

    Usage:
        extractor = AudioFeatureExtractor()
        features = extractor.extract(audio_path="recording.wav")
    """

    def __init__(self, sr: int = 16000,
                 silence_db: float = -40.0,
                 min_pause_duration: float = 0.3):
        self.sr = sr
        self.silence_db = silence_db
        self.min_pause_duration = min_pause_duration

    def extract(self, audio_path: Optional[str] = None,
                y: Optional[np.ndarray] = None,
                word_count: int = 0) -> AudioFeatures:
        """
        Main method. Provide either audio_path or a pre-loaded array y.

        Args:
            audio_path: path to .wav/.mp3 file
            y: numpy array of audio samples (alternative to path)
            word_count: number of words spoken (for speaking rate)
        """
        if audio_path is not None:
            y, _ = librosa.load(audio_path, sr=self.sr)
        elif y is None:
            raise ValueError("Provide either audio_path or y")

        features = AudioFeatures()
        features.duration_seconds = len(y) / self.sr

        features = self._extract_pitch(y, features)
        features = self._extract_energy(y, features)
        features = self._extract_pauses(y, features)
        features = self._extract_spectral(y, features)

        if word_count > 0 and features.duration_seconds > 0:
            speech_time = features.duration_seconds * (1 - features.silence_ratio)
            features.speaking_rate_wps = word_count / max(speech_time, 0.1)

        features.voice_stress_score = self._compute_stress(features)
        features.audio_cognitive_load = self._compute_audio_cog_load(features)

        return features

    # ── Pitch extraction ───────────────────────────────────────

    def _extract_pitch(self, y, features: AudioFeatures) -> AudioFeatures:
        """
        Extracts fundamental frequency (F0) — the perceived pitch of voice.
        High variability can indicate emotional stress.
        """
        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sr
        )
        voiced_f0 = f0[voiced_flag & ~np.isnan(f0)]

        if len(voiced_f0) > 0:
            features.pitch_mean = float(np.mean(voiced_f0))
            features.pitch_std = float(np.std(voiced_f0))
            features.pitch_range = float(np.max(voiced_f0) - np.min(voiced_f0))
            features.pitch_variability = float(
                features.pitch_std / features.pitch_mean
                if features.pitch_mean > 0 else 0.0
            )
        return features

    # ── Energy extraction ──────────────────────────────────────

    def _extract_energy(self, y, features: AudioFeatures) -> AudioFeatures:
        """
        Extracts RMS energy — how loud/forceful the speech is.
        Energy spikes/dips can reflect emotional arousal.
        """
        rms = librosa.feature.rms(y=y)[0]
        features.energy_mean = float(np.mean(rms))
        features.energy_std = float(np.std(rms))
        features.energy_variation = float(
            features.energy_std / features.energy_mean
            if features.energy_mean > 0 else 0.0
        )
        return features

    # ── Pause detection ─────────────────────────────────────────

    def _extract_pauses(self, y, features: AudioFeatures) -> AudioFeatures:
        """
        Detects pauses using energy-based silence detection.
        More/longer pauses = higher cognitive load.
        """
        frame_length = int(self.sr * 0.025)
        hop_length = int(self.sr * 0.010)

        rms = librosa.feature.rms(y=y, frame_length=frame_length,
                                   hop_length=hop_length)[0]
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)
        is_silence = rms_db < self.silence_db
        frame_duration = hop_length / self.sr

        pauses = []
        in_pause = False
        pause_start = 0

        for i, silent in enumerate(is_silence):
            if silent and not in_pause:
                in_pause = True
                pause_start = i
            elif not silent and in_pause:
                duration = (i - pause_start) * frame_duration
                if duration >= self.min_pause_duration:
                    pauses.append(duration)
                in_pause = False

        if in_pause:
            duration = (len(is_silence) - pause_start) * frame_duration
            if duration >= self.min_pause_duration:
                pauses.append(duration)

        features.pause_count = len(pauses)
        total_silence = sum(pauses)
        features.silence_ratio = total_silence / features.duration_seconds if features.duration_seconds > 0 else 0
        features.pause_rate = features.pause_count / features.duration_seconds if features.duration_seconds > 0 else 0
        features.mean_pause_duration = float(np.mean(pauses)) if pauses else 0.0

        # response delay = leading silence before any speech
        leading_frames = 0
        for silent in is_silence:
            if silent:
                leading_frames += 1
            else:
                break
        features.response_delay = leading_frames * frame_duration

        return features

    # ── Spectral flux (stress proxy) ────────────────────────────

    def _extract_spectral(self, y, features: AudioFeatures) -> AudioFeatures:
        """
        Spectral flux = how rapidly the sound's frequency content changes.
        Irregular speech under stress tends to show more flux.
        """
        flux = librosa.onset.onset_strength(y=y, sr=self.sr)
        features.spectral_flux_mean = float(np.mean(flux))
        features.spectral_flux_std = float(np.std(flux))
        return features

    # ── Composite scores ────────────────────────────────────────

    def _compute_stress(self, f: AudioFeatures) -> float:
        """
        Combines pitch variability + energy variation + spectral flux
        into one voice stress score [0,1].
        """
        pitch_signal = min(f.pitch_variability / 0.5, 1.0)
        energy_signal = min(f.energy_variation / 2.0, 1.0)
        flux_signal = min(f.spectral_flux_mean / 10.0, 1.0)

        score = (
            0.40 * pitch_signal +
            0.30 * energy_signal +
            0.30 * flux_signal
        )
        return round(float(np.clip(score, 0, 1)), 3)

    def _compute_audio_cog_load(self, f: AudioFeatures) -> float:
        """
        Combines pause rate + response delay + silence ratio
        into a cognitive load score from audio alone [0,1].
        """
        pause_signal = min(f.pause_rate / 3.0, 1.0)
        delay_signal = min(f.response_delay / 2.0, 1.0)
        silence_signal = min(f.silence_ratio / 0.4, 1.0)

        score = (
            0.40 * pause_signal +
            0.35 * delay_signal +
            0.25 * silence_signal
        )
        return round(float(np.clip(score, 0, 1)), 3)