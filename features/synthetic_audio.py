# features/synthetic_audio.py

import numpy as np


def generate_synthetic_speech(duration: float = 3.0,
                                sr: int = 16000,
                                base_pitch: float = 150.0,
                                pitch_instability: float = 0.0,
                                add_pauses: bool = False,
                                noise_level: float = 0.01) -> np.ndarray:
    """
    Generates fake 'speech-like' audio for testing without real recordings.
    """
    n_samples = int(duration * sr)
    t = np.linspace(0, duration, n_samples)

    # slower, smoother pitch wobble (real stress shows as slow drift,
    # not fast oscillation — fast oscillation breaks pitch trackers)
    wobble_freq = 0.8  # Hz — slow wobble
    pitch_wobble = base_pitch * (1 + pitch_instability * np.sin(2 * np.pi * wobble_freq * t))

    # build a cleaner harmonic signal with stronger fundamental
    signal = np.sin(2 * np.pi * pitch_wobble * t)             # fundamental (strongest)
    signal += 0.3 * np.sin(2 * np.pi * pitch_wobble * 2 * t)  # 2nd harmonic
    signal += 0.15 * np.sin(2 * np.pi * pitch_wobble * 3 * t) # 3rd harmonic

    # gentle amplitude envelope — avoid envelope dropping to near-zero
    envelope = 0.7 + 0.3 * np.sin(2 * np.pi * 1.5 * t)
    signal *= envelope

    # light background noise
    signal += noise_level * np.random.randn(n_samples)

    # insert pauses AFTER normalizing structure, using true silence (not just quiet)
    if add_pauses:
        n_pauses = 3
        pause_duration = int(0.4 * sr)
        for _ in range(n_pauses):
            start = np.random.randint(0, n_samples - pause_duration)
            signal[start:start + pause_duration] = 0.0001 * np.random.randn(pause_duration)

    signal = signal / (np.max(np.abs(signal)) + 1e-8) * 0.8
    return signal.astype(np.float32)