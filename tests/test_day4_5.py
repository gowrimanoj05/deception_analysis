# tests/test_day4_5.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features.audio_features import AudioFeatureExtractor
from features.synthetic_audio import generate_synthetic_speech

extractor = AudioFeatureExtractor()

print("=" * 60)
print("TEST 1: Calm, confident speech (stable pitch, no pauses)")
print("=" * 60)

calm_audio = generate_synthetic_speech(
    duration=3.0,
    base_pitch=140,
    pitch_instability=0.05,
    add_pauses=False
)
f1 = extractor.extract(y=calm_audio, word_count=12)

print(f"Pitch variability   : {f1.pitch_variability:.3f}")
print(f"Pause count         : {f1.pause_count}")
print(f"Response delay      : {f1.response_delay:.3f}s")
print(f"Voice stress score  : {f1.voice_stress_score:.3f}")
print(f"Audio cog load      : {f1.audio_cognitive_load:.3f}")

print("\n" + "=" * 60)
print("TEST 2: Stressed, hesitant speech (unstable pitch, pauses)")
print("=" * 60)

stressed_audio = generate_synthetic_speech(
    duration=3.0,
    base_pitch=140,
    pitch_instability=0.45,
    add_pauses=True
)
f2 = extractor.extract(y=stressed_audio, word_count=8)

print(f"Pitch variability   : {f2.pitch_variability:.3f}")
print(f"Pause count         : {f2.pause_count}")
print(f"Response delay      : {f2.response_delay:.3f}s")
print(f"Voice stress score  : {f2.voice_stress_score:.3f}")
print(f"Audio cog load      : {f2.audio_cognitive_load:.3f}")

print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)
print(f"{'Metric':<22}{'Calm':>10}{'Stressed':>12}")
print("-" * 44)
print(f"{'Voice stress':<22}{f1.voice_stress_score:>10.3f}{f2.voice_stress_score:>12.3f}")
print(f"{'Audio cog load':<22}{f1.audio_cognitive_load:>10.3f}{f2.audio_cognitive_load:>12.3f}")
print(f"{'Pause count':<22}{f1.pause_count:>10}{f2.pause_count:>12}")

print("\nExpected: Stressed should score higher on BOTH metrics.") 

# add temporarily to tests/test_day4_5.py
import librosa
import numpy as np

frame_length = int(16000 * 0.025)
hop_length = int(16000 * 0.010)

rms = librosa.feature.rms(y=stressed_audio, frame_length=frame_length, hop_length=hop_length)[0]
rms_db = librosa.amplitude_to_db(rms, ref=np.max)

print(f"RMS dB range: min={rms_db.min():.1f}, max={rms_db.max():.1f}")
print(f"Frames below -40dB: {np.sum(rms_db < -40)} out of {len(rms_db)}")
print(f"Sample dB values: {rms_db[:20].round(1)}")