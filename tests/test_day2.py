# tests/test_day2.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features.nlp_features import LinguisticFeatureExtractor

extractor = LinguisticFeatureExtractor()

responses = {

    "honest": (
        "I went to the store at 5pm. "
        "I bought milk and bread. "
        "I came home and cooked dinner. "
        "I called my sister after that."
    ),

    "deceptive": (
        "I don't know why you're asking me this. "
        "I never went there. "
        "I would never do something like that. "
        "Maybe someone else did it. "
        "I'm not sure why anyone would think that about me."
    ),

    "high_load": (
        "um so I was there maybe. "
        "or not I think. "
        "possibly around that time I guess. "
        "I don't really remember. "
        "it was a busy day I think."
    ),

    "manipulative": (
        "You always do this to me. "
        "Why would you ask that? "
        "I followed every single procedure exactly as required "
        "because I always take compliance seriously and that is "
        "why everything was done correctly and properly."
    )
}

print("=" * 55)
print(f"{'RESPONSE':<15} {'dec_score':>9} {'cog_load':>9} {'self_ref':>9} {'negation':>9} {'hedging':>9}")
print("=" * 55)

for label, text in responses.items():
    f = extractor.extract(text)
    print(
        f"{label:<15}"
        f"{f.deception_score:>9.3f}"
        f"{f.cognitive_load_score:>9.3f}"
        f"{f.self_reference_rate:>9.3f}"
        f"{f.negation_rate:>9.3f}"
        f"{f.hedging_rate:>9.3f}"
    )

print("=" * 55)
print("\nWhat to check:")
print("  deception_score:  manipulative > deceptive > high_load > honest")
print("  cognitive_load:   high_load > deceptive > honest")

# add this temporarily to tests/test_day2.py
f = extractor.extract(responses["manipulative"])
print("\nManipulative breakdown:")
print(f"  self_reference_rate : {f.self_reference_rate:.3f}")
print(f"  negation_rate       : {f.negation_rate:.3f}")
print(f"  hedging_rate        : {f.hedging_rate:.3f}")
print(f"  justification_rate  : {f.justification_rate:.3f}")
print(f"  deflection_count    : {f.deflection_count}")