# tests/test_day1.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features.lexicons import (
    SELF_REFERENCES, NEGATIONS, HEDGING,
    FILLER_WORDS, DEFLECTION_PHRASES
)
# ... rest of the file stays the same

from features.lexicons import (
    SELF_REFERENCES, NEGATIONS, HEDGING,
    FILLER_WORDS, DEFLECTION_PHRASES
)

def test_lexicons():
    # test a few expected members
    assert "i"       in SELF_REFERENCES
    assert "never"   in NEGATIONS
    assert "maybe"   in HEDGING
    assert "um"      in FILLER_WORDS
    assert any("don't understand" in p for p in DEFLECTION_PHRASES)

    print("SELF_REFERENCES:", len(SELF_REFERENCES), "words")
    print("NEGATIONS:      ", len(NEGATIONS),       "words")
    print("HEDGING:        ", len(HEDGING),          "words")
    print("FILLER_WORDS:   ", len(FILLER_WORDS),     "words")
    print("DEFLECTIONS:    ", len(DEFLECTION_PHRASES),"phrases")
    print("\nAll lexicon tests passed!")

test_lexicons()

