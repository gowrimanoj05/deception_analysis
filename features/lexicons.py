# features/lexicons.py

# ── Theory: Linguistic Deception Indicators ──────────────────
# Low self-references = psychological distancing from the lie
SELF_REFERENCES = {
    "i", "me", "my", "mine", "myself",
    "i'm", "i've", "i'll", "i'd"
}

# High negations = over-denial pattern
NEGATIONS = {
    "not", "no", "never", "nothing", "nobody", "nowhere",
    "neither", "nor", "cannot", "can't", "won't", "don't",
    "doesn't", "didn't", "isn't", "wasn't", "aren't",
    "weren't", "shouldn't", "wouldn't", "couldn't",
    "haven't", "hasn't", "hadn't"
}

# High hedging = avoiding commitment, creating escape routes
HEDGING = {
    "maybe", "perhaps", "possibly", "probably", "might",
    "could", "seem", "seems", "seemed", "think", "believe",
    "guess", "suppose", "assume", "roughly", "approximately",
    "around", "generally", "usually", "sometimes"
}

# High certainty = overcompensation (protesting too much)
CERTAINTY = {
    "always", "never", "definitely", "absolutely", "certainly",
    "clearly", "obviously", "surely", "exactly", "completely",
    "totally", "entirely", "undoubtedly", "positively"
}

# ── Theory: Leakage (emotion leaking through language) ───────
NEGATIVE_EMOTION = {
    "hate", "angry", "furious", "terrible", "awful", "horrible",
    "scared", "afraid", "nervous", "anxious", "worried", "stressed",
    "upset", "frustrated", "confused", "annoyed", "uncomfortable"
}

POSITIVE_EMOTION = {
    "happy", "glad", "great", "wonderful", "love", "enjoy",
    "pleased", "satisfied", "comfortable", "confident",
    "calm", "relaxed", "good", "fine", "okay"
}

# ── Theory: Cognitive Load ────────────────────────────────────
# Filler words appear when brain is overloaded
FILLER_WORDS = {
    "um", "uh", "er", "ah", "well", "so", "like",
    "basically", "literally", "actually", "honestly", "anyway"
}

# ── Theory: Strategic Manipulation ───────────────────────────
# Over-explanation — justifying things nobody asked about
EXCESSIVE_JUSTIFICATION = {
    "because", "since", "therefore", "thus", "hence",
    "that's why", "the reason", "due to", "as a result",
    "in order to", "which means", "this is why"
}

# Deflection — shifting topic away from the question
DEFLECTION_PHRASES = [
    "what do you mean",
    "i don't understand why",
    "that's not fair",
    "you're trying to",
    "can we talk about something else",
    "that's a different matter",
    "why would you ask that",
    "you always",
    "everyone knows"
]