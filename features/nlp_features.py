# features/nlp_features.py

import re
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataclasses import dataclass, field
from features.lexicons import (
    SELF_REFERENCES, NEGATIONS, HEDGING, CERTAINTY,
    NEGATIVE_EMOTION, POSITIVE_EMOTION, FILLER_WORDS,
    EXCESSIVE_JUSTIFICATION, DEFLECTION_PHRASES
)


# ── Data container ────────────────────────────────────────────
@dataclass
class LinguisticFeatures:
    """Holds all extracted features for one response."""

    # Basic stats
    word_count: int = 0
    sentence_count: int = 0
    avg_word_length: float = 0.0
    avg_sentence_length: float = 0.0

    # Deception indicators (rates = count / total words)
    self_reference_rate: float = 0.0
    negation_rate: float = 0.0
    hedging_rate: float = 0.0
    certainty_rate: float = 0.0

    # Emotion
    negative_emotion_rate: float = 0.0
    positive_emotion_rate: float = 0.0
    emotional_valence: float = 0.0      # positive - negative

    # Manipulation signals
    justification_rate: float = 0.0
    deflection_count: int = 0
    filler_rate: float = 0.0

    # Vocabulary diversity
    type_token_ratio: float = 0.0       # unique words / total words

    # Composite scores (computed last)
    deception_score: float = 0.0
    cognitive_load_score: float = 0.0


# ── Main extractor class ──────────────────────────────────────
class LinguisticFeatureExtractor:

    def extract(self, text: str) -> LinguisticFeatures:
        """
        Takes a raw text string.
        Returns a LinguisticFeatures object with all scores filled.
        """
        features = LinguisticFeatures()

        if not text or not text.strip():
            return features

        # 1. tokenize
        tokens = self._tokenize(text)
        sentences = self._split_sentences(text)

        if not tokens:
            return features

        n = len(tokens)

        # 2. basic stats
        features.word_count = n
        features.sentence_count = max(len(sentences), 1)
        features.avg_word_length = sum(len(t) for t in tokens) / n
        features.avg_sentence_length = n / features.sentence_count

        # 3. lexicon rates — all use same formula: count/total
        features.self_reference_rate   = self._rate(tokens, SELF_REFERENCES)
        features.negation_rate         = self._rate(tokens, NEGATIONS)
        features.hedging_rate          = self._rate(tokens, HEDGING)
        features.certainty_rate        = self._rate(tokens, CERTAINTY)
        features.negative_emotion_rate = self._rate(tokens, NEGATIVE_EMOTION)
        features.positive_emotion_rate = self._rate(tokens, POSITIVE_EMOTION)
        features.justification_rate    = self._rate(tokens, EXCESSIVE_JUSTIFICATION)
        features.filler_rate           = self._rate(tokens, FILLER_WORDS)

        # 4. emotional valence
        features.emotional_valence = (
            features.positive_emotion_rate - features.negative_emotion_rate
        )

        # 5. deflection — phrase level, not word level
        text_lower = text.lower()
        features.deflection_count = sum(
            1 for phrase in DEFLECTION_PHRASES if phrase in text_lower
        )

        # 6. vocabulary diversity
        features.type_token_ratio = len(set(tokens)) / n

        # 7. composite scores — must come after all rates are set
        features.deception_score     = self._deception_score(features)
        features.cognitive_load_score = self._cognitive_load_score(features)

        return features

    # ── private helpers ───────────────────────────────────────

    def _tokenize(self, text: str) -> list:
        """
        Lowercase and split into words.
        Preserves contractions like i'm, don't, i've.
        """
        return re.findall(r"\b[a-z]+(?:'[a-z]+)?\b", text.lower())

    def _split_sentences(self, text: str) -> list:
        """Split on . ! ? and return non-empty parts."""
        return [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]

    def _rate(self, tokens: list, lexicon: set) -> float:
        """Count lexicon matches, divide by total tokens."""
        count = sum(1 for t in tokens if t in lexicon)
        return count / len(tokens)

    def _deception_score(self, f: LinguisticFeatures) -> float:
        """
        Composite deception indicator [0, 1].
        Split into two sub-signals: linguistic deception + manipulation.
        """
    # ── Sub-signal 1: classic linguistic deception ──
        low_self_ref = max(0, 0.05 - f.self_reference_rate) / 0.05

        linguistic = (
            0.40 * low_self_ref +
            0.30 * min(f.negation_rate  / 0.10, 1.0) +
            0.30 * min(f.hedging_rate   / 0.10, 1.0)
        )

    # ── Sub-signal 2: manipulation / strategic deception ──
        manipulation = (
            0.60 * min(f.justification_rate / 0.04, 1.0) +
            0.40 * min(f.deflection_count   / 2.0,  1.0)
        )

    # ── Final score: take the higher of the two sub-signals ──
    # This way a manipulative person scores high even if they
    # don't show classic linguistic deception markers
        score = max(linguistic, manipulation)

        return round(max(0.0, min(1.0, score)), 3)

    def _cognitive_load_score(self, f: LinguisticFeatures) -> float:
        """
        Cognitive load proxy [0, 1].

        Under high load people:
        - Use shorter sentences
        - Use simpler/shorter words
        - Hedge more
        - Use filler words
        - Repeat words (low type-token ratio)
        """
        short_sentence = max(0, 1.0 - (f.avg_sentence_length / 15.0))
        simple_words   = max(0, 1.0 - (f.avg_word_length / 6.0))
        hedge_signal   = min(f.hedging_rate / 0.10, 1.0)
        filler_signal  = min(f.filler_rate  / 0.08, 1.0)
        low_vocab      = max(0, 1.0 - f.type_token_ratio)

        score = (
            0.25 * short_sentence +
            0.20 * simple_words   +
            0.20 * hedge_signal   +
            0.20 * filler_signal  +
            0.15 * low_vocab
        )
        return round(max(0.0, min(1.0, score)), 3)

# features/nlp_features.py  (add below your existing code)

import numpy as np


class RoBERTaExtractor:
    """
    Extracts semantic embeddings using RoBERTa.
    Each text gets converted to a 768-dimensional vector
    that captures meaning, not just word counts.
    """

    def __init__(self, model_name: str = "roberta-base"):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def _load(self):
        """Lazy load — only downloads model when first called."""
        if self._tokenizer is None:
            print("Loading RoBERTa model (first time only, ~500MB)...")
            from transformers import AutoTokenizer, AutoModel
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()
            print("Model loaded.")

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Returns a 768-dim numpy vector for one text string.
        Uses the [CLS] token — a summary of the whole input.
        """
        import torch

        self._load()

        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        with torch.no_grad():
            outputs = self._model(**inputs)

        # [CLS] token is at position 0 of last hidden state
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding.squeeze().numpy()

    def get_embeddings_batch(self, texts: list,
                              batch_size: int = 8) -> np.ndarray:
        """
        Returns embeddings for a list of texts.
        Shape: (len(texts), 768)
        """
        import torch

        self._load()
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self._tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            )
            with torch.no_grad():
                outputs = self._model(**inputs)

            cls = outputs.last_hidden_state[:, 0, :].numpy()
            all_embeddings.append(cls)

        return np.vstack(all_embeddings)

    def similarity(self, text1: str, text2: str) -> float:
        """
        Measures semantic similarity between two texts.
        Uses L2 distance converted to similarity score.
        More sensitive than raw cosine for short sentences.
        """
        e1 = self.get_embedding(text1)
        e2 = self.get_embedding(text2)

    # L2 distance — smaller = more similar
        l2_dist = float(np.linalg.norm(e1 - e2))

    # typical RoBERTa L2 distances range 5-25
    # convert to [0,1] where 1 = identical
        similarity = 1.0 / (1.0 + l2_dist / 10.0)
        return round(similarity, 3)

class TopicDriftDetector:

    STOPWORDS = {
        "the", "a", "an", "is", "are", "was", "were", "be",
        "have", "has", "do", "does", "did", "will", "would",
        "could", "should", "i", "you", "he", "she", "it",
        "we", "they", "to", "of", "in", "on", "at", "for",
        "and", "or", "but", "so", "this", "that", "my", "me",
        "where", "when", "what", "who", "why", "how", "did",
        "your", "our", "their", "which", "there", "here"
    }

    # question words that signal expected response content
    QUESTION_SIGNALS = {
        "where"   : {"place", "home", "house", "office", "location",
                     "there", "here", "city", "store", "work", "school",
                     "with", "friend", "family", "room", "outside"},
        "when"    : {"time", "day", "night", "morning", "evening",
                     "hour", "week", "month", "year", "before", "after",
                     "ago", "yesterday", "today", "monday", "tuesday",
                     "wednesday", "thursday", "friday", "saturday", "sunday"},
        "who"     : {"person", "man", "woman", "friend", "colleague",
                     "partner", "brother", "sister", "father", "mother",
                     "know", "met", "name", "people", "someone"},
        "approve" : {"yes", "no", "approved", "signed", "authorized",
                     "confirmed", "rejected", "checked", "reviewed"},
        "payment" : {"money", "paid", "payment", "amount", "transfer",
                     "bank", "account", "invoice", "transaction"},
        "know"    : {"yes", "no", "met", "seen", "familiar", "never",
                     "remember", "recognize"}
    }

    def __init__(self, roberta_extractor: RoBERTaExtractor = None):
        self.roberta = roberta_extractor or RoBERTaExtractor()

    def topic_drift_score(self, question: str, response: str) -> float:
        """
        Hybrid drift score [0, 1].
        0 = on-topic, 1 = completely drifted.
        """
        semantic_drift = self._semantic_drift(question, response)
        keyword_drift  = self._keyword_drift(question, response)

        score = 0.40 * semantic_drift + 0.60 * keyword_drift
        return round(float(score), 3)

    def analyze_conversation(self, turns: list) -> list:
        results = []
        for turn in turns:
            drift = self.topic_drift_score(
                turn['question'], turn['response']
            )
            results.append({
                'question'   : turn['question'],
                'response'   : turn['response'],
                'drift_score': drift,
                'flag'       : 'EVASIVE' if drift > 0.40 else 'ON-TOPIC'
            })
        return results

    def _semantic_drift(self, question: str, response: str) -> float:
        e1 = self.roberta.get_embedding(question)
        e2 = self.roberta.get_embedding(response)
        l2 = float(np.linalg.norm(e1 - e2))
        return float(np.clip(l2 / 20.0, 0.0, 1.0))

    def _keyword_drift(self, question: str, response: str) -> float:
        """
        Smart keyword drift:
        1. Check if response contains expected answer-type words
           for the question type (e.g. location words for 'where')
        2. Fall back to content word overlap
        """
        import re

        q_lower = question.lower()
        r_lower = response.lower()
        r_tokens = set(re.findall(r"\b[a-z]+\b", r_lower))

        # check question signals first
        for signal_word, expected_vocab in self.QUESTION_SIGNALS.items():
            if signal_word in q_lower:
                # does response contain any expected vocabulary?
                matches = r_tokens & expected_vocab
                if matches:
                    return 0.1   # on-topic — response has expected content
                else:
                    return 0.8   # response missing expected content type

        # fallback: content word overlap (ignore stopwords)
        def content_words(text):
            tokens = re.findall(r"\b[a-z]+\b", text.lower())
            return set(t for t in tokens if t not in self.STOPWORDS)

        q_words = content_words(question)
        r_words = content_words(response)

        if not q_words:
            return 0.5

        overlap = len(q_words & r_words)
        coverage = overlap / len(q_words)
        return round(1.0 - min(coverage * 2, 1.0), 3)