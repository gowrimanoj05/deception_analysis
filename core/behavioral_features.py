# core/behavioral_features.py

import re
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from dataclasses import dataclass
from typing import List
from input.transcript_parser import ConversationTurn


# ── Question type classification ──────────────────────────────
# Different question types exert different pressure levels
QUESTION_TYPES = {
    "financial": [
        "money", "pay", "paid", "salary", "payment", "payments",
        "invoice", "invoices", "transaction", "transfer", "amount",
        "totaling", "cost", "expense", "approved", "approve"
    ],
    "identity": [
        "who", "your name", "role", "position", "you personally",
        "did you know", "do you know", "familiar"
    ],
    "temporal": [
        "when", "what time", "how long", "date", "night", "day",
        "morning", "evening", "week", "month", "year", "friday",
        "saturday", "sunday", "monday", "tuesday", "wednesday", "thursday"
    ],
    "relational": [
        "relationship", "know", "knew", "met", "friend", "colleague",
        "partner", "associate", "brother", "sister", "family", "contact"
    ],
    "accusatory": [
        "why did you", "how could", "explain", "justify", "aware",
        "found that", "records show", "no evidence", "no records",
        "no delivery", "no work product"
    ],
    "closing": [
        "anything else", "anything further", "final", "last",
        "add anything", "like to say"
    ]
}

# pressure score per question type
QUESTION_PRESSURE = {
    "financial"  : 0.90,
    "accusatory" : 0.95,
    "relational" : 0.70,
    "identity"   : 0.65,
    "temporal"   : 0.50,
    "closing"    : 0.30,
    "general"    : 0.40
}


@dataclass
class BehavioralFeatures:
    """
    Behavioral scores for one Q&A turn.
    All scores are in range [0, 1].
    """
    turn_index: int = 0

    # question metadata
    question_type: str = "general"
    question_pressure: float = 0.0

    # evasion signals
    topic_drift_score: float = 0.0      # from TopicDriftDetector
    directness_score: float = 0.0       # did they actually answer?
    evasion_score: float = 0.0          # composite

    # manipulation signals
    over_explanation_score: float = 0.0  # too many words / justifications
    deflection_score: float = 0.0        # changing subject / attacking question
    manipulation_score: float = 0.0      # composite

    # response structure
    response_length_ratio: float = 0.0   # response words / question words
    answer_given: bool = True            # did they give a direct yes/no when expected


class BehavioralFeatureExtractor:
    """
    Extracts behavioral signals from Q&A pairs.

    Connects to:
    - Strategic Manipulation Theory (evasion, deflection)
    - Cognitive Load Theory (over-explanation, length ratio)
    """

    # phrases that signal the subject is not answering
    INDIRECT_OPENERS = [
        "why would", "why are you", "what do you mean",
        "i don't understand why", "that's not", "you always",
        "everyone", "that's different", "i think you should",
        "i don't see why", "i don't know why you"
    ]

    # phrases that signal over-justification
    JUSTIFICATION_MARKERS = [
        "because", "therefore", "that's why", "which is why",
        "in order to", "due to", "as a result", "furthermore",
        "additionally", "moreover", "the reason", "which means"
    ]

    # yes/no question patterns — these EXPECT a direct answer
    YES_NO_PATTERNS = [
        r"^did you", r"^were you", r"^have you", r"^are you",
        r"^do you", r"^was there", r"^is there", r"^would you",
        r"^could you", r"^can you confirm"
    ]

    def __init__(self, drift_detector=None):
        """
        Args:
            drift_detector: TopicDriftDetector instance (optional)
                           if None, drift score will be 0
        """
        self.drift_detector = drift_detector

    def extract(self, turn: ConversationTurn) -> BehavioralFeatures:
        """
        Extract behavioral features from one conversation turn.
        """
        features = BehavioralFeatures(turn_index=turn.turn_index)

        features.question_type = self._classify_question(turn.question)
        features.question_pressure = QUESTION_PRESSURE.get(
            features.question_type, 0.4
        )

        # topic drift
        if self.drift_detector:
            features.topic_drift_score = self.drift_detector.topic_drift_score(
                turn.question, turn.response
            )

        features.directness_score = self._compute_directness(
            turn.question, turn.response
        )
        features.response_length_ratio = (
            turn.word_count / max(len(turn.question.split()), 1)
        )
        features.over_explanation_score = self._compute_over_explanation(
            turn.response, features.response_length_ratio
        )
        features.deflection_score = self._compute_deflection(turn.response)
        features.answer_given = self._check_answer_given(
            turn.question, turn.response
        )

        # composite scores
        features.evasion_score = self._compute_evasion(features)
        features.manipulation_score = self._compute_manipulation(features)

        return features

    def extract_all(self,
                    turns: List[ConversationTurn]) -> List[BehavioralFeatures]:
        """Extract behavioral features for all turns."""
        return [self.extract(turn) for turn in turns]

    # ── private helpers ───────────────────────────────────────

    def _classify_question(self, question: str) -> str:
        """Classify question type by keyword matching."""
        q_lower = question.lower()
        scores = {}
        for qtype, keywords in QUESTION_TYPES.items():
            scores[qtype] = sum(1 for k in keywords if k in q_lower)
        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "general"

    def _compute_directness(self, question: str, response: str) -> float:
        """
        How directly does the response address the question?
        1.0 = very direct, 0.0 = completely indirect.

        Indirect signals:
        - Response opens with a challenge to the question
        - Response never uses first-person commitment
        - Response starts with a question back
        """
        r_lower = response.lower().strip()

        # check for indirect openers — strong evasion signal
        indirect_penalty = sum(
            0.25 for opener in self.INDIRECT_OPENERS
            if r_lower.startswith(opener) or r_lower[:60].find(opener) != -1
        )

        # direct answer starters — commitment signal
        direct_bonus = 0.0
        direct_starters = [
            "yes", "no", "i did", "i didn't", "i was", "i wasn't",
            "i have", "i haven't", "i knew", "i don't know"
        ]
        for starter in direct_starters:
            if r_lower.startswith(starter):
                direct_bonus = 0.3
                break

        directness = 0.5 + direct_bonus - indirect_penalty
        return round(float(np.clip(directness, 0.0, 1.0)), 3)

    def _compute_over_explanation(self, response: str,
                                   length_ratio: float) -> float:
        """
        Detects over-explanation:
        - Response is much longer than the question
        - Response contains many justification markers
        """
        # length signal: response more than 3x the question length
        length_signal = min(length_ratio / 6.0, 1.0)

        # justification density
        r_lower = response.lower()
        justification_count = sum(
            1 for marker in self.JUSTIFICATION_MARKERS
            if marker in r_lower
        )
        justification_signal = min(justification_count / 4.0, 1.0)

        score = 0.50 * length_signal + 0.50 * justification_signal
        return round(float(np.clip(score, 0.0, 1.0)), 3)

    def _compute_deflection(self, response: str) -> float:
        """
        Detects deflection — shifting focus away from the question.
        - Attacking the question itself
        - Bringing in irrelevant context
        - Questioning the interviewer's motives
        """
        r_lower = response.lower()

        deflection_phrases = [
            "why would you", "why are you", "you always",
            "that's not fair", "you're trying", "everyone knows",
            "i don't see why", "you should be looking",
            "rather than focusing", "singling me out",
            "i don't know why you"
        ]
        hits = sum(1 for phrase in deflection_phrases if phrase in r_lower)
        score = min(hits / 2.0, 1.0)
        return round(float(score), 3)

    def _check_answer_given(self, question: str, response: str) -> bool:
        """
        Checks whether a yes/no question actually received a yes/no answer.
        Returns False if question expected direct answer but didn't get one.
        """
        q_lower = question.lower().strip()
        r_lower = response.lower().strip()

        # is this a yes/no question?
        is_yes_no = any(
            re.match(pattern, q_lower)
            for pattern in self.YES_NO_PATTERNS
        )

        if not is_yes_no:
            return True  # not a yes/no question — no direct answer needed

        # does response contain a direct yes/no commitment?
        yes_no_words = [
            "yes", "no", "i did", "i didn't", "i was", "i wasn't",
            "i have", "i haven't", "i do", "i don't", "correct",
            "absolutely", "never", "not at all"
        ]
        has_answer = any(r_lower.startswith(w) or f" {w} " in r_lower
                         for w in yes_no_words)
        return has_answer

    def _compute_evasion(self, f: BehavioralFeatures) -> float:
        """
        Composite evasion score.
        High drift + low directness + no answer given = high evasion.
        """
        answer_penalty = 0.3 if not f.answer_given else 0.0

        score = (
            0.35 * f.topic_drift_score +
            0.35 * (1.0 - f.directness_score) +
            0.30 * answer_penalty
        )
        return round(float(np.clip(score, 0.0, 1.0)), 3)

    def _compute_manipulation(self, f: BehavioralFeatures) -> float:
        """
        Composite manipulation score.
        Over-explanation + deflection = manipulation.
        """
        score = (
            0.50 * f.over_explanation_score +
            0.50 * f.deflection_score
        )
        return round(float(np.clip(score, 0.0, 1.0)), 3)