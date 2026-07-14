# core/contradiction_detector.py

import re
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from input.transcript_parser import ConversationTurn
from core.conversation_memory import ConversationMemory, StatementRecord


@dataclass
class Contradiction:
    turn_a: int
    turn_b: int
    statement_a: str
    statement_b: str
    topic: str
    contradiction_type: str
    severity: float
    explanation: str


@dataclass
class EvidencePressureEvent:
    evidence_turn: int
    evidence_type: str
    pre_risk: float
    post_risk: float
    behavior_change: float
    response_length_change: float
    flagged: bool


@dataclass
class ContradictionAnalysis:
    contradictions: List[Contradiction]
    evidence_pressure_events: List[EvidencePressureEvent]
    contradiction_risk_boost: float
    most_contradicted_topic: str
    contradiction_summary: str


class ContradictionDetector:

    ANTONYM_PAIRS = [
        ("yes", "no"), ("did", "didn't"), ("was", "wasn't"),
        ("knew", "didn't know"), ("went", "didn't go"),
        ("saw", "didn't see"), ("met", "never met"),
        ("approved", "didn't approve"), ("signed", "didn't sign"),
        ("aware", "not aware"), ("familiar", "not familiar"),
        ("remember", "don't remember"), ("know", "don't know"),
    ]

    REVISION_SIGNALS = [
        "actually, i",
        "what i meant was",
        "let me clarify",
        "to be more accurate",
        "i should say",
        "i misspoke",
        "what i should have said",
        "i think i said",
        "i may have been wrong",
        "let me rephrase",
        "i need to correct",
        "i want to clarify",
        "correction:",
        "to correct myself"
    ]

    def __init__(self, memory: ConversationMemory):
        self.memory = memory

    def analyze(self, turns: List[ConversationTurn],
                turn_risks: List[float]) -> ContradictionAnalysis:
        contradictions = self._detect_contradictions(turns)
        contradictions = self._deduplicate_certainty_reversals(
            contradictions
        )
        evidence_events = self._analyze_evidence_pressure(
            turns, turn_risks
        )
        risk_boost = self._compute_risk_boost(
            contradictions, evidence_events
        )
        most_contradicted = self._most_contradicted_topic(contradictions)
        summary = self._build_summary(
            contradictions, evidence_events, most_contradicted
        )
        return ContradictionAnalysis(
            contradictions=contradictions,
            evidence_pressure_events=evidence_events,
            contradiction_risk_boost=risk_boost,
            most_contradicted_topic=most_contradicted,
            contradiction_summary=summary
        )

    # ── Contradiction detection ───────────────────────────────

    def _detect_contradictions(self,
                                turns: List[ConversationTurn]
                                ) -> List[Contradiction]:
        contradictions = []
        seen_pairs = set()

        for i in range(len(turns)):
            for j in range(i + 1, len(turns)):
                pair_key = (i, j)
                if pair_key in seen_pairs:
                    continue

                turn_a = turns[i]
                turn_b = turns[j]

                topic_a = self.memory._classify_topic(turn_a.question)
                topic_b = self.memory._classify_topic(turn_b.question)

                if topic_a != topic_b and \
                   topic_a != "general" and topic_b != "general":
                    continue

                contradiction = self._compare_statements(
                    turn_a, turn_b, topic_a
                )
                if contradiction:
                    seen_pairs.add(pair_key)
                    contradictions.append(contradiction)

        # detect revisions — only once per turn
        seen_revision_turns = set()
        for j, turn in enumerate(turns):
            if j in seen_revision_turns:
                continue
            revision = self._detect_revision(turn, j)
            if revision:
                seen_revision_turns.add(j)
                contradictions.append(revision)

        return contradictions

    def _deduplicate_certainty_reversals(self,
                                          contradictions: List[Contradiction]
                                          ) -> List[Contradiction]:
        """Keep only the most severe certainty reversal per source turn."""
        non_certainty = [
            c for c in contradictions
            if c.contradiction_type != "certainty_reversal"
        ]
        certainty = [
            c for c in contradictions
            if c.contradiction_type == "certainty_reversal"
        ]

        # group by turn_a, keep highest severity
        by_turn_a: Dict[int, Contradiction] = {}
        for c in certainty:
            if c.turn_a not in by_turn_a or \
               c.severity > by_turn_a[c.turn_a].severity:
                by_turn_a[c.turn_a] = c

        return non_certainty + list(by_turn_a.values())

    def _compare_statements(self,
                             turn_a: ConversationTurn,
                             turn_b: ConversationTurn,
                             topic: str
                             ) -> Optional[Contradiction]:
        r_a = turn_a.response.lower()
        r_b = turn_b.response.lower()

        for word_a, word_b in self.ANTONYM_PAIRS:
            a_has_positive = self._contains_claim(r_a, word_a)
            a_has_negative = self._contains_claim(r_a, word_b)
            b_has_positive = self._contains_claim(r_b, word_a)
            b_has_negative = self._contains_claim(r_b, word_b)

            if a_has_positive and b_has_negative:
                return Contradiction(
                    turn_a=turn_a.turn_index,
                    turn_b=turn_b.turn_index,
                    statement_a=turn_a.response[:100],
                    statement_b=turn_b.response[:100],
                    topic=topic,
                    contradiction_type="direct",
                    severity=0.85,
                    explanation=(
                        f"Earlier claimed '{word_a}' "
                        f"but later said '{word_b}'"
                    )
                )
            if a_has_negative and b_has_positive:
                return Contradiction(
                    turn_a=turn_a.turn_index,
                    turn_b=turn_b.turn_index,
                    statement_a=turn_a.response[:100],
                    statement_b=turn_b.response[:100],
                    topic=topic,
                    contradiction_type="direct",
                    severity=0.85,
                    explanation=(
                        f"Earlier claimed '{word_b}' "
                        f"but later said '{word_a}'"
                    )
                )

        certain_a = self._certainty_level(r_a)
        certain_b = self._certainty_level(r_b)

        if certain_a > 0.7 and certain_b < 0.3:
            return Contradiction(
                turn_a=turn_a.turn_index,
                turn_b=turn_b.turn_index,
                statement_a=turn_a.response[:100],
                statement_b=turn_b.response[:100],
                topic=topic,
                contradiction_type="certainty_reversal",
                severity=0.60,
                explanation=(
                    "Subject was certain earlier but became "
                    "uncertain about the same topic later"
                )
            )
        return None

    def _detect_revision(self, turn: ConversationTurn,
                          turn_idx: int) -> Optional[Contradiction]:
        r_lower = turn.response.lower()
        for signal in self.REVISION_SIGNALS:
            if signal in r_lower:
                return Contradiction(
                    turn_a=max(0, turn_idx - 1),
                    turn_b=turn.turn_index,
                    statement_a="(prior statement)",
                    statement_b=turn.response[:100],
                    topic=self.memory._classify_topic(turn.question),
                    contradiction_type="story_revision",
                    severity=0.70,
                    explanation=(
                        f"Subject used revision signal "
                        f"'{signal}' — correcting earlier account"
                    )
                )
        return None

    def _contains_claim(self, text: str, word: str) -> bool:
        pattern = rf'\b{re.escape(word)}\b'
        return bool(re.search(pattern, text))

    def _certainty_level(self, text: str) -> float:
        certain_words = {
            "definitely", "certainly", "absolutely", "clearly",
            "yes", "no", "never", "always", "exactly", "i did",
            "i was", "i know"
        }
        uncertain_words = {
            "maybe", "perhaps", "possibly", "might", "could",
            "i think", "i believe", "i'm not sure", "i don't recall",
            "i can't remember", "i may have", "i'm not certain",
            "approximately", "around", "i'd need to check"
        }
        certain_count = sum(1 for w in certain_words if w in text)
        uncertain_count = sum(1 for w in uncertain_words if w in text)
        total = certain_count + uncertain_count
        if total == 0:
            return 0.5
        return certain_count / total

    # ── Evidence pressure analysis ────────────────────────────

    def _analyze_evidence_pressure(self,
                                    turns: List[ConversationTurn],
                                    turn_risks: List[float]
                                    ) -> List[EvidencePressureEvent]:
        events = []
        for i, turn in enumerate(turns):
            if not turn.evidence_mentioned:
                continue

            pre_turns  = max(0, i - 2)
            post_turns = min(len(turns), i + 3)

            pre_risk = float(np.mean(turn_risks[pre_turns:i])) \
                if i > 0 else 0.0
            post_risk = float(np.mean(turn_risks[i:post_turns])) \
                if i < len(turn_risks) else 0.0

            behavior_change = post_risk - pre_risk

            pre_lengths  = [turns[k].word_count
                            for k in range(pre_turns, i)]
            post_lengths = [turns[k].word_count
                            for k in range(i, post_turns)
                            if k < len(turns)]

            pre_avg_len  = float(np.mean(pre_lengths)) \
                if pre_lengths else 0.0
            post_avg_len = float(np.mean(post_lengths)) \
                if post_lengths else 0.0
            length_change = post_avg_len - pre_avg_len

            flagged = (
                behavior_change > 0.10 or
                abs(length_change) > 10
            )

            events.append(EvidencePressureEvent(
                evidence_turn=i,
                evidence_type=turn.evidence_type,
                pre_risk=round(pre_risk, 3),
                post_risk=round(post_risk, 3),
                behavior_change=round(behavior_change, 3),
                response_length_change=round(length_change, 1),
                flagged=flagged
            ))
        return events

    # ── Scoring helpers ───────────────────────────────────────

    def _compute_risk_boost(self,
                             contradictions: List[Contradiction],
                             evidence_events: List[EvidencePressureEvent]
                             ) -> float:
        if not contradictions and not evidence_events:
            return 0.0

        if contradictions:
            max_severity = max(c.severity for c in contradictions)
            n_serious = sum(
                1 for c in contradictions if c.severity > 0.6
            )
            contradiction_boost = min(
                max_severity * 0.3 + n_serious * 0.05, 0.30
            )
        else:
            contradiction_boost = 0.0

        flagged_events = [e for e in evidence_events if e.flagged]
        evidence_boost = min(len(flagged_events) * 0.05, 0.15)

        return round(
            min(contradiction_boost + evidence_boost, 0.40), 3
        )

    def _most_contradicted_topic(self,
                                  contradictions: List[Contradiction]
                                  ) -> str:
        if not contradictions:
            return "none"
        topic_counts: Dict[str, int] = {}
        for c in contradictions:
            topic_counts[c.topic] = topic_counts.get(c.topic, 0) + 1
        return max(topic_counts, key=topic_counts.get)

    def _build_summary(self,
                        contradictions: List[Contradiction],
                        evidence_events: List[EvidencePressureEvent],
                        most_contradicted: str) -> str:
        parts = []
        if contradictions:
            direct = [c for c in contradictions
                      if c.contradiction_type == "direct"]
            revisions = [c for c in contradictions
                         if c.contradiction_type == "story_revision"]
            if direct:
                parts.append(
                    f"{len(direct)} direct contradiction(s) detected."
                )
            if revisions:
                parts.append(
                    f"{len(revisions)} story revision(s) detected."
                )
            if most_contradicted != "none":
                parts.append(
                    f"Most contradictions on topic: {most_contradicted}."
                )
        else:
            parts.append("No direct contradictions detected.")

        flagged = [e for e in evidence_events if e.flagged]
        if flagged:
            parts.append(
                f"{len(flagged)} evidence presentation(s) triggered "
                f"significant behavioral change."
            )
        return " ".join(parts)