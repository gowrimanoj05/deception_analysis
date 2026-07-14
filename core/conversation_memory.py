# core/conversation_memory.py

import re
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from input.transcript_parser import ConversationTurn


@dataclass
class StatementRecord:
    """
    A single claim or statement made by the subject.
    Tracked across turns for consistency checking.
    """
    turn_index: int
    statement: str
    topic: str         # what the statement is about
    entities: List[str] = field(default_factory=list)
    # entity types: location, time, person, action, object


@dataclass
class ConversationContext:
    """
    Running memory of the conversation.
    Updated after each turn.
    """
    # all statements made so far
    statement_history: List[StatementRecord] = field(
        default_factory=list
    )

    # topics already discussed
    discussed_topics: List[str] = field(default_factory=list)

    # claimed facts (key=topic, value=claimed value)
    claimed_facts: Dict[str, str] = field(default_factory=dict)

    # times the subject has evaded (cumulative)
    evasion_count: int = 0

    # evidence turns so far
    evidence_turns: List[int] = field(default_factory=list)

    # subject's baseline word count (from first 2 turns)
    baseline_word_count: float = 0.0

    # running deception risk scores
    risk_history: List[float] = field(default_factory=list)


class ConversationMemory:
    """
    Maintains conversation context across turns.
    Enables cross-turn analysis instead of per-turn-only scoring.

    Improvement #1: Makes analysis conversation-aware.
    """

    # entity extraction patterns
    TIME_PATTERNS = [
        r'\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b',
        r'\b(monday|tuesday|wednesday|thursday|friday|'
        r'saturday|sunday)\b',
        r'\b(morning|afternoon|evening|night|midnight|noon)\b',
        r'\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:jan|feb|mar|apr|may|'
        r'jun|jul|aug|sep|oct|nov|dec)\w*)\b',
        r'\b(yesterday|today|last\s+\w+|that\s+night|'
        r'that\s+evening|that\s+morning)\b'
    ]

    LOCATION_PATTERNS = [
        r'\b(at\s+(?:home|work|the\s+office|the\s+store|'
        r'the\s+mall|the\s+bank))\b',
        r'\b(in\s+(?:the\s+)?(?:\w+\s+)?(?:room|building|'
        r'office|city|town|area|department))\b',
    ]

    PERSON_PATTERNS = [
        r'\b(my\s+(?:brother|sister|wife|husband|friend|'
        r'colleague|manager|boss|partner))\b',
        r'\b(he|she|they|him|her|them)\s+(?:told|said|'
        r'asked|came|went|was|were)\b',
    ]

    def __init__(self):
        self.context = ConversationContext()

    def update(self, turn: ConversationTurn,
               risk_score: float) -> ConversationContext:
        """
        Update conversation memory with a new turn.
        Call this after analyzing each turn.
        """
        # extract entities from response
        entities = self._extract_entities(turn.response)

        # create statement record
        record = StatementRecord(
            turn_index=turn.turn_index,
            statement=turn.response,
            topic=self._classify_topic(turn.question),
            entities=entities
        )
        self.context.statement_history.append(record)

        # update discussed topics
        topic = self._classify_topic(turn.question)
        if topic not in self.context.discussed_topics:
            self.context.discussed_topics.append(topic)

        # extract and store claimed facts
        self._update_claimed_facts(turn, entities)

        # track evidence turns
        if turn.evidence_mentioned:
            self.context.evidence_turns.append(turn.turn_index)

        # update baseline (first 2 turns)
        if turn.turn_index < 2:
            existing = self.context.baseline_word_count
            if existing == 0:
                self.context.baseline_word_count = turn.word_count
            else:
                self.context.baseline_word_count = (
                    existing + turn.word_count
                ) / 2

        # track risk history
        self.context.risk_history.append(risk_score)

        return self.context

    def get_prior_statements_on_topic(self,
                                       topic: str) -> List[StatementRecord]:
        """Get all prior statements on a given topic."""
        return [
            s for s in self.context.statement_history
            if s.topic == topic
        ]

    def get_context_for_turn(self, turn: ConversationTurn) -> dict:
        """
        Build context dict for a specific turn —
        what the system knows from previous turns.
        """
        topic = self._classify_topic(turn.question)
        prior = self.get_prior_statements_on_topic(topic)

        return {
            "topic": topic,
            "prior_statements_on_topic": prior,
            "discussed_topics": self.context.discussed_topics.copy(),
            "claimed_facts": self.context.claimed_facts.copy(),
            "evasion_count": self.context.evasion_count,
            "evidence_turns_so_far": self.context.evidence_turns.copy(),
            "baseline_word_count": self.context.baseline_word_count,
            "risk_trajectory": self.context.risk_history.copy(),
            "is_returning_to_topic": len(prior) > 0,
            "prior_evasion_on_topic": any(
                "evasion" in str(s.entities)
                for s in prior
            )
        }

    def increment_evasion(self):
        """Call this when evasion is detected."""
        self.context.evasion_count += 1

    # ── private helpers ───────────────────────────────────────

    def _extract_entities(self, text: str) -> List[str]:
        """Extract time, location, person entities from text."""
        entities = []
        text_lower = text.lower()

        for pattern in self.TIME_PATTERNS:
            matches = re.findall(pattern, text_lower)
            entities.extend([f"TIME:{m}" for m in matches if m])

        for pattern in self.LOCATION_PATTERNS:
            matches = re.findall(pattern, text_lower)
            entities.extend([f"LOC:{m}" for m in matches if m])

        for pattern in self.PERSON_PATTERNS:
            matches = re.findall(pattern, text_lower)
            entities.extend([f"PERSON:{m}" for m in matches if m])

        return list(set(entities))

    def _classify_topic(self, question: str) -> str:
        """Classify what topic a question is about."""
        q_lower = question.lower()

        topics = {
            "whereabouts"  : ["where", "location", "were you",
                               "home", "office", "place"],
            "financial"    : ["money", "payment", "paid", "invoice",
                               "transaction", "approved", "amount"],
            "relationships": ["know", "knew", "relationship",
                               "friend", "colleague", "family",
                               "brother", "sister"],
            "timeline"     : ["when", "time", "date", "night",
                               "morning", "evening", "hour"],
            "actions"      : ["did you", "have you", "were you",
                               "approve", "sign", "take", "go"],
            "knowledge"    : ["aware", "familiar", "know about",
                               "heard", "told"],
        }

        for topic, keywords in topics.items():
            if any(k in q_lower for k in keywords):
                return topic
        return "general"

    def _update_claimed_facts(self, turn: ConversationTurn,
                               entities: List[str]):
        """Store facts the subject claims."""
        topic = self._classify_topic(turn.question)
        r_lower = turn.response.lower()

        # look for definitive statements
        definitive_patterns = [
            (r"i was (\w+ ?\w+)", f"{topic}_location"),
            (r"i (?:did|didn't|never|always) (.{5,40})",
             f"{topic}_action"),
            (r"(?:at|around|about) (\d{1,2}(?::\d{2})?\s*"
             r"(?:am|pm)?)", f"{topic}_time"),
        ]

        for pattern, fact_key in definitive_patterns:
            m = re.search(pattern, r_lower)
            if m:
                self.context.claimed_facts[fact_key] = m.group(1)