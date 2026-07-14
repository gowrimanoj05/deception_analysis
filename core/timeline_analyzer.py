# core/timeline_analyzer.py

import re
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from input.transcript_parser import ConversationTurn


@dataclass
class TimelineEvent:
    """A single event extracted from a response."""
    turn_index: int
    event_description: str
    time_reference: str      # "at 6pm", "on friday", "that morning"
    location: str            # extracted location if any
    action: str              # what happened
    people_involved: List[str] = field(default_factory=list)


@dataclass
class TimelineInconsistency:
    """An inconsistency detected in the timeline."""
    turn_a: int
    turn_b: int
    event_a: str
    event_b: str
    inconsistency_type: str  # "time", "location", "sequence", "person"
    severity: float
    explanation: str


@dataclass
class TimelineAnalysis:
    """Full timeline analysis result."""
    events: List[TimelineEvent]
    inconsistencies: List[TimelineInconsistency]
    timeline_risk_boost: float
    has_clear_timeline: bool
    vagueness_score: float   # how vague are time references? [0-1]
    timeline_summary: str


class TimelineAnalyzer:
    """
    Extracts and analyzes timeline consistency across turns.

    Improvement #4: Timeline consistency module.
    Detects inconsistencies in events, times, locations, actions.
    """

    # time extraction patterns
    TIME_PATTERNS = [
        (r'\b(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b',     "clock_time"),
        (r'\b(monday|tuesday|wednesday|thursday|friday|'
         r'saturday|sunday)\b',                          "day_of_week"),
        (r'\b(morning|afternoon|evening|night|midnight|'
         r'noon|lunchtime)\b',                           "time_of_day"),
        (r'\b(yesterday|today|that day|that night|'
         r'that morning|that evening|that afternoon)\b', "relative_day"),
        (r'\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:january|'
         r'february|march|april|may|june|july|august|'
         r'september|october|november|december)\w*)\b',  "calendar_date"),
        (r'\b(last\s+(?:week|month|year|monday|tuesday|'
         r'wednesday|thursday|friday|saturday|sunday))\b',"relative_time"),
        (r'\b(before|after|during|while|when|until|'
         r'around|about|approximately)\b',               "vague_time"),
    ]

    LOCATION_PATTERNS = [
        r'\b(?:at|in|near|by|inside|outside)\s+'
        r'(?:the\s+)?([a-z]+(?:\s+[a-z]+)?)\b',
        r'\b(?:home|work|office|store|mall|bank|restaurant|'
        r'hotel|bar|school|hospital|gym|park)\b',
    ]

    ACTION_PATTERNS = [
        r'\b(?:went|came|left|arrived|stayed|met|saw|'
        r'called|texted|spoke|talked|bought|paid|'
        r'signed|approved|sent|received|took|gave)\b',
    ]

    # vague time words that indicate deliberate imprecision
    VAGUE_TIME_WORDS = {
        "sometime", "around", "approximately", "roughly",
        "maybe", "possibly", "i think", "i believe",
        "not sure when", "can't remember when", "don't recall"
    }

    def analyze(self,
                turns: List[ConversationTurn]) -> TimelineAnalysis:
        """Extract and analyze timeline from all turns."""

        # extract events from each turn
        events = []
        for turn in turns:
            event = self._extract_event(turn)
            if event:
                events.append(event)

        # detect inconsistencies
        inconsistencies = self._detect_inconsistencies(events, turns)

        # compute vagueness score
        vagueness = self._compute_vagueness(turns)

        # compute risk boost
        risk_boost = self._compute_risk_boost(
            inconsistencies, vagueness
        )

        has_clear = len(events) > 0 and vagueness < 0.5
        summary   = self._build_summary(
            events, inconsistencies, vagueness
        )

        return TimelineAnalysis(
            events=events,
            inconsistencies=inconsistencies,
            timeline_risk_boost=risk_boost,
            has_clear_timeline=has_clear,
            vagueness_score=vagueness,
            timeline_summary=summary
        )

    # ── Event extraction ──────────────────────────────────────

    def _extract_event(self,
                        turn: ConversationTurn
                        ) -> Optional[TimelineEvent]:
        """Extract a timeline event from one turn's response."""
        r_lower = turn.response.lower()

        # extract time references
        time_refs = []
        for pattern, ttype in self.TIME_PATTERNS:
            matches = re.findall(pattern, r_lower)
            for m in matches:
                if m:
                    time_refs.append(m if isinstance(m, str) else m[0])

        # extract locations
        locations = []
        for pattern in self.LOCATION_PATTERNS:
            matches = re.findall(pattern, r_lower)
            locations.extend(matches)

        # extract actions
        actions = re.findall(
            self.ACTION_PATTERNS[0], r_lower
        )

        # only create event if we found something concrete
        if not time_refs and not actions:
            return None

        return TimelineEvent(
            turn_index=turn.turn_index,
            event_description=turn.response[:150],
            time_reference=", ".join(time_refs[:3]) if time_refs else "",
            location=locations[0] if locations else "",
            action=actions[0] if actions else "",
        )

    # ── Inconsistency detection ───────────────────────────────

    def _detect_inconsistencies(self,
                                  events: List[TimelineEvent],
                                  turns: List[ConversationTurn]
                                  ) -> List[TimelineInconsistency]:
        """Compare events for timeline inconsistencies."""
        inconsistencies = []

        for i in range(len(events)):
            for j in range(i + 1, len(events)):
                ea = events[i]
                eb = events[j]

                # check time inconsistency
                time_inc = self._check_time_inconsistency(ea, eb)
                if time_inc:
                    inconsistencies.append(time_inc)

                # check location inconsistency
                loc_inc = self._check_location_inconsistency(ea, eb)
                if loc_inc:
                    inconsistencies.append(loc_inc)

        # check for vagueness suddenly increasing
        # (subject becomes deliberately imprecise)
        vagueness_inc = self._check_vagueness_shift(turns)
        inconsistencies.extend(vagueness_inc)

        return inconsistencies

    def _check_time_inconsistency(self,
                                   ea: TimelineEvent,
                                   eb: TimelineEvent
                                   ) -> Optional[TimelineInconsistency]:
        """Check if two events have conflicting times."""
        if not ea.time_reference or not eb.time_reference:
            return None

        # look for conflicting AM/PM claims
        time_pattern = r'(\d{1,2})(?::\d{2})?\s*(am|pm)'
        match_a = re.search(time_pattern, ea.time_reference)
        match_b = re.search(time_pattern, eb.time_reference)

        if match_a and match_b:
            hour_a, period_a = int(match_a.group(1)), match_a.group(2)
            hour_b, period_b = int(match_b.group(1)), match_b.group(2)

            # convert to 24h
            h24_a = hour_a + (12 if period_a == "pm" and hour_a != 12
                              else 0)
            h24_b = hour_b + (12 if period_b == "pm" and hour_b != 12
                              else 0)

            # if both claim same hour but different AM/PM
            if hour_a == hour_b and period_a != period_b:
                return TimelineInconsistency(
                    turn_a=ea.turn_index,
                    turn_b=eb.turn_index,
                    event_a=ea.event_description[:80],
                    event_b=eb.event_description[:80],
                    inconsistency_type="time",
                    severity=0.75,
                    explanation=(
                        f"Claimed {hour_a}{period_a} in Turn "
                        f"{ea.turn_index+1} but {hour_b}{period_b} "
                        f"in Turn {eb.turn_index+1}"
                    )
                )

        # day of week conflict
        days = {"monday", "tuesday", "wednesday", "thursday",
                "friday", "saturday", "sunday"}
        days_a = {d for d in days if d in ea.time_reference}
        days_b = {d for d in days if d in eb.time_reference}

        if days_a and days_b and not days_a.intersection(days_b):
            if ea.action and eb.action and ea.action == eb.action:
                return TimelineInconsistency(
                    turn_a=ea.turn_index,
                    turn_b=eb.turn_index,
                    event_a=ea.event_description[:80],
                    event_b=eb.event_description[:80],
                    inconsistency_type="time",
                    severity=0.65,
                    explanation=(
                        f"Claimed different days for similar events: "
                        f"{days_a} vs {days_b}"
                    )
                )
        return None

    def _check_location_inconsistency(self,
                                       ea: TimelineEvent,
                                       eb: TimelineEvent
                                       ) -> Optional[TimelineInconsistency]:
        """Check if two events claim conflicting locations."""
        if not ea.location or not eb.location:
            return None
        if ea.location == eb.location:
            return None

        # only flag if the same action or time reference appears
        same_time = (ea.time_reference and eb.time_reference and
                     ea.time_reference == eb.time_reference)
        same_action = (ea.action and eb.action and
                       ea.action == eb.action)

        if same_time or same_action:
            return TimelineInconsistency(
                turn_a=ea.turn_index,
                turn_b=eb.turn_index,
                event_a=ea.event_description[:80],
                event_b=eb.event_description[:80],
                inconsistency_type="location",
                severity=0.70,
                explanation=(
                    f"Claimed different locations for "
                    f"same event: '{ea.location}' vs '{eb.location}'"
                )
            )
        return None

    def _check_vagueness_shift(self,
                                turns: List[ConversationTurn]
                                ) -> List[TimelineInconsistency]:
        """
        Detect when subject suddenly becomes very vague
        about time/location after being specific earlier.
        This is a strong evasion signal.
        """
        inconsistencies = []
        vagueness_scores = [
            self._turn_vagueness(turn) for turn in turns
        ]

        for i in range(2, len(vagueness_scores)):
            prev_avg = float(
                sum(vagueness_scores[max(0,i-2):i]) /
                max(len(vagueness_scores[max(0,i-2):i]), 1)
            )
            current = vagueness_scores[i]

            if current - prev_avg > 0.4:
                inconsistencies.append(TimelineInconsistency(
                    turn_a=turns[max(0, i-1)].turn_index,
                    turn_b=turns[i].turn_index,
                    event_a="(previously specific)",
                    event_b=turns[i].response[:80],
                    inconsistency_type="vagueness_shift",
                    severity=0.55,
                    explanation=(
                        f"Subject became significantly more vague "
                        f"at Turn {turns[i].turn_index+1} after "
                        f"being specific earlier"
                    )
                ))
        return inconsistencies

    def _turn_vagueness(self, turn: ConversationTurn) -> float:
        """How vague is the time/location information in this turn?"""
        r_lower = turn.response.lower()
        vague_count = sum(
            1 for w in self.VAGUE_TIME_WORDS if w in r_lower
        )
        specific_count = len(re.findall(
            r'\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b', r_lower
        ))
        specific_count += len(re.findall(
            r'\b(?:monday|tuesday|wednesday|thursday|'
            r'friday|saturday|sunday)\b', r_lower
        ))

        total = vague_count + specific_count
        if total == 0:
            return 0.5
        return vague_count / total

    # ── Scoring helpers ───────────────────────────────────────

    def _compute_vagueness(self,
                            turns: List[ConversationTurn]) -> float:
        """Overall vagueness score across all turns."""
        if not turns:
            return 0.0
        scores = [self._turn_vagueness(t) for t in turns]
        return round(float(sum(scores) / len(scores)), 3)

    def _compute_risk_boost(self,
                             inconsistencies: List[TimelineInconsistency],
                             vagueness: float) -> float:
        """How much to boost risk based on timeline issues."""
        if not inconsistencies and vagueness < 0.5:
            return 0.0

        inc_boost = sum(
            i.severity * 0.1 for i in inconsistencies
        )
        vagueness_boost = max(0, (vagueness - 0.5) * 0.2)

        return round(min(inc_boost + vagueness_boost, 0.30), 3)

    def _build_summary(self,
                        events: List[TimelineEvent],
                        inconsistencies: List[TimelineInconsistency],
                        vagueness: float) -> str:
        """Build narrative summary of timeline analysis."""
        parts = []

        if events:
            parts.append(
                f"{len(events)} timeline event(s) extracted."
            )

        if inconsistencies:
            time_inc = [i for i in inconsistencies
                        if i.inconsistency_type == "time"]
            loc_inc  = [i for i in inconsistencies
                        if i.inconsistency_type == "location"]
            vague_inc = [i for i in inconsistencies
                         if i.inconsistency_type == "vagueness_shift"]

            if time_inc:
                parts.append(
                    f"{len(time_inc)} time inconsistency/ies detected."
                )
            if loc_inc:
                parts.append(
                    f"{len(loc_inc)} location inconsistency/ies detected."
                )
            if vague_inc:
                parts.append(
                    f"Subject became significantly vaguer at "
                    f"Turn(s): "
                    f"{[i.turn_b+1 for i in vague_inc]}."
                )
        else:
            parts.append("No timeline inconsistencies detected.")

        if vagueness > 0.6:
            parts.append(
                f"High vagueness score ({vagueness:.2f}) — "
                f"subject consistently avoided specific "
                f"time and location details."
            )

        return " ".join(parts)