# core/explainability.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from core.temporal_tracker import TurnSignals, TemporalAnalysis


# ── Thresholds for flag generation ───────────────────────────
THRESHOLDS = {
    "deception_score"    : 0.35,
    "cognitive_load"     : 0.50,
    "drift_score"        : 0.45,
    "evasion_score"      : 0.40,
    "manipulation_score" : 0.35,
    "deception_risk"     : 0.35
}

# ── Human readable descriptions for each signal ───────────────
SIGNAL_DESCRIPTIONS = {
    "deception_score"    : "linguistic deception indicators",
    "cognitive_load"     : "cognitive load (mental overload)",
    "drift_score"        : "topic drift from question",
    "evasion_score"      : "evasive response pattern",
    "manipulation_score" : "manipulation / over-explanation",
    "deception_risk"     : "overall deception risk"
}

# ── Risk level labels ─────────────────────────────────────────
def risk_label(score: float) -> str:
    if score >= 0.65:
        return "HIGH"
    elif score >= 0.35:
        return "MODERATE"
    elif score >= 0.20:
        return "LOW"
    else:
        return "MINIMAL"


@dataclass
class TurnExplanation:
    """Human-readable explanation for one conversation turn."""
    turn_index: int
    question: str
    response: str
    question_type: str
    deception_risk: float
    risk_level: str
    behavioral_flags: List[str]
    narrative: str
    top_signals: List[Dict]    # [{"signal": ..., "value": ..., "label": ...}]


@dataclass
class ConversationExplanation:
    """Full explanation for the entire conversation."""
    overall_risk: float
    risk_level: str
    turn_explanations: List[TurnExplanation]
    behavioral_flags: List[str]      # unique flags across all turns
    key_findings: List[str]          # most important discoveries
    narrative_summary: str
    question_type_analysis: Dict     # which question types caused spikes


class ExplainabilityEngine:
    """
    Converts raw scores into human-readable explanations.

    Novel Component 3 of your project:
    - Per-turn behavioral flags
    - Natural language narrative per turn
    - Conversation-level summary
    - Question-type trigger analysis
    """

    def explain_conversation(self,
                              transcript_turns,
                              ling_features_list,
                              behavioral_features_list,
                              temporal_analysis: TemporalAnalysis
                              ) -> ConversationExplanation:
        """
        Generate full explanation for a conversation.
        """
        turn_explanations = []

        for i, ts in enumerate(temporal_analysis.turn_signals):
            turn = transcript_turns[i]
            ling = ling_features_list[i]
            beh  = behavioral_features_list[i]

            explanation = self._explain_turn(
                turn=turn,
                ts=ts,
                ling=ling,
                beh=beh,
                baseline=temporal_analysis.baseline
            )
            turn_explanations.append(explanation)

        # aggregate across conversation
        all_flags    = self._aggregate_flags(turn_explanations)
        key_findings = self._extract_key_findings(
            turn_explanations, temporal_analysis
        )
        q_type_analysis = self._question_type_analysis(
            turn_explanations, temporal_analysis
        )
        narrative = self._build_summary_narrative(
            temporal_analysis, key_findings, q_type_analysis
        )

        return ConversationExplanation(
            overall_risk=temporal_analysis.overall_risk,
            risk_level=risk_label(temporal_analysis.overall_risk),
            turn_explanations=turn_explanations,
            behavioral_flags=all_flags,
            key_findings=key_findings,
            narrative_summary=narrative,
            question_type_analysis=q_type_analysis
        )

    # ── private helpers ───────────────────────────────────────

    def _explain_turn(self, turn, ts: TurnSignals,
                       ling, beh, baseline: Dict) -> TurnExplanation:
        """Generate explanation for one turn."""

        # which signals are elevated above threshold?
        flags = self._generate_flags(ts, ling, beh, baseline)

        # top 3 signals driving the score
        top_signals = self._top_signals(ts)

        # natural language narrative
        narrative = self._build_turn_narrative(
            turn, ts, flags, beh
        )

        return TurnExplanation(
            turn_index=ts.turn_index,
            question=turn.question,
            response=turn.response,
            question_type=ts.question_type,
            deception_risk=ts.deception_risk,
            risk_level=risk_label(ts.deception_risk),
            behavioral_flags=flags,
            narrative=narrative,
            top_signals=top_signals
        )

    def _generate_flags(self, ts: TurnSignals,
                         ling, beh, baseline: Dict) -> List[str]:
        """Generate human-readable behavioral flags for one turn."""
        flags = []

        # check each signal against threshold
        signal_map = {
            "deception_score"    : ts.deception_score,
            "cognitive_load"     : ts.cognitive_load,
            "drift_score"        : ts.drift_score,
            "evasion_score"      : ts.evasion_score,
            "manipulation_score" : ts.manipulation_score
        }

        for sig, val in signal_map.items():
            if val >= THRESHOLDS[sig]:
                flags.append(SIGNAL_DESCRIPTIONS[sig])

        # specific behavioral flags from linguistic features
        if ling.self_reference_rate < 0.03:
            flags.append("very low self-references (psychological distancing)")

        if ling.negation_rate > 0.10:
            flags.append("high negation usage (over-denial pattern)")

        if ling.hedging_rate > 0.08:
            flags.append("excessive hedging language")

        if ling.deflection_count > 0:
            flags.append(f"deflection phrases detected ({ling.deflection_count})")

        if ling.justification_rate > 0.08:
            flags.append("over-justification present")

        # answer avoidance
        if not beh.answer_given:
            flags.append("direct question received no direct answer")

        # spike from baseline
        for sig, val in signal_map.items():
            deviation = val - baseline.get(sig, 0)
            if deviation > 0.25:
                readable = sig.replace("_", " ")
                flags.append(
                    f"{readable} significantly above baseline "
                    f"(+{deviation:.2f})"
                )

        # deduplicate
        return list(dict.fromkeys(flags))

    def _top_signals(self, ts: TurnSignals) -> List[Dict]:
        """Return top 3 signals by value for this turn."""
        signals = [
            {"signal": "deception score",    "value": ts.deception_score},
            {"signal": "cognitive load",     "value": ts.cognitive_load},
            {"signal": "topic drift",        "value": ts.drift_score},
            {"signal": "evasion",            "value": ts.evasion_score},
            {"signal": "manipulation",       "value": ts.manipulation_score},
        ]
        signals.sort(key=lambda x: x["value"], reverse=True)
        for s in signals:
            s["label"] = risk_label(s["value"])
        return signals[:3]

    def _build_turn_narrative(self, turn, ts: TurnSignals,
                               flags: List[str], beh) -> str:
        """Build a natural language explanation for one turn."""
        parts = []

        # opening: risk level
        parts.append(
            f"Turn {ts.turn_index + 1} shows {risk_label(ts.deception_risk)} "
            f"deception risk (score: {ts.deception_risk:.2f}) "
            f"on a {ts.question_type} question."
        )

        # what specifically was detected
        if not flags:
            parts.append("No significant behavioral signals detected.")
        else:
            parts.append(f"Signals detected: {'; '.join(flags[:3])}.")

        # directness
        if not beh.answer_given:
            parts.append(
                "Subject did not provide a direct answer to a "
                "yes/no question — a strong evasion indicator."
            )

        # manipulation context
        if ts.manipulation_score > 0.40:
            parts.append(
                "Response showed over-explanation or deflection, "
                "suggesting strategic message management."
            )

        return " ".join(parts)

    def _aggregate_flags(self,
                          explanations: List[TurnExplanation]) -> List[str]:
        """Collect all unique flags across the conversation."""
        all_flags = []
        for exp in explanations:
            all_flags.extend(exp.behavioral_flags)
        # deduplicate while preserving order
        return list(dict.fromkeys(all_flags))

    def _extract_key_findings(self,
                               explanations: List[TurnExplanation],
                               analysis: TemporalAnalysis) -> List[str]:
        """
        Extract the most important findings from the full conversation.
        These are the bullet points that go in the final report.
        """
        findings = []

        # highest risk turn
        highest = max(explanations, key=lambda e: e.deception_risk)
        findings.append(
            f"Highest risk turn: Turn {highest.turn_index + 1} "
            f"({highest.question_type} question, "
            f"risk={highest.deception_risk:.2f})"
        )

        # escalation finding
        escalating = [
            sig for sig, trend in analysis.trends.items()
            if trend.value == "escalating"
        ]
        if escalating:
            sigs = ", ".join(s.replace("_", " ") for s in escalating)
            findings.append(f"Escalating signals across conversation: {sigs}")

        # unanswered questions
        unanswered = [
            e for e in explanations if not any(
                "no direct answer" in f for f in e.behavioral_flags
            ) is False
        ]
        no_answer_turns = [
            e.turn_index + 1 for e in explanations
            if "direct question received no direct answer" in e.behavioral_flags
        ]
        if no_answer_turns:
            findings.append(
                f"Direct questions avoided at turns: {no_answer_turns}"
            )

        # manipulation spike
        manip_spikes = analysis.spikes.get("manipulation_score", [])
        if manip_spikes:
            findings.append(
                f"Manipulation spikes at turns: "
                f"{[t+1 for t in manip_spikes]}"
            )

        # overall trajectory
        findings.append(f"Trajectory: {analysis.trajectory}")

        return findings

    def _question_type_analysis(self,
                                 explanations: List[TurnExplanation],
                                 analysis: TemporalAnalysis) -> Dict:
        """
        Which question types triggered the highest behavioral response?
        """
        from collections import defaultdict
        type_risks = defaultdict(list)

        for exp in explanations:
            type_risks[exp.question_type].append(exp.deception_risk)

        result = {}
        for qtype, risks in type_risks.items():
            avg_risk = float(np.mean(risks))
            result[qtype] = {
                "avg_risk"   : round(avg_risk, 3),
                "risk_level" : risk_label(avg_risk),
                "turn_count" : len(risks)
            }

        # sort by avg risk descending
        return dict(
            sorted(result.items(),
                   key=lambda x: x[1]["avg_risk"],
                   reverse=True)
        )

    def _build_summary_narrative(self, analysis: TemporalAnalysis,
                              findings: List[str],
                              q_type_analysis: Dict) -> str:
        risk  = analysis.overall_risk
        level = risk_label(risk)

        narrative = (
            f"Overall deception risk assessed as {level} "
            f"(score: {risk:.2f}). "
        )
        narrative += analysis.trajectory + " "

        # only consider question types with more than 1 turn
        multi_turn_types = {
            k: v for k, v in q_type_analysis.items()
            if v["turn_count"] > 1
        }
        if multi_turn_types:
            top_type = list(multi_turn_types.keys())[0]
            top_risk = multi_turn_types[top_type]["avg_risk"]
            narrative += (
                f"Subject showed strongest sustained behavioral response "
                f"to {top_type} questions "
                f"(avg risk across {multi_turn_types[top_type]['turn_count']} turns: "
                f"{top_risk:.2f}). "
            )

        if risk >= 0.35:
            narrative += (
                "Multiple corroborating signals detected across "
                "independent channels. Findings warrant further investigation."
            )
        else:
            narrative += (
                "Signals are present but not conclusive. "
                "Consider additional questioning on flagged topics."
            )
        return narrative