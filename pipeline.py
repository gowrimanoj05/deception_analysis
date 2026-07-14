# pipeline.py

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import numpy as np
from datetime import datetime

from input.transcript_parser import TranscriptParser
from features.nlp_features import (
    LinguisticFeatureExtractor, RoBERTaExtractor, TopicDriftDetector
)
from core.behavioral_features import BehavioralFeatureExtractor
from core.conversation_memory import ConversationMemory
from core.contradiction_detector import ContradictionDetector
from core.timeline_analyzer import TimelineAnalyzer
from core.temporal_tracker import TemporalSignalTracker, build_turn_signals
from core.explainability import ExplainabilityEngine, risk_label


class DeceptionAnalysisPipeline:
    """
    End-to-end pipeline for transcript-based deception analysis.
    Now includes: contradiction detection, timeline analysis,
    evidence pressure, conversation memory, improved scoring.
    """

    def __init__(self, spike_threshold: float = 0.15,
                 interviewer_label: str = None,
                 subject_label: str = None):
        print("Initializing pipeline...")
        self.parser = TranscriptParser(
            interviewer_label=interviewer_label,
            subject_label=subject_label
        )
        self.ling_extractor = LinguisticFeatureExtractor()
        self.roberta         = RoBERTaExtractor()
        self.drift           = TopicDriftDetector(
            roberta_extractor=self.roberta
        )
        self.behavior        = BehavioralFeatureExtractor(
            drift_detector=self.drift
        )
        self.tracker         = TemporalSignalTracker(
            spike_threshold=spike_threshold
        )
        self.explainer       = ExplainabilityEngine()
        print("Pipeline ready.\n")

    def analyze(self, transcript_path: str) -> dict:
        """Full analysis from transcript to report dict."""

        # 1. parse
        print(f"Parsing: {transcript_path}")
        transcript = self.parser.parse_file(transcript_path)
        print(f"  {transcript.total_turns} turns | "
              f"format: {transcript.format_detected}\n")

        # 2. linguistic features
        print("Extracting linguistic features...")
        ling_features = [
            self.ling_extractor.extract(t.response)
            for t in transcript.turns
        ]

        # 3. behavioral features + conversation memory
        print("Extracting behavioral features...")
        memory   = ConversationMemory()
        beh_list = []
        for turn in transcript.turns:
            beh = self.behavior.extract(turn)
            beh_list.append(beh)
            memory.update(turn, risk_score=0.3)  # placeholder

        # 4. contradiction detection
        print("Detecting contradictions...")
        c_detector   = ContradictionDetector(memory)
        placeholder_risks = [0.3] * len(transcript.turns)
        c_analysis   = c_detector.analyze(
            transcript.turns, placeholder_risks
        )
        print(f"  Found {len(c_analysis.contradictions)} "
              f"contradiction(s)")

        # 5. timeline analysis
        print("Analyzing timeline...")
        t_analyzer  = TimelineAnalyzer()
        t_analysis  = t_analyzer.analyze(transcript.turns)
        print(f"  {len(t_analysis.inconsistencies)} "
              f"inconsistency/ies | "
              f"vagueness={t_analysis.vagueness_score:.2f}")

        # 6. build turn signals with boosted scoring
        print("Computing deception risk scores...")
        turn_signals = build_turn_signals(
            transcript.turns,
            ling_features,
            beh_list,
            contradiction_analysis=c_analysis,
            timeline_analysis=t_analysis
        )

        # 7. update memory with real risk scores
        real_risks = [ts.deception_risk for ts in turn_signals]
        memory2    = ConversationMemory()
        for turn, risk in zip(transcript.turns, real_risks):
            memory2.update(turn, risk)

        # 8. re-run contradiction with real risks
        c_detector2 = ContradictionDetector(memory2)
        c_analysis2 = c_detector2.analyze(
            transcript.turns, real_risks
        )

        # 9. temporal analysis
        print("Running temporal analysis...")
        temporal = self.tracker.analyze(turn_signals)

        # 10. explainability
        print("Generating explanations...")
        explanation = self.explainer.explain_conversation(
            transcript_turns=transcript.turns,
            ling_features_list=ling_features,
            behavioral_features_list=beh_list,
            temporal_analysis=temporal
        )

        # 11. build final report
        print("Assembling report...")
        report = self._build_report(
            transcript, temporal, explanation,
            c_analysis2, t_analysis
        )
        print("Done.\n")
        return report

    def print_report(self, report: dict):
        """Print formatted report to console."""
        print("\n" + "=" * 70)
        print("  DECEPTION ANALYSIS REPORT")
        print("=" * 70)
        meta = report['metadata']
        print(f"  Format    : {meta.get('format_detected', 'unknown')}")
        print(f"  Turns     : {meta['total_turns']}")
        print(f"  Generated : {meta['generated_at']}")
        print()
        print(f"  OVERALL RISK: {report['overall_risk']:.3f} "
              f"[{report['risk_level']}]")
        print()

        print("  KEY FINDINGS:")
        print("  " + "-" * 60)
        for f in report['key_findings']:
            print(f"    • {f}")

        print()
        print("  CONTRADICTIONS:")
        print("  " + "-" * 60)
        c_data = report.get('contradiction_analysis', {})
        print(f"    {c_data.get('summary', 'None detected')}")
        for c in c_data.get('contradictions', [])[:5]:
            print(f"    [{c['type']}] Turns {c['turn_a']+1} vs "
                  f"{c['turn_b']+1}: {c['explanation']}")

        print()
        print("  TIMELINE:")
        print("  " + "-" * 60)
        t_data = report.get('timeline_analysis', {})
        print(f"    {t_data.get('summary', 'No issues detected')}")

        print()
        print("  SIGNAL TIMELINE:")
        print("  " + "-" * 60)
        print(f"  {'Turn':<6} {'Type':<13} {'Risk':>6} "
              f"{'Level':<10} {'Boosted'}")
        for t in report['timeline']:
            boosted = " ▲" if t.get('contradiction_boost', 0) > 0 \
                else "  "
            print(f"  {t['turn']:<6}"
                  f"{t['question_type']:<13}"
                  f"{t['deception_risk']:>6.3f}"
                  f" {t['risk_level']:<10}"
                  f"{boosted}")

        print()
        print("  SUMMARY:")
        print("  " + "-" * 60)
        summary = report['narrative_summary']
        words = summary.split()
        line = "    "
        for word in words:
            if len(line) + len(word) > 70:
                print(line)
                line = "    " + word + " "
            else:
                line += word + " "
        if line.strip():
            print(line)
        print("=" * 70)

    def save_report(self, report: dict, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved: {output_path}")

    def _build_report(self, transcript, temporal,
                       explanation, c_analysis, t_analysis) -> dict:
        """Assemble final report with all new sections."""

        # base timeline from explainability
        timeline = []
        for exp in explanation.turn_explanations:
            timeline.append({
                "turn"             : exp.turn_index + 1,
                "question_type"    : exp.question_type,
                "question"         : exp.question,
                "response_preview" : exp.response[:80] + "...",
                "deception_risk"   : round(exp.deception_risk, 3),
                "risk_level"       : exp.risk_level,
                "top_flags"        : exp.behavioral_flags[:3],
                "narrative"        : exp.narrative,
                "top_signals"      : exp.top_signals,
                "contradiction_boost": 0.0   # filled below
            })

        # mark turns with contradiction boosts
        for c in c_analysis.contradictions:
            tb = c.turn_b
            if tb < len(timeline):
                timeline[tb]["contradiction_boost"] = round(
                    c.severity * 0.20, 3
                )

        # contradiction section
        contradiction_data = {
            "summary": c_analysis.contradiction_summary,
            "total": len(c_analysis.contradictions),
            "risk_boost": c_analysis.contradiction_risk_boost,
            "most_contradicted_topic": c_analysis.most_contradicted_topic,
            "contradictions": [
                {
                    "type"       : c.contradiction_type,
                    "turn_a"     : c.turn_a,
                    "turn_b"     : c.turn_b,
                    "topic"      : c.topic,
                    "severity"   : c.severity,
                    "explanation": c.explanation,
                    "statement_a": c.statement_a[:80],
                    "statement_b": c.statement_b[:80]
                }
                for c in c_analysis.contradictions
            ],
            "evidence_pressure": [
                {
                    "turn"           : e.evidence_turn + 1,
                    "evidence_type"  : e.evidence_type,
                    "pre_risk"       : e.pre_risk,
                    "post_risk"      : e.post_risk,
                    "behavior_change": e.behavior_change,
                    "flagged"        : e.flagged
                }
                for e in c_analysis.evidence_pressure_events
            ]
        }

        # timeline section
        timeline_data = {
            "summary"          : t_analysis.timeline_summary,
            "vagueness_score"  : t_analysis.vagueness_score,
            "risk_boost"       : t_analysis.timeline_risk_boost,
            "has_clear_timeline": t_analysis.has_clear_timeline,
            "events": [
                {
                    "turn"      : e.turn_index + 1,
                    "time"      : e.time_reference,
                    "location"  : e.location,
                    "action"    : e.action,
                    "description": e.event_description[:100]
                }
                for e in t_analysis.events
            ],
            "inconsistencies": [
                {
                    "turns"  : [i.turn_a + 1, i.turn_b + 1],
                    "type"   : i.inconsistency_type,
                    "severity": i.severity,
                    "explanation": i.explanation
                }
                for i in t_analysis.inconsistencies
            ]
        }

        # most suspicious segments
        suspicious = sorted(
            timeline,
            key=lambda x: x['deception_risk'],
            reverse=True
        )[:3]

        return {
            "metadata": {
                "transcript_file" : os.path.basename(
                    transcript.raw_text[:30]
                ),
                "generated_at"    : datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "total_turns"     : transcript.total_turns,
                "total_words"     : transcript.total_words,
                "format_detected" : transcript.format_detected,
                "model"           : "RoBERTa-base + Lexicon + "
                                    "Behavioral + Contradiction + "
                                    "Timeline"
            },
            "overall_risk"           : round(temporal.overall_risk, 3),
            "risk_level"             : risk_label(temporal.overall_risk),
            "key_findings"           : explanation.key_findings,
            "question_type_analysis" : explanation.question_type_analysis,
            "behavioral_flags"       : explanation.behavioral_flags,
            "narrative_summary"      : explanation.narrative_summary,
            "timeline"               : timeline,
            "signal_trends"          : {
                sig: trend.value
                for sig, trend in temporal.trends.items()
            },
            "spike_turns"            : {
                sig: [t + 1 for t in turns]
                for sig, turns in temporal.spikes.items()
                if turns
            },
            "contradiction_analysis" : contradiction_data,
            "timeline_analysis"      : timeline_data,
            "most_suspicious_segments": [
                {
                    "turn"       : s['turn'],
                    "risk"       : s['deception_risk'],
                    "level"      : s['risk_level'],
                    "question"   : s['question'],
                    "top_flags"  : s['top_flags']
                }
                for s in suspicious
            ]
        }