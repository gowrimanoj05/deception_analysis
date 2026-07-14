# utils/report_generator.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from datetime import datetime


def generate_readable_report(report: dict,
                              output_path: str = "outputs/analysis_report.txt"):
    """
    Generates a clean, human-readable report for non-technical readers
    like psychologists, investigators, or HR professionals.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    lines = []

    def add(text=""):
        lines.append(text)

    def divider(char="═", width=70):
        lines.append(char * width)

    def section(title):
        add()
        divider("─")
        add(f"  {title}")
        divider("─")

    # ── Cover ─────────────────────────────────────────────────
    divider("═")
    add("  BEHAVIORAL DECEPTION ANALYSIS REPORT")
    add("  Multimodal Behavioral Signal Analysis System")
    divider("═")
    add(f"  Date Generated : {report['metadata']['generated_at']}")
    add(f"  Total Turns    : {report['metadata']['total_turns']}")
    add(f"  Total Words    : {report['metadata']['total_words']}")
    add(f"  Analysis Model : {report['metadata']['model']}")
    divider("═")

    # ── Overall Assessment ────────────────────────────────────
    section("OVERALL RISK ASSESSMENT")
    risk  = report['overall_risk']
    level = report['risk_level']

    risk_descriptions = {
        "MINIMAL"  : "No significant behavioral signals detected. "
                     "Responses appear consistent and direct.",
        "LOW"      : "Minor behavioral signals present. "
                     "Some inconsistencies noted but not conclusive.",
        "MODERATE" : "Multiple behavioral signals detected across "
                     "independent channels. Responses show patterns "
                     "consistent with stress, evasion, or strategic "
                     "message management. Further investigation recommended.",
        "HIGH"     : "Strong and consistent behavioral signals detected. "
                     "Significant evasion, manipulation, and linguistic "
                     "deception indicators present. Immediate further "
                     "investigation strongly recommended."
    }

    add()
    add(f"  Risk Score  :  {risk:.2f} / 1.00")
    add(f"  Risk Level  :  {level}")
    add()
    add(f"  Assessment  :  {risk_descriptions.get(level, '')}")
    add()

    # visual risk bar
    filled = int(risk * 30)
    bar = "█" * filled + "░" * (30 - filled)
    add(f"  Risk Meter  :  [{bar}]  {int(risk * 100)}%")

    # ── What This Means ───────────────────────────────────────
    section("WHAT THIS MEANS")
    add()
    add("  This system analyzes written interview transcripts for")
    add("  behavioral signals linked to deception, cognitive load,")
    add("  and strategic manipulation — based on four established")
    add("  behavioral science theories:")
    add()
    add("  • Cognitive Load Theory — lying creates mental overload,")
    add("    detectable through language simplification and hedging")
    add("  • Leakage Theory — deception leaks through involuntary")
    add("    behavioral cues in language and response patterns")
    add("  • Linguistic Deception Indicators — research-backed word")
    add("    usage patterns that differ between truthful and deceptive")
    add("    statements (Vrij 2008, Newman et al. 2003)")
    add("  • Strategic Manipulation Signals — evasion, deflection,")
    add("    and over-explanation as conscious avoidance strategies")
    add()
    add("  IMPORTANT: This report is a decision-support tool, not a")
    add("  definitive lie detector. All findings should be considered")
    add("  alongside other evidence and professional judgment.")

    # ── Key Findings ──────────────────────────────────────────
    section("KEY FINDINGS")
    add()
    for i, finding in enumerate(report['key_findings'], 1):
        # wrap long findings
        words = finding.split()
        line = f"  {i}. "
        for word in words:
            if len(line) + len(word) > 68:
                add(line)
                line = "     " + word + " "
            else:
                line += word + " "
        if line.strip():
            add(line)
        add()

    # ── Question Type Analysis ────────────────────────────────
    section("HOW SUBJECT RESPONDED TO DIFFERENT QUESTION TYPES")
    add()
    add(f"  {'Question Type':<18} {'Avg Risk':>9} {'Level':<12} "
        f"{'Turns':>6}  Interpretation")
    add(f"  {'─'*18} {'─'*9} {'─'*12} {'─'*6}  {'─'*20}")

    interpretations = {
        "financial"  : "High financial question stress",
        "accusatory" : "Defensive under direct accusation",
        "relational" : "Uncomfortable with relationship questions",
        "identity"   : "Evasive about personal involvement",
        "temporal"   : "Inconsistency around timing",
        "closing"    : "Strategic summary behavior",
        "general"    : "Baseline response pattern"
    }

    for qtype, info in report['question_type_analysis'].items():
        interp = interpretations.get(qtype, "")
        add(f"  {qtype:<18} {info['avg_risk']:>9.3f} "
            f"{info['risk_level']:<12} "
            f"{info['turn_count']:>6}  {interp}")
    add()

    # ── Turn by Turn Analysis ─────────────────────────────────
    section("TURN-BY-TURN BEHAVIORAL ANALYSIS")

    for t in report['timeline']:
        add()
        risk_bar = "█" * int(t['deception_risk'] * 20)
        add(f"  ┌─ TURN {t['turn']} ─── "
            f"{t['question_type'].upper()} QUESTION "
            f"─── {t['risk_level']} RISK ({t['deception_risk']:.2f}) "
            f"{risk_bar}")

        # question
        add(f"  │")
        add(f"  │  Question:")
        _wrap_text(lines, t['question'], prefix="  │    ")

        # response preview
        add(f"  │")
        add(f"  │  Response (preview):")
        _wrap_text(lines, t['response_preview'], prefix="  │    ")

        # narrative
        add(f"  │")
        add(f"  │  Analysis:")
        _wrap_text(lines, t['narrative'], prefix="  │    ")

        # top signals
        add(f"  │")
        add(f"  │  Signals detected:")
        for sig in t['top_signals']:
            bar = "▮" * int(sig['value'] * 10) + "▯" * (10 - int(sig['value'] * 10))
            add(f"  │    {sig['signal']:<20} "
                f"[{bar}] {sig['value']:.2f} {sig['label']}")

        # flags
        if t['top_flags']:
            add(f"  │")
            add(f"  │  Behavioral flags:")
            for flag in t['top_flags']:
                add(f"  │    ⚑  {flag}")

        add(f"  └{'─' * 62}")

    # ── Behavioral Flags Summary ──────────────────────────────
    section("ALL BEHAVIORAL FLAGS DETECTED")
    add()
    add("  These are specific behavioral signals that crossed")
    add("  significance thresholds during the conversation:")
    add()

    flag_explanations = {
        "topic drift from question"              : "Response content drifted away from what was asked",
        "evasive response pattern"               : "Subject avoided directly addressing the question",
        "manipulation / over-explanation"        : "Excessive justification or deflection detected",
        "direct question received no direct answer": "Yes/no question was not answered directly",
        "high negation usage (over-denial pattern)": "Unusually high frequency of denial language",
        "deflection phrases detected"            : "Subject used phrases to redirect the conversation",
        "excessive hedging language"             : "Non-committal language suggests uncertainty or avoidance",
        "over-justification present"             : "Subject justified actions nobody asked about",
    }

    for flag in report['behavioral_flags']:
        # find matching explanation
        explanation = ""
        for key, val in flag_explanations.items():
            if key in flag:
                explanation = val
                break
        if explanation:
            add(f"  ⚑  {flag}")
            add(f"     → {explanation}")
        else:
            add(f"  ⚑  {flag}")
        add()

    # ── Signal Trends ─────────────────────────────────────────
    section("SIGNAL TRENDS ACROSS CONVERSATION")
    add()
    add("  How did behavioral signals change as the interview progressed?")
    add()

    trend_explanations = {
        "escalating" : "Signals INCREASED — behavior worsened under questioning",
        "declining"  : "Signals DECREASED — subject became more comfortable",
        "stable"     : "Signals remained CONSISTENT throughout",
        "volatile"   : "Signals were UNPREDICTABLE — spiked at specific questions"
    }

    for sig, trend in report['signal_trends'].items():
        readable_sig = sig.replace("_", " ").title()
        explanation  = trend_explanations.get(trend, trend)
        trend_icon   = {
            "escalating": "↑",
            "declining" : "↓",
            "stable"    : "→",
            "volatile"  : "↕"
        }.get(trend, "?")
        add(f"  {trend_icon}  {readable_sig:<25} {explanation}")

    add()

    # ── Spike Events ──────────────────────────────────────────
    if report.get('spike_turns'):
        section("SIGNIFICANT SPIKE EVENTS")
        add()
        add("  Turns where signals jumped significantly above")
        add("  the subject's own baseline (early interview behavior):")
        add()
        for sig, turns in report['spike_turns'].items():
            readable = sig.replace("_", " ").title()
            turn_str = ", ".join(f"Turn {t}" for t in turns)
            add(f"  • {readable:<28} spiked at: {turn_str}")

    # ── Recommendations ───────────────────────────────────────
    section("RECOMMENDATIONS FOR FOLLOW-UP")
    add()

    risk_score = report['overall_risk']

    if risk_score >= 0.65:
        add("  ■  PRIORITY INVESTIGATION RECOMMENDED")
        add()
        add("  Based on the behavioral signals detected, the following")
        add("  areas warrant immediate further investigation:")
    elif risk_score >= 0.35:
        add("  ■  FURTHER QUESTIONING RECOMMENDED")
        add()
        add("  The behavioral patterns detected suggest the following")
        add("  areas should be explored in follow-up interviews:")
    else:
        add("  ■  MONITORING RECOMMENDED")
        add()
        add("  While signals are not conclusive, the following areas")
        add("  showed minor inconsistencies worth noting:")

    add()

    # generate specific recommendations based on spike turns
    spike_turns = report.get('spike_turns', {})

    if 'manipulation_score' in spike_turns:
        turns = spike_turns['manipulation_score']
        add(f"  1. Re-examine responses at Turns "
            f"{', '.join(str(t) for t in turns)} —")
        add(f"     over-explanation detected, suggesting possible")
        add(f"     scripted or rehearsed narrative.")
        add()

    if 'evasion_score' in spike_turns:
        turns = spike_turns['evasion_score']
        add(f"  2. Follow up on unanswered questions at Turns "
            f"{', '.join(str(t) for t in turns)} —")
        add(f"     direct yes/no questions received indirect responses.")
        add()

    if 'drift_score' in spike_turns:
        turns = spike_turns['drift_score'][:3]
        add(f"  3. Probe topic changes at Turns "
            f"{', '.join(str(t) for t in turns)} —")
        add(f"     subject's responses diverged significantly from")
        add(f"     the question content asked.")
        add()

    # highest risk question type
    q_analysis = report.get('question_type_analysis', {})
    if q_analysis:
        top_type = list(q_analysis.keys())[0]
        if q_analysis[top_type]['avg_risk'] >= 0.35:
            add(f"  4. Focus additional questioning on "
                f"{top_type.upper()} topics —")
            add(f"     these produced the highest average behavioral")
            add(f"     stress response in this interview.")
            add()

    # ── Footer ────────────────────────────────────────────────
    add()
    divider("═")
    add("  DISCLAIMER")
    divider("─")
    add("  This analysis is generated by an automated behavioral")
    add("  signal detection system and should be used as a")
    add("  supplementary tool only. It does not constitute legal")
    add("  evidence, psychological diagnosis, or a definitive")
    add("  determination of truthfulness or deception.")
    add("  All findings must be interpreted by qualified")
    add("  professionals in the appropriate context.")
    add()
    add("  System: Multimodal Behavioral Deception Analysis v1.0")
    add(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    divider("═")

    # write to file
    content = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Readable report saved to: {output_path}")
    return content


def _wrap_text(lines: list, text: str, prefix: str = "  ",
               width: int = 68):
    """Helper to wrap long text with a prefix."""
    words = text.split()
    line  = prefix
    for word in words:
        if len(line) + len(word) + 1 > width:
            lines.append(line.rstrip())
            line = prefix + word + " "
        else:
            line += word + " "
    if line.strip():
        lines.append(line.rstrip())