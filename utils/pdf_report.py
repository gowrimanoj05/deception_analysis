# utils/pdf_report.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table,
    TableStyle, HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY


# ── Color palette ─────────────────────────────────────────────
DARK_BG     = colors.HexColor("#1E1E2E")
RED         = colors.HexColor("#E24B4A")
AMBER       = colors.HexColor("#EF9F27")
BLUE        = colors.HexColor("#378ADD")
PURPLE      = colors.HexColor("#534AB7")
GREEN       = colors.HexColor("#3B6D11")
LIGHT_GRAY  = colors.HexColor("#F5F4F0")
MID_GRAY    = colors.HexColor("#888780")
DARK_GRAY   = colors.HexColor("#2C2C2A")
WHITE       = colors.white
BLACK       = colors.black

RISK_COLORS = {
    "MINIMAL"  : colors.HexColor("#3B6D11"),
    "LOW"      : colors.HexColor("#378ADD"),
    "MODERATE" : colors.HexColor("#EF9F27"),
    "HIGH"     : colors.HexColor("#E24B4A")
}

QTYPE_COLORS = {
    "financial"  : colors.HexColor("#E24B4A"),
    "accusatory" : colors.HexColor("#C0392B"),
    "relational" : colors.HexColor("#EF9F27"),
    "identity"   : colors.HexColor("#378ADD"),
    "temporal"   : colors.HexColor("#3B6D11"),
    "closing"    : colors.HexColor("#534AB7"),
    "general"    : colors.HexColor("#888780")
}


def generate_pdf_report(report: dict,
                         output_path: str = "outputs/analysis_report.pdf"):
    """
    Generates a professional PDF report readable by
    psychologists, investigators, and HR professionals.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=20*mm,
        rightMargin=20*mm,
        topMargin=20*mm,
        bottomMargin=20*mm
    )

    styles = _build_styles()
    story  = []

    # ── Cover section ─────────────────────────────────────────
    _add_cover(story, styles, report)

    # ── Overall assessment ────────────────────────────────────
    _add_overall_assessment(story, styles, report)

    # ── Key findings ──────────────────────────────────────────
    _add_key_findings(story, styles, report)

    # ── Question type analysis ────────────────────────────────
    _add_question_analysis(story, styles, report)

    # ── Signal trends ─────────────────────────────────────────
    _add_signal_trends(story, styles, report)

    _add_contradiction_analysis(story, styles, report)
    _add_timeline_analysis(story, styles, report)
    _add_most_suspicious(story, styles, report)


    # ── Turn by turn (new page) ───────────────────────────────
    story.append(PageBreak())
    _add_turn_analysis(story, styles, report)

    # ── Behavioral flags ──────────────────────────────────────
    story.append(PageBreak())
    _add_behavioral_flags(story, styles, report)

    # ── Recommendations ───────────────────────────────────────
    _add_recommendations(story, styles, report)

    # ── Disclaimer ────────────────────────────────────────────
    _add_disclaimer(story, styles, report)

    doc.build(story)
    print(f"PDF report saved to: {output_path}")
    return output_path


# ── Section builders ──────────────────────────────────────────

def _add_cover(story, styles, report):
    """Header / cover block."""
    # title block
    story.append(Paragraph(
        "BEHAVIORAL DECEPTION ANALYSIS REPORT",
        styles["cover_title"]
    ))
    story.append(Paragraph(
        "Multimodal Behavioral Signal Analysis System",
        styles["cover_subtitle"]
    ))
    story.append(Spacer(1, 4*mm))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=RED, spaceAfter=4*mm))

    # metadata table
    meta = report['metadata']
    data = [
        ["Date Generated", meta['generated_at']],
        ["Total Turns",    str(meta['total_turns'])],
        ["Total Words",    str(meta['total_words'])],
        ["Analysis Model", meta['model']],
    ]
    t = Table(data, colWidths=[50*mm, 120*mm])
    t.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",    (0, 0), (-1, -1), 9),
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",   (0, 0), (0, -1), DARK_GRAY),
        ("TEXTCOLOR",   (1, 0), (1, -1), MID_GRAY),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("TOPPADDING",  (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 6*mm))


def _add_overall_assessment(story, styles, report):
    """Overall risk section with visual meter."""
    story.append(Paragraph("OVERALL RISK ASSESSMENT", styles["section_title"]))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    risk  = report['overall_risk']
    level = report['risk_level']
    color = RISK_COLORS.get(level, AMBER)

    # risk score + label side by side
    risk_data = [[
        Paragraph(f"<b>{risk:.2f}</b> / 1.00", styles["risk_score"]),
        Paragraph(f"<b>{level}</b>",
                  ParagraphStyle("rl", parent=styles["risk_score"],
                                 textColor=color, fontSize=22)),
    ]]
    rt = Table(risk_data, colWidths=[80*mm, 90*mm])
    rt.setStyle(TableStyle([
        ("ALIGN",  (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(rt)
    story.append(Spacer(1, 3*mm))

    # risk meter bar
    filled  = int(risk * 40)
    empty   = 40 - filled
    bar_str = "█" * filled + "░" * empty
    story.append(Paragraph(
        f"<font name='Courier'>{bar_str}</font>  {int(risk*100)}%",
        styles["meter"]
    ))
    story.append(Spacer(1, 3*mm))

    # assessment text
    descriptions = {
        "MINIMAL"  : "No significant behavioral signals detected. "
                     "Responses appear consistent and direct.",
        "LOW"      : "Minor behavioral signals present. "
                     "Some inconsistencies noted but not conclusive.",
        "MODERATE" : "Multiple behavioral signals detected across independent "
                     "channels. Responses show patterns consistent with stress, "
                     "evasion, or strategic message management. "
                     "Further investigation is recommended.",
        "HIGH"     : "Strong and consistent behavioral signals detected. "
                     "Significant evasion, manipulation, and linguistic "
                     "deception indicators present. Immediate further "
                     "investigation is strongly recommended."
    }
    story.append(Paragraph(
        descriptions.get(level, ""),
        styles["assessment_text"]
    ))
    story.append(Spacer(1, 5*mm))


def _add_key_findings(story, styles, report):
    """Key findings bullet list."""
    story.append(Paragraph("KEY FINDINGS", styles["section_title"]))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    for finding in report['key_findings']:
        story.append(Paragraph(
            f"<b>▸</b>  {finding}",
            styles["bullet"]
        ))
    story.append(Spacer(1, 5*mm))


def _add_question_analysis(story, styles, report):
    """Question type analysis table."""
    story.append(Paragraph(
        "RESPONSE PATTERNS BY QUESTION TYPE",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    interpretations = {
        "financial"  : "High stress on financial topics",
        "accusatory" : "Defensive under direct accusation",
        "relational" : "Uncomfortable with relationship questions",
        "identity"   : "Evasive about personal involvement",
        "temporal"   : "Inconsistency around timing",
        "closing"    : "Strategic behavior at interview end",
        "general"    : "Baseline response pattern"
    }

    headers = ["Question Type", "Avg Risk", "Level",
               "Turns", "Interpretation"]
    rows    = [headers]

    for qtype, info in report['question_type_analysis'].items():
        rows.append([
            qtype.title(),
            f"{info['avg_risk']:.3f}",
            info['risk_level'],
            str(info['turn_count']),
            interpretations.get(qtype, "")
        ])

    t = Table(rows, colWidths=[32*mm, 22*mm, 26*mm, 16*mm, 74*mm])
    ts = TableStyle([
        # header row
        ("BACKGROUND",   (0, 0), (-1, 0), DARK_GRAY),
        ("TEXTCOLOR",    (0, 0), (-1, 0), WHITE),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 8),
        ("ALIGN",        (1, 0), (3, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LEFTPADDING",  (0, 0), (-1, -1), 5),
        ("GRID",         (0, 0), (-1, -1), 0.3, MID_GRAY),
    ])

    # color risk level cells
    for i, (qtype, info) in enumerate(
            report['question_type_analysis'].items(), 1):
        cell_color = RISK_COLORS.get(info['risk_level'], AMBER)
        ts.add("TEXTCOLOR", (2, i), (2, i), cell_color)
        ts.add("FONTNAME",  (2, i), (2, i), "Helvetica-Bold")

    t.setStyle(ts)
    story.append(t)
    story.append(Spacer(1, 5*mm))


def _add_signal_trends(story, styles, report):
    """Signal trends table."""
    story.append(Paragraph(
        "SIGNAL TRENDS ACROSS CONVERSATION",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    trend_icons = {
        "escalating": "↑ ESCALATING",
        "declining" : "↓ DECLINING",
        "stable"    : "→ STABLE",
        "volatile"  : "↕ VOLATILE"
    }
    trend_explanations = {
        "escalating": "Signals increased — behavior worsened under questioning",
        "declining" : "Signals decreased — subject became more comfortable",
        "stable"    : "Signals remained consistent throughout",
        "volatile"  : "Unpredictable — spiked at specific questions"
    }
    trend_colors = {
        "escalating": RED,
        "declining" : GREEN,
        "stable"    : BLUE,
        "volatile"  : AMBER
    }

    rows = [["Signal", "Trend", "Spike Turns", "Interpretation"]]
    spike_turns = report.get('spike_turns', {})

    for sig, trend in report['signal_trends'].items():
        readable = sig.replace("_", " ").title()
        spikes   = spike_turns.get(sig, [])
        spike_str = ", ".join(f"T{t}" for t in spikes) if spikes else "—"
        rows.append([
            readable,
            trend_icons.get(trend, trend),
            spike_str,
            trend_explanations.get(trend, "")
        ])

    t = Table(rows, colWidths=[42*mm, 32*mm, 30*mm, 66*mm])
    ts = TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), DARK_GRAY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("GRID",          (0, 0), (-1, -1), 0.3, MID_GRAY),
    ])

    for i, (sig, trend) in enumerate(report['signal_trends'].items(), 1):
        c = trend_colors.get(trend, MID_GRAY)
        ts.add("TEXTCOLOR", (1, i), (1, i), c)
        ts.add("FONTNAME",  (1, i), (1, i), "Helvetica-Bold")

    t.setStyle(ts)
    story.append(t)
    story.append(Spacer(1, 5*mm))


def _add_turn_analysis(story, styles, report):
    """Per-turn detailed analysis."""
    story.append(Paragraph(
        "TURN-BY-TURN BEHAVIORAL ANALYSIS",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=RED, spaceAfter=4*mm))

    for t in report['timeline']:
        risk_color  = RISK_COLORS.get(t['risk_level'], AMBER)
        qtype_color = QTYPE_COLORS.get(t['question_type'], MID_GRAY)

        # turn header
        header_data = [[
            Paragraph(
                f"<b>TURN {t['turn']}</b>",
                ParagraphStyle("th", parent=styles["turn_header"],
                               textColor=WHITE)
            ),
            Paragraph(
                t['question_type'].upper(),
                ParagraphStyle("qt", parent=styles["turn_header"],
                               textColor=WHITE, alignment=TA_CENTER)
            ),
            Paragraph(
                f"{t['risk_level']}  {t['deception_risk']:.2f}",
                ParagraphStyle("rl", parent=styles["turn_header"],
                               textColor=WHITE, alignment=TA_CENTER)
            )
        ]]
        ht = Table(header_data, colWidths=[30*mm, 60*mm, 80*mm])
        ht.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), DARK_GRAY),
            ("BACKGROUND", (1, 0), (1, 0), qtype_color),
            ("BACKGROUND", (2, 0), (2, 0), risk_color),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ]))
        story.append(ht)

        # content table
        # signal bar helper
        def sig_bar(val):
            filled = int(val * 15)
            return "█" * filled + "░" * (15 - filled)

        signals_text = "\n".join(
            f"{s['signal'].title():<22} "
            f"{sig_bar(s['value'])}  "
            f"{s['value']:.2f}  [{s['label']}]"
            for s in t['top_signals']
        )

        flags_text = "\n".join(
            f"⚑  {f}" for f in t['top_flags']
        ) if t['top_flags'] else "No significant flags"

        content_data = [
            [
                Paragraph("<b>Question</b>", styles["cell_label"]),
                Paragraph(t['question'], styles["cell_body"])
            ],
            [
                Paragraph("<b>Analysis</b>", styles["cell_label"]),
                Paragraph(t['narrative'], styles["cell_body"])
            ],
            [
                Paragraph("<b>Signals</b>", styles["cell_label"]),
                Paragraph(
                    f"<font name='Courier' size='8'>{signals_text}</font>",
                    styles["cell_body"]
                )
            ],
            [
                Paragraph("<b>Flags</b>", styles["cell_label"]),
                Paragraph(flags_text, styles["cell_flag"])
            ],
        ]

        ct = Table(content_data, colWidths=[25*mm, 145*mm])
        ct.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, -1), LIGHT_GRAY),
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 5),
            ("GRID",          (0, 0), (-1, -1), 0.3, MID_GRAY),
        ]))
        story.append(ct)
        story.append(Spacer(1, 4*mm))


def _add_behavioral_flags(story, styles, report):
    """All behavioral flags with explanations."""
    story.append(Paragraph(
        "ALL BEHAVIORAL FLAGS DETECTED",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    story.append(Paragraph(
        "These signals crossed significance thresholds during analysis. "
        "Each flag represents a measurable behavioral pattern linked to "
        "deception research literature.",
        styles["body_text"]
    ))
    story.append(Spacer(1, 3*mm))

    flag_explanations = {
        "topic drift from question"              :
            "Response content diverged from what was asked — possible evasion",
        "evasive response pattern"               :
            "Subject avoided directly addressing the question",
        "manipulation / over-explanation"        :
            "Excessive justification or deflection — strategic message management",
        "direct question received no direct answer":
            "Yes/no question was not answered directly — strong evasion indicator",
        "high negation usage (over-denial pattern)":
            "Unusually high denial language — possible over-compensation",
        "deflection phrases detected"            :
            "Subject used conversational deflection to redirect focus",
        "excessive hedging language"             :
            "Non-committal language — avoidance of commitment to statements",
        "over-justification present"             :
            "Subject justified actions nobody explicitly asked about",
    }

    rows = [["Flag", "Explanation"]]
    for flag in report['behavioral_flags']:
        explanation = ""
        for key, val in flag_explanations.items():
            if key in flag:
                explanation = val
                break
        if not explanation:
            explanation = "Behavioral signal above significance threshold"
        rows.append([f"⚑  {flag}", explanation])

    t = Table(rows, colWidths=[80*mm, 90*mm])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), DARK_GRAY),
        ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("GRID",          (0, 0), (-1, -1), 0.3, MID_GRAY),
        ("TEXTCOLOR",     (0, 1), (0, -1), RED),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(t)
    story.append(Spacer(1, 5*mm))


def _add_recommendations(story, styles, report):
    """Recommendations section."""
    story.append(Paragraph("RECOMMENDATIONS", styles["section_title"]))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    risk        = report['overall_risk']
    spike_turns = report.get('spike_turns', {})

    if risk >= 0.65:
        intro = ("Based on HIGH risk signals detected, the following areas "
                 "warrant immediate further investigation:")
    elif risk >= 0.35:
        intro = ("Based on MODERATE risk signals detected, the following "
                 "areas are recommended for follow-up questioning:")
    else:
        intro = ("While signals are not conclusive, the following areas "
                 "showed minor inconsistencies worth noting:")

    story.append(Paragraph(intro, styles["body_text"]))
    story.append(Spacer(1, 3*mm))

    recs = []
    if 'manipulation_score' in spike_turns:
        turns = spike_turns['manipulation_score']
        recs.append(
            f"Re-examine responses at Turns "
            f"{', '.join(str(t) for t in turns)} — "
            f"over-explanation detected, suggesting possible "
            f"scripted or rehearsed narrative."
        )

    if 'evasion_score' in spike_turns:
        turns = spike_turns['evasion_score']
        recs.append(
            f"Follow up on unanswered questions at Turns "
            f"{', '.join(str(t) for t in turns)} — "
            f"direct yes/no questions received indirect responses."
        )

    if 'drift_score' in spike_turns:
        turns = spike_turns['drift_score'][:3]
        recs.append(
            f"Probe topic changes at Turns "
            f"{', '.join(str(t) for t in turns)} — "
            f"subject's responses diverged significantly "
            f"from the question content."
        )

    q_analysis = report.get('question_type_analysis', {})
    multi = {k: v for k, v in q_analysis.items() if v['turn_count'] > 1}
    if multi:
        top_type = list(multi.keys())[0]
        if multi[top_type]['avg_risk'] >= 0.35:
            recs.append(
                f"Focus additional questioning on "
                f"{top_type.upper()} topics — "
                f"these produced the strongest sustained "
                f"behavioral stress response."
            )

    for i, rec in enumerate(recs, 1):
        story.append(Paragraph(
            f"<b>{i}.</b>  {rec}",
            styles["bullet"]
        ))

    story.append(Spacer(1, 5*mm))


def _add_disclaimer(story, styles, report):
    """Footer disclaimer."""
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceBefore=4*mm,
                             spaceAfter=3*mm))
    story.append(Paragraph("DISCLAIMER", styles["disclaimer_title"]))
    story.append(Paragraph(
        "This analysis is generated by an automated behavioral signal "
        "detection system and should be used as a supplementary tool only. "
        "It does not constitute legal evidence, psychological diagnosis, "
        "or a definitive determination of truthfulness or deception. "
        "All findings must be interpreted by qualified professionals "
        "in the appropriate context.",
        styles["disclaimer_text"]
    ))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        f"System: Multimodal Behavioral Deception Analysis v1.0  |  "
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        styles["disclaimer_text"]
    ))


# ── Style definitions ─────────────────────────────────────────

def _build_styles():
    base = getSampleStyleSheet()

    def ps(name, **kwargs):
        return ParagraphStyle(name, **kwargs)

    return {
        "cover_title": ps(
            "cover_title",
            fontName="Helvetica-Bold",
            fontSize=18,
            textColor=DARK_GRAY,
            spaceAfter=3*mm,
            alignment=TA_CENTER
        ),
        "cover_subtitle": ps(
            "cover_subtitle",
            fontName="Helvetica",
            fontSize=11,
            textColor=MID_GRAY,
            spaceAfter=4*mm,
            alignment=TA_CENTER
        ),
        "section_title": ps(
            "section_title",
            fontName="Helvetica-Bold",
            fontSize=11,
            textColor=DARK_GRAY,
            spaceBefore=4*mm,
            spaceAfter=2*mm
        ),
        "risk_score": ps(
            "risk_score",
            fontName="Helvetica-Bold",
            fontSize=22,
            textColor=DARK_GRAY,
            alignment=TA_CENTER
        ),
        "meter": ps(
            "meter",
            fontName="Courier",
            fontSize=10,
            textColor=RED,
            alignment=TA_CENTER,
            spaceAfter=3*mm
        ),
        "assessment_text": ps(
            "assessment_text",
            fontName="Helvetica",
            fontSize=9,
            textColor=DARK_GRAY,
            leading=14,
            alignment=TA_JUSTIFY
        ),
        "body_text": ps(
            "body_text",
            fontName="Helvetica",
            fontSize=9,
            textColor=DARK_GRAY,
            leading=14,
            spaceAfter=2*mm
        ),
        "bullet": ps(
            "bullet",
            fontName="Helvetica",
            fontSize=9,
            textColor=DARK_GRAY,
            leading=14,
            leftIndent=5*mm,
            spaceAfter=2*mm
        ),
        "turn_header": ps(
            "turn_header",
            fontName="Helvetica-Bold",
            fontSize=9,
            textColor=WHITE
        ),
        "cell_label": ps(
            "cell_label",
            fontName="Helvetica-Bold",
            fontSize=8,
            textColor=DARK_GRAY
        ),
        "cell_body": ps(
            "cell_body",
            fontName="Helvetica",
            fontSize=8,
            textColor=DARK_GRAY,
            leading=12
        ),
        "cell_flag": ps(
            "cell_flag",
            fontName="Helvetica",
            fontSize=8,
            textColor=RED,
            leading=12
        ),
        "disclaimer_title": ps(
            "disclaimer_title",
            fontName="Helvetica-Bold",
            fontSize=8,
            textColor=MID_GRAY,
            spaceAfter=2*mm
        ),
        "disclaimer_text": ps(
            "disclaimer_text",
            fontName="Helvetica",
            fontSize=7,
            textColor=MID_GRAY,
            leading=11,
            alignment=TA_JUSTIFY
        ),
    }

def _add_contradiction_analysis(story, styles, report):
    """Contradiction and evidence pressure section."""
    c_data = report.get('contradiction_analysis', {})
    if not c_data:
        return

    story.append(Paragraph(
        "NARRATIVE CONSISTENCY & CONTRADICTIONS",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    story.append(Paragraph(
        c_data.get('summary', 'No contradictions detected.'),
        styles["body_text"]
    ))
    story.append(Spacer(1, 3*mm))

    contradictions = c_data.get('contradictions', [])
    if contradictions:
        rows = [["Type", "Turns", "Topic", "Severity", "Finding"]]
        for c in contradictions[:8]:
            rows.append([
                c['type'].replace("_", " ").title(),
                f"T{c['turn_a']+1} → T{c['turn_b']+1}",
                c['topic'],
                f"{c['severity']:.2f}",
                c['explanation'][:55]
            ])

        t = Table(rows, colWidths=[30*mm, 20*mm, 25*mm, 18*mm, 77*mm])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), DARK_GRAY),
            ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
            ("TOPPADDING",    (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING",   (0, 0), (-1, -1), 4),
            ("GRID",          (0, 0), (-1, -1), 0.3, MID_GRAY),
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(t)

    # evidence pressure
    evidence = c_data.get('evidence_pressure', [])
    flagged  = [e for e in evidence if e.get('flagged')]
    if flagged:
        story.append(Spacer(1, 3*mm))
        story.append(Paragraph(
            "Evidence Presentation Events (flagged):",
            styles["cell_label"]
        ))
        for e in flagged:
            story.append(Paragraph(
                f"Turn {e['turn']} — {e['evidence_type']}: "
                f"risk change {e['behavior_change']:+.3f}",
                styles["bullet"]
            ))

    story.append(Spacer(1, 5*mm))


def _add_timeline_analysis(story, styles, report):
    """Timeline consistency section."""
    t_data = report.get('timeline_analysis', {})
    if not t_data:
        return

    story.append(Paragraph(
        "TIMELINE CONSISTENCY ANALYSIS",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=MID_GRAY, spaceAfter=3*mm))

    vagueness = t_data.get('vagueness_score', 0)
    vagueness_label = (
        "HIGH" if vagueness > 0.6 else
        "MODERATE" if vagueness > 0.4 else "LOW"
    )

    story.append(Paragraph(
        t_data.get('summary', 'No timeline issues detected.'),
        styles["body_text"]
    ))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        f"Timeline vagueness: {vagueness:.2f} [{vagueness_label}] — "
        f"{'Subject consistently avoided specific time/location details.'if vagueness > 0.6 else 'Some vague references detected.' if vagueness > 0.4 else 'Subject provided reasonably specific details.'}",
        styles["body_text"]
    ))
    story.append(Spacer(1, 3*mm))

    inconsistencies = t_data.get('inconsistencies', [])
    if inconsistencies:
        rows = [["Turns", "Type", "Severity", "Finding"]]
        for inc in inconsistencies:
            rows.append([
                f"T{inc['turns'][0]} → T{inc['turns'][1]}",
                inc['type'].replace("_", " ").title(),
                f"{inc['severity']:.2f}",
                inc['explanation'][:75]
            ])

        t = Table(rows, colWidths=[22*mm, 32*mm, 18*mm, 98*mm])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), DARK_GRAY),
            ("TEXTCOLOR",     (0, 0), (-1, 0), WHITE),
            ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
            ("TOPPADDING",    (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING",   (0, 0), (-1, -1), 4),
            ("GRID",          (0, 0), (-1, -1), 0.3, MID_GRAY),
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(t)

    story.append(Spacer(1, 5*mm))


def _add_most_suspicious(story, styles, report):
    """Most suspicious segments highlight section."""
    segments = report.get('most_suspicious_segments', [])
    if not segments:
        return

    story.append(Paragraph(
        "MOST SUSPICIOUS SEGMENTS",
        styles["section_title"]
    ))
    story.append(HRFlowable(width="100%", thickness=1,
                             color=RED, spaceAfter=3*mm))

    story.append(Paragraph(
        "The following turns showed the highest combined deception "
        "risk scores and warrant the closest investigative attention:",
        styles["body_text"]
    ))
    story.append(Spacer(1, 3*mm))

    for i, seg in enumerate(segments, 1):
        color = RISK_COLORS.get(seg['level'], AMBER)
        header = [[
            Paragraph(
                f"<b>#{i} — TURN {seg['turn']}</b>",
                ParagraphStyle("sh", parent=styles["turn_header"],
                               textColor=WHITE)
            ),
            Paragraph(
                f"Risk: {seg['risk']:.3f} [{seg['level']}]",
                ParagraphStyle("sr", parent=styles["turn_header"],
                               textColor=WHITE, alignment=TA_CENTER)
            )
        ]]
        ht = Table(header, colWidths=[100*mm, 70*mm])
        ht.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), DARK_GRAY),
            ("BACKGROUND", (1, 0), (1, 0), color),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ]))
        story.append(ht)

        content = [[
            Paragraph("<b>Question</b>", styles["cell_label"]),
            Paragraph(seg['question'], styles["cell_body"])
        ]]
        if seg['top_flags']:
            flags_str = " | ".join(seg['top_flags'][:3])
            content.append([
                Paragraph("<b>Flags</b>", styles["cell_label"]),
                Paragraph(flags_str, styles["cell_flag"])
            ])

        ct = Table(content, colWidths=[25*mm, 145*mm])
        ct.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (0, -1), LIGHT_GRAY),
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 5),
            ("GRID",          (0, 0), (-1, -1), 0.3, MID_GRAY),
        ]))
        story.append(ct)
        story.append(Spacer(1, 4*mm))