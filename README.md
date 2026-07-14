# Multimodal Behavioral Deception Analysis System

A research-grade NLP pipeline that analyzes written interview transcripts 
for behavioral signals associated with deception, cognitive load, 
contradiction, and strategic manipulation — grounded in four established 
behavioral science theories.

---

## What it does

Given any interview transcript, the system:

1. **Parses** the transcript automatically — detects speaker labels, 
   filters noise, supports multiple formats
2. **Extracts** 15+ behavioral features per turn using NLP and 
   semantic embeddings
3. **Tracks** how signals evolve across the conversation over time
4. **Detects** contradictions and story revisions automatically
5. **Analyzes** timeline consistency and vagueness patterns
6. **Flags** behavioral changes after evidence is presented
7. **Generates** an interpretable PDF report with per-turn analysis, 
   contradiction tables, timeline findings, and investigator recommendations

---

## Real example — what was found in a 54-turn murder investigation transcript

```
Overall Risk: 0.406 [MODERATE]

Key findings:
- 6 direct contradictions detected (remember/don't remember flip across turns)
- Café alibi story collapsed across Turns 27–32 (no cash withdrawal, 
  no card transaction, story abandoned mid-interview)
- Peak risk at Turn 18 (0.541) — when confronted with witness testimony 
  about argument with victim
- Phone-off alibi disproved by forensic battery evidence (Turn 34)
- 7 direct yes/no questions received no direct answer
- Psychological distancing detected — very low self-references 
  when discussing victim
- Timeline vagueness spiked at Turns 4, 8, 15, 18, 30 — all 
  moments following specific evidence presentation
```

---

## Behavioral Science Foundation

| Theory | What it detects | Implementation |
|---|---|---|
| Cognitive Load Theory | Mental overload signals | Hedging rate, filler words, sentence simplification, pause simulation |
| Leakage Theory | Involuntary behavioral cues | Voice stress proxy, pitch variability, energy variation |
| Linguistic Deception Indicators | Word-usage patterns (Vrij 2008, Newman 2003) | Self-reference rate, negation density, certainty overcompensation |
| Strategic Manipulation Signals | Evasion and deflection patterns | Topic drift score, over-explanation detection, deflection phrases |

---

## Novel Components

### 1. Temporal Signal Tracker
Tracks how deception signals evolve across conversation turns.
Detects escalation patterns, volatility spikes, and behavioral 
baseline deviation — not just per-turn scoring.

### 2. Question-Response Trigger Analysis
Identifies which question types cause behavioral spikes.
Financial, accusatory, relational, and temporal questions 
each produce distinct behavioral signatures.

### 3. Explainable Behavioral Reasoning
Generates per-turn narratives explaining *why* a turn was flagged —
not just a score. Outputs behavioral flags, top signals,
and investigator recommendations in plain language.

### 4. Contradiction Detection (New)
Automatically detects direct contradictions, story revisions,
and certainty reversals across turns using antonym pair matching
and certainty level analysis.

### 5. Evidence Pressure Analysis (New)
Detects behavioral changes that occur after evidence is presented
(CCTV, financial records, witness testimony, forensic findings).

### 6. Timeline Consistency Module (New)
Extracts timeline events from responses and detects:
- Time inconsistencies (AM/PM conflicts, day-of-week conflicts)
- Location inconsistencies across turns
- Vagueness shifts (subject becoming deliberately imprecise)

---

## System Architecture

```
Input: Interview Transcript (.txt)
           │
           ▼
   Smart Transcript Parser
   • Auto-detects speaker labels (DETECTIVE/SUSPECT, HR/CANDIDATE, etc.)
   • Filters noise (timestamps, case headers, OCR artifacts)
   • Detects evidence presentation moments
   • Supports any Q&A format
           │
           ├──────────────────────┬────────────────────────┐
           ▼                      ▼                        ▼
  Linguistic Features      Behavioral Features      Semantic Features
  ──────────────────       ──────────────────       ────────────────
  • Self-reference rate    • Evasion score          • RoBERTa embeddings
  • Negation density       • Manipulation score     • Topic drift score
  • Hedging rate           • Directness score       • Keyword overlap
  • Deception score        • Answer avoidance       • Semantic distance
  • Cognitive load         • Q-type classification
           │                      │                        │
           └──────────────────────┴────────────────────────┘
                                  │
                    ┌─────────────┼──────────────┐
                    ▼             ▼              ▼
           Contradiction    Timeline        Conversation
             Detector       Analyzer          Memory
           (cross-turn     (time/loc       (topic tracking,
           comparison)     consistency)    context-aware)
                    │             │              │
                    └─────────────┴──────────────┘
                                  │
                                  ▼
                        Temporal Signal Tracker
                    (escalation, spikes, trends,
                     baseline deviation, evidence
                     pressure response)
                                  │
                                  ▼
                       Explainability Engine
                  (per-turn flags, narratives,
                   key findings, recommendations)
                                  │
                    ┌─────────────┴──────────────┐
                    ▼                            ▼
             JSON Report                   PDF Report
        (structured output)        (professional, non-technical,
                                    readable by investigators
                                    and psychologists)
```

---

## Features Extracted Per Turn

### Linguistic (from response text)
- Self-reference rate — psychological distancing when low
- Negation rate — over-denial pattern when high
- Hedging rate — non-commitment and escape-route language
- Excessive justification rate — over-explanation density
- Deflection count — topic avoidance phrase detection
- Filler word rate — cognitive load proxy
- Type-token ratio — vocabulary diversity under pressure
- Deception score — composite [0–1]
- Cognitive load score — composite [0–1]

### Semantic (from RoBERTa embeddings)
- 768-dimensional CLS embedding per response
- Topic drift score — hybrid semantic + keyword mismatch [0–1]

### Behavioral (from Q&A pair analysis)
- Question type classification — 7 categories
- Question pressure score — stakes level [0–1]
- Evasion score — topic drift + indirectness + unanswered questions
- Manipulation score — over-explanation + deflection composite
- Answer given flag — unanswered yes/no detection

### Temporal (across conversation)
- Per-signal trend — escalating, stable, declining, volatile
- Spike detection — deviation from subject's own baseline
- Contradiction boost — risk increase at turns where contradictions occur
- Evidence pressure boost — risk increase after evidence presentation

### Contradiction Analysis (cross-turn)
- Direct contradictions — antonym pair matching
- Certainty reversals — confident → uncertain on same topic
- Story revisions — explicit correction signals

### Timeline Analysis
- Time reference extraction per turn
- Location extraction per turn
- Vagueness score — deliberate imprecision detection [0–1]
- Inconsistency detection — time, location, vagueness shifts

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Semantic embeddings | HuggingFace Transformers, RoBERTa-base |
| Deep learning | PyTorch |
| PDF generation | ReportLab |
| Visualization | matplotlib |
| NLP utilities | re, numpy, dataclasses |
| Audio (future work) | librosa, openSMILE |

---

## Project Structure

```
deception_analysis/
│
├── features/
│   ├── lexicons.py              # 8 behavioral word lists (LIWC-style)
│   ├── nlp_features.py          # Linguistic extractor + RoBERTa + 
│   │                            # TopicDriftDetector
│   ├── audio_features.py        # Audio extractor (future integration)
│   └── synthetic_audio.py       # Synthetic audio generator for testing
│
├── input/
│   └── transcript_parser.py     # Smart parser — auto-detects labels,
│                                # filters noise, multi-format support,
│                                # evidence detection
│
├── core/
│   ├── behavioral_features.py   # Evasion, manipulation, directness
│   ├── conversation_memory.py   # Cross-turn context and topic tracking
│   ├── contradiction_detector.py# Direct contradictions, story revisions,
│   │                            # evidence pressure analysis
│   ├── timeline_analyzer.py     # Timeline extraction and consistency
│   ├── temporal_tracker.py      # Signal evolution + spike detection
│   └── explainability.py        # Flags, narratives, key findings
│
├── utils/
│   ├── pdf_report.py            # Professional PDF report generator
│   └── report_generator.py      # Plain text report generator
│
├── transcripts/
│   ├── sample_interview.txt     # Financial misconduct investigation
│   └── hr_interview.txt         # HR screening example
│
├── outputs/
│   ├── deception_report.json    # Structured JSON output
│   ├── analysis_report.pdf      # Human-readable PDF report
│   └── signal_timeline.png      # Signal evolution visualization
│
├── tests/                       # Unit tests for each component
├── pipeline.py                  # End-to-end analysis pipeline
├── demo.py                      # Demo runner
└── requirements.txt
```

---

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/yourusername/deception-analysis.git
cd deception-analysis
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# 2. Run demo on included sample transcript
python demo.py

# 3. Analyze your own transcript
python -c "
from pipeline import DeceptionAnalysisPipeline
from utils.pdf_report import generate_pdf_report
pipeline = DeceptionAnalysisPipeline()
report = pipeline.analyze('transcripts/your_transcript.txt')
pipeline.print_report(report)
generate_pdf_report(report, 'outputs/your_report.pdf')
"
```

---

## Transcript Format

Any labeled Q&A format works:

```
INTERVIEWER: question here
SUBJECT: response here

INTERVIEWER: next question
SUBJECT: next response
```

Speaker labels are **auto-detected** — no configuration needed for 
common formats. Custom labels can be specified if needed:

```python
# Auto-detected formats
pipeline = DeceptionAnalysisPipeline()   # DETECTIVE/SUSPECT, HR/CANDIDATE,
                                         # ATTORNEY/WITNESS, Q/A, etc.

# Manual override if needed
pipeline = DeceptionAnalysisPipeline(
    interviewer_label="OFFICER",
    subject_label="WITNESS"
)
```

The parser also automatically:
- Removes timestamps, case headers, page numbers
- Filters OCR artifacts and metadata
- Detects evidence presentation moments (CCTV, financial records, 
  forensic findings, witness testimony)

---

## Report Sections

| Section | What it shows |
|---|---|
| Overall Risk Assessment | Risk score, level, visual meter |
| Key Findings | Top behavioral discoveries |
| Response Patterns by Question Type | Which question categories triggered stress |
| Signal Trends | Escalating, stable, volatile patterns |
| Narrative Consistency & Contradictions | Direct contradictions, story revisions, evidence pressure |
| Timeline Consistency | Extracted events, inconsistencies, vagueness score |
| Most Suspicious Segments | Top 3 highest-risk turns |
| Turn-by-Turn Analysis | Per-turn scores, flags, narratives |
| All Behavioral Flags | Every signal that crossed threshold |
| Recommendations | Specific follow-up questions based on findings |

---

## Behavioral Science References

- Vrij, A. (2008). *Detecting Lies and Deceit*. Wiley.
- Newman, M. L. et al. (2003). Lying words: Predicting deception 
  from linguistic styles. *Personality and Social Psychology Bulletin*.
- Pennebaker, J. W. et al. (2001). Linguistic inquiry and word count. 
  *Mahwah: Lawrence Erlbaum Associates*.
- Ekman, P. (1969). Nonverbal leakage and clues to deception. 
  *Psychiatry*.
- Cognitive Load Theory: Sweller, J. (1988). *Cognitive load during 
  problem solving*. Cognitive Science.

---

## Limitations and Disclaimer

- Research and decision-support tool — not a definitive lie detector
- Scores must be interpreted alongside other evidence and professional 
  judgment
- No system can determine deception with certainty from text alone
- Cultural and individual communication differences affect signal 
  interpretation
- Requires minimum 4–5 turns for meaningful temporal analysis
- Audio features implemented but pending pipeline integration

---

## Future Work

- [ ] Audio integration — voice stress and pitch analysis via librosa
- [ ] Speaker diarization — automatic Q&A separation from recordings
- [ ] Fine-tuned RoBERTa — domain-specific deception detection model
- [ ] Multi-subject comparison — normalize across speakers
- [ ] Web interface — browser-based upload and report generation
- [ ] Confidence calibration — uncertainty quantification per signal