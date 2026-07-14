# input/transcript_parser.py

import re
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ── Known label patterns ──────────────────────────────────────
KNOWN_INTERVIEWER_LABELS = {
    "interviewer", "detective", "officer", "investigator",
    "attorney", "counsel", "prosecutor", "agent", "inspector",
    "examiner", "analyst", "hr", "q", "speaker 1", "questioner"
}

KNOWN_SUBJECT_LABELS = {
    "subject", "suspect", "witness", "candidate", "respondent",
    "defendant", "interviewee", "a", "speaker 2", "deponent"
}

# ── Noise patterns to filter ──────────────────────────────────
NOISE_PATTERNS = [
    r'^\[.*?\]$',                    # [timestamp] or [note]
    r'^\d{1,2}:\d{2}(:\d{2})?',     # timestamps like 14:32 or 14:32:01
    r'^page\s+\d+',                  # page numbers
    r'^---+',                        # dividers
    r'^===+',                        # dividers
    r'^\(.*?\)$',                    # (inaudible) or (crosstalk)
    r'^case\s+(no|number|#)',        # case metadata
    r'^date\s*:',                    # date headers
    r'^location\s*:',                # location headers
    r'^interview\s+(date|time|id)',  # interview metadata
    r'^\d+\s*$',                     # lone line numbers
    r'^\[unintelligible\]',          # OCR artifacts
    r'^\[inaudible\]',
    r'^transcript\s+of',             # transcript headers
]


@dataclass
class ConversationTurn:
    """One Q&A exchange in the interview."""
    turn_index: int
    question: str
    response: str
    interviewer_label: str = "INTERVIEWER"
    subject_label: str = "SUBJECT"
    word_count: int = 0
    sentence_count: int = 0

    # evidence presented in this question?
    evidence_mentioned: bool = False
    evidence_type: str = ""

    def __post_init__(self):
        self.word_count = len(self.response.split())
        self.sentence_count = max(
            len(re.split(r'[.!?]+', self.response)), 1
        )
        self.evidence_mentioned, self.evidence_type = \
            self._detect_evidence(self.question)

    def _detect_evidence(self, question: str) -> Tuple[bool, str]:
        """Detect if the question presents evidence to the subject."""
        q_lower = question.lower()
        evidence_patterns = {
            "cctv/surveillance": [
                "cctv", "camera", "footage", "surveillance",
                "recording", "video", "captured on"
            ],
            "financial records": [
                "records show", "our records", "bank statement",
                "transaction", "payment records", "invoice",
                "financial records", "statements show"
            ],
            "witness testimony": [
                "witness", "someone saw", "they saw",
                "people said", "we spoke to", "colleague said",
                "your manager said", "they told us"
            ],
            "physical evidence": [
                "forensic", "dna", "fingerprint", "document",
                "signed", "your signature", "handwriting",
                "physical evidence"
            ],
            "address/location": [
                "address", "location", "same building",
                "found at", "traced to", "linked to"
            ],
            "contradiction": [
                "but you said", "earlier you said",
                "you told us", "you mentioned",
                "contradicts", "inconsistent with"
            ]
        }
        for etype, keywords in evidence_patterns.items():
            if any(k in q_lower for k in keywords):
                return True, etype
        return False, ""


@dataclass
class Transcript:
    """Fully parsed interview transcript."""
    turns: List[ConversationTurn]
    raw_text: str
    interviewer_label: str
    subject_label: str
    total_turns: int = 0
    total_words: int = 0
    format_detected: str = "unknown"

    def __post_init__(self):
        self.total_turns = len(self.turns)
        self.total_words = sum(t.word_count for t in self.turns)

    def summary(self):
        print(f"Transcript loaded:")
        print(f"  Format detected : {self.format_detected}")
        print(f"  Total turns     : {self.total_turns}")
        print(f"  Total words     : {self.total_words}")
        evidence_turns = [
            t.turn_index + 1 for t in self.turns
            if t.evidence_mentioned
        ]
        if evidence_turns:
            print(f"  Evidence turns  : {evidence_turns}")
        print()
        for t in self.turns:
            ev = f" [EVIDENCE: {t.evidence_type}]" \
                if t.evidence_mentioned else ""
            print(f"  Turn {t.turn_index+1:>2}{ev}")
            print(f"    Q: {t.question[:55]}")
            print(f"    A ({t.word_count} words): {t.response[:50]}...")


class TranscriptParser:
    """
    Smart transcript parser that:
    1. Auto-detects speaker labels
    2. Filters noise (timestamps, metadata, OCR artifacts)
    3. Supports multiple formats
    4. Detects evidence presentation moments
    """

    def __init__(self,
                 interviewer_label: str = None,
                 subject_label: str = None):
        """
        Args:
            interviewer_label: override auto-detection
            subject_label: override auto-detection
        """
        self.interviewer_label = interviewer_label
        self.subject_label     = subject_label

    def parse_file(self, file_path: str) -> Transcript:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Transcript not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            raw_text = f.read()
        return self.parse_text(raw_text)

    def parse_text(self, raw_text: str) -> Transcript:
        lines       = self._clean_lines(raw_text)
        interviewer, subject, fmt = self._detect_speakers(lines)
        utterances  = self._extract_utterances(lines, interviewer, subject)
        turns       = self._pair_into_turns(
            utterances, interviewer, subject
        )

        transcript = Transcript(
            turns=turns,
            raw_text=raw_text,
            interviewer_label=interviewer,
            subject_label=subject,
            format_detected=fmt
        )
        return transcript

    # ── private helpers ───────────────────────────────────────

    def _clean_lines(self, text: str) -> List[str]:
        """Remove noise lines — timestamps, metadata, OCR artifacts."""
        cleaned = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            # check against noise patterns
            is_noise = any(
                re.match(p, line, re.IGNORECASE)
                for p in NOISE_PATTERNS
            )
            if not is_noise:
                cleaned.append(line)
        return cleaned

    def _detect_speakers(self,
                          lines: List[str]) -> Tuple[str, str, str]:
        """
        Auto-detect interviewer and subject labels from transcript.
        Returns (interviewer_label, subject_label, format_name)
        """
        # if manually specified, use those
        if self.interviewer_label and self.subject_label:
            return (
                self.interviewer_label.upper(),
                self.subject_label.upper(),
                "manual"
            )

        # extract all unique speaker labels from the text
        speaker_counts = {}
        pattern = r'^([A-Za-z][A-Za-z0-9\s]{0,20}?)\s*:'
        for line in lines:
            m = re.match(pattern, line)
            if m:
                label = m.group(1).strip().upper()
                speaker_counts[label] = speaker_counts.get(label, 0) + 1

        if not speaker_counts:
            return "INTERVIEWER", "SUBJECT", "unknown"

        # sort by frequency
        sorted_speakers = sorted(
            speaker_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # if only one speaker found, can't pair
        if len(sorted_speakers) < 2:
            return sorted_speakers[0][0], "SUBJECT", "single_speaker"

        # check against known label sets
        interviewer = None
        subject     = None

        for label, count in sorted_speakers:
            label_lower = label.lower()
            if interviewer is None:
                if any(k in label_lower
                       for k in KNOWN_INTERVIEWER_LABELS):
                    interviewer = label
            if subject is None:
                if any(k in label_lower
                       for k in KNOWN_SUBJECT_LABELS):
                    subject = label

        # if not found in known sets, use frequency heuristic:
        # interviewer asks questions (more turns, shorter),
        # subject gives longer answers (fewer but longer turns)
        if interviewer is None or subject is None:
            interviewer, subject = self._heuristic_speaker_detect(
                lines, sorted_speakers
            )

        fmt = self._describe_format(interviewer, subject)
        print(f"  Auto-detected: "
              f"Interviewer='{interviewer}', Subject='{subject}' "
              f"({fmt})")

        return interviewer, subject, fmt

    def _heuristic_speaker_detect(self, lines, sorted_speakers):
        """
        Heuristic: interviewer has shorter utterances on average
        (asks questions), subject has longer utterances (answers).
        """
        speaker_lengths = {}
        current_speaker = None
        current_words   = 0

        for line in lines:
            m = re.match(r'^([A-Za-z][A-Za-z0-9\s]{0,20}?)\s*:', line)
            if m:
                if current_speaker:
                    if current_speaker not in speaker_lengths:
                        speaker_lengths[current_speaker] = []
                    speaker_lengths[current_speaker].append(current_words)
                current_speaker = m.group(1).strip().upper()
                rest = line[m.end():].strip()
                current_words = len(rest.split())
            elif current_speaker:
                current_words += len(line.split())

        if current_speaker and current_words:
            if current_speaker not in speaker_lengths:
                speaker_lengths[current_speaker] = []
            speaker_lengths[current_speaker].append(current_words)

        # compute avg utterance length per speaker
        avg_lengths = {
            spk: sum(lens)/len(lens)
            for spk, lens in speaker_lengths.items()
            if lens
        }

        if len(avg_lengths) < 2:
            labels = [s[0] for s in sorted_speakers[:2]]
            return labels[0], labels[1]

        sorted_by_length = sorted(
            avg_lengths.items(), key=lambda x: x[1]
        )
        # shorter avg = interviewer, longer avg = subject
        interviewer = sorted_by_length[0][0]
        subject     = sorted_by_length[-1][0]
        return interviewer, subject

    def _describe_format(self,
                          interviewer: str, subject: str) -> str:
        """Describe the transcript format."""
        formats = {
            ("DETECTIVE", "SUSPECT")    : "police_interview",
            ("OFFICER", "WITNESS")      : "witness_statement",
            ("ATTORNEY", "WITNESS")     : "legal_deposition",
            ("HR", "CANDIDATE")         : "hr_screening",
            ("INTERVIEWER", "SUBJECT")  : "standard_interview",
            ("Q", "A")                  : "qa_format",
        }
        return formats.get(
            (interviewer, subject), "custom_format"
        )

    def _extract_utterances(self, lines, interviewer, subject):
        """Extract utterances for the two detected speakers."""
        utterances      = []
        current_speaker = None
        current_text    = []

        for line in lines:
            speaker, text = self._parse_speaker_line(
                line, interviewer, subject
            )
            if speaker is not None:
                if current_speaker and current_text:
                    utterances.append({
                        "speaker": current_speaker,
                        "text": " ".join(current_text).strip()
                    })
                current_speaker = speaker
                current_text    = [text] if text else []
            else:
                if current_speaker:
                    current_text.append(line)

        if current_speaker and current_text:
            utterances.append({
                "speaker": current_speaker,
                "text": " ".join(current_text).strip()
            })
        return utterances

    def _parse_speaker_line(self, line, interviewer, subject):
        """Parse a line for speaker label."""
        pattern = rf'^({re.escape(interviewer)}|'  \
                  rf'{re.escape(subject)})\s*:\s*(.*)'
        match = re.match(pattern, line, re.IGNORECASE)
        if match:
            return match.group(1).upper(), match.group(2).strip()
        return None, None

    def _pair_into_turns(self, utterances, interviewer, subject):
        """Pair interviewer + subject utterances into turns."""
        turns = []
        i     = 0
        idx   = 0

        while i < len(utterances):
            if utterances[i]["speaker"] == interviewer:
                question = utterances[i]["text"]
                if (i + 1 < len(utterances) and
                        utterances[i+1]["speaker"] == subject):
                    response = utterances[i+1]["text"]
                    turns.append(ConversationTurn(
                        turn_index=idx,
                        question=question,
                        response=response,
                        interviewer_label=interviewer,
                        subject_label=subject
                    ))
                    idx += 1
                    i   += 2
                else:
                    i += 1
            else:
                i += 1
        return turns