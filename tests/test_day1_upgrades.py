# tests/test_day1_upgrades.py

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from input.transcript_parser import TranscriptParser
from core.conversation_memory import ConversationMemory

# ── Test 1: Auto speaker detection ───────────────────────────
print("=" * 60)
print("TEST 1: Auto speaker detection")
print("=" * 60)

# test with different formats
test_transcripts = {

    "police format": """
DETECTIVE: Where were you on Friday night?
SUSPECT: I was at home alone. Nobody can confirm that.
DETECTIVE: Did you know the victim?
SUSPECT: Not really. I may have seen him around once or twice.
""",

    "Q/A format": """
Q: Can you explain your relationship with the company?
A: I worked there for three years as a contractor.
Q: Were you present during the audit?
A: No I was on leave that week I believe.
""",

    "noise + labels": """
INTERVIEW TRANSCRIPT
Case No: 2024-0892
Date: 14 March 2024
[Recording started]
14:32:01

OFFICER: Please state your name for the record.
WITNESS: My name is Sarah Chen.
OFFICER: Where were you on the evening in question?
WITNESS: I was at the restaurant until about 9pm then I went home.
""",

}

parser = TranscriptParser()
for fmt_name, text in test_transcripts.items():
    print(f"\n  Format: {fmt_name}")
    t = parser.parse_text(text)
    print(f"  Turns parsed: {t.total_turns}")
    for turn in t.turns:
        print(f"    Q: {turn.question[:50]}")
        print(f"    A: {turn.response[:50]}")

# ── Test 2: Noise filtering ───────────────────────────────────
print("\n" + "=" * 60)
print("TEST 2: Noise filtering")
print("=" * 60)

noisy_text = """
TRANSCRIPT OF INTERVIEW
Case Number: CR-2024-0089
Date of Interview: March 14, 2024
Location: Interview Room 3
[Recording begins]
14:32:00

INTERVIEWER: Can you state your name?
SUBJECT: My name is David Mercer.

[Pause - 3 seconds]

INTERVIEWER: Where were you on Friday?
SUBJECT: I was at home with my family.

Page 2
[Recording continues]
"""

t2 = parser.parse_text(noisy_text)
print(f"  Turns after noise filtering: {t2.total_turns}")
for turn in t2.turns:
    print(f"  Q: {turn.question}")
    print(f"  A: {turn.response}")

# ── Test 3: Conversation memory ───────────────────────────────
print("\n" + "=" * 60)
print("TEST 3: Conversation memory")
print("=" * 60)

full_parser = TranscriptParser()
transcript  = full_parser.parse_file(
    "transcripts/sample_interview.txt"
)
memory = ConversationMemory()

for turn in transcript.turns:
    ctx = memory.get_context_for_turn(turn)
    memory.update(turn, risk_score=0.3)

    print(f"\n  Turn {turn.turn_index + 1}")
    print(f"  Topic          : {ctx['topic']}")
    print(f"  Prior on topic : {len(ctx['prior_statements_on_topic'])}")
    print(f"  Evidence so far: {ctx['evidence_turns_so_far']}")
    print(f"  Returning?     : {ctx['is_returning_to_topic']}")

    if turn.evidence_mentioned:
        print(f"  *** EVIDENCE PRESENTED: {turn.evidence_type} ***")