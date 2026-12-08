"""Silent-mode vocabulary v1: NATO alphabet + commands + rest. Mirrors
mac/WsprCore/Sources/WsprCore/PromptSets.swift and Vocabulary.swift."""
from __future__ import annotations

import re

NATO = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
        "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu"]
COMMANDS = ["space", "delete", "enter", "send", "cancel"]
REST = "rest"
VOCAB_V1 = NATO + COMMANDS + [REST]

# Spellings ASR may produce for vocabulary words.
ALIASES = {
    "alfa": "alpha", "juliett": "juliet", "x-ray": "xray", "x ray": "xray", "whisky": "whiskey",
    "charly": "charlie", "kilogram": "kilo", "mic": "mike", "back space": "delete", "backspace": "delete",
    "return": "enter",
}


def normalize_word(w: str) -> str | None:
    """Maps an ASR word to a vocabulary label, or None if out of vocabulary."""
    w = w.lower().strip()
    w = re.sub(r"[^\w\s-]", "", w).strip()
    w = ALIASES.get(w, w)
    w = w.replace("-", "")
    return w if w in VOCAB_V1 and w != REST else None


def letter(label: str) -> str | None:
    return label[0] if label in NATO else None
