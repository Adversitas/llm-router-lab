"""Turn an MMLU row into a zero-shot multiple-choice prompt."""

from __future__ import annotations

LETTERS = ("A", "B", "C", "D")


def readable_subject(subject: str) -> str:
    """'high_school_physics' -> 'high school physics'."""
    return subject.replace("_", " ").strip()


def build_question(question: str, choices: list[str], subject: str) -> str:
    """User message for one question. The model must answer with a single letter."""
    if len(choices) != len(LETTERS):
        raise ValueError(f"expected {len(LETTERS)} choices, got {len(choices)}")
    lines = [
        f"The following is a multiple choice question about {readable_subject(subject)}.",
        "",
        question.strip(),
    ]
    lines += [
        f"{letter}. {str(choice).strip()}" for letter, choice in zip(LETTERS, choices, strict=False)
    ]
    lines += ["", "Answer with the letter of the correct option only."]
    return "\n".join(lines)
