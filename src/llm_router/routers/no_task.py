"""No-task detector: small talk, thanks, greetings, reactions and statements that ask for nothing ("i love toast").

The router's training data holds only tasks (code, SQL, documents, tool calls, trivia, ...), so a message with no task
in it sits far from every labelled question and used to be routed with caution, often to the largest model. Any model
answers small talk well, so the fastest one should. Same model as the high-consequence detector: a logistic
regression on the router's own question embedding (bge-small) plus the hand features, numpy scoring at runtime.
Trained on judge-written no-task messages against hard negatives (short real tasks on the same topics) and ordinary
benchmark questions (scripts/no_task.py).

    det = NoTaskDetector.load("artifacts/router/no_task.pkl")
    p = det.score(emb, texts)     # (n,) P(no task)
    flagged = det.flag(emb, texts)
"""
from __future__ import annotations

from dataclasses import dataclass

from .consequence import ConsequenceDetector


@dataclass
class NoTaskDetector(ConsequenceDetector):
    """P(the message asks for no task). Interface as ConsequenceDetector: fit / score / flag / save / load."""
