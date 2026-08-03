"""
Historical evidence retrieval.

For a given incoming message, find the most relevant messages from
message_history.csv (scoped to the same receiving user) using TF-IDF
cosine similarity over the text, with a boost for messages from the same
sender / business / group. Each candidate is annotated with how the user
reacted to it (opened, replied, dismissed, muted, reported) via
message_events.csv, so the LLM can ground its decision in *outcomes*,
not just text similarity ("user muted after 3 similar promos" is a much
stronger signal than "these two messages mention a sale").
"""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .data_loader import Dataset, MessageContext


@dataclass
class EvidenceCandidate:
    message_id: str
    text: str
    created_at: str
    similarity: float
    same_sender: bool
    same_business: bool
    same_group: bool
    reaction_summary: str


def _reaction_summary(msg_id: str, ds: Dataset) -> str:
    ev = ds.message_events_by_msg_id.get(msg_id)
    if not ev:
        return "no recorded reaction"
    parts = []
    if ev.get("message_opened") == "1":
        parts.append("opened")
    if ev.get("message_replied") == "1":
        parts.append("replied")
    if ev.get("notification_dismissed") == "1":
        parts.append("dismissed")
    if ev.get("muted_after_message") == "1":
        parts.append("user muted the source after this")
    if ev.get("message_reported") == "1":
        parts.append("REPORTED by user")
    if not parts:
        parts.append("ignored / no engagement")
    return ", ".join(parts)


def retrieve_evidence(ctx: MessageContext, ds: Dataset, top_k: int = None) -> list[EvidenceCandidate]:
    top_k = top_k or config.RETRIEVAL_TOP_K
    user_id = ctx.message["user_id"]
    candidates = [m for m in ds.message_history if m.get("user_id") == user_id]
    if not candidates:
        return []

    query_text = (ctx.message.get("message_text") or "").strip()
    corpus_texts = [(m.get("message_text") or "") for m in candidates]

    # Fall back to zero similarity if the incoming message has no text
    # (e.g. a bare voice note / image) — sender/business/group boosts still apply.
    if query_text and any(t.strip() for t in corpus_texts):
        try:
            vectorizer = TfidfVectorizer(stop_words="english", min_df=1)
            matrix = vectorizer.fit_transform(corpus_texts + [query_text])
            sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
        except ValueError:
            sims = [0.0] * len(candidates)
    else:
        sims = [0.0] * len(candidates)

    scored = []
    sender = ctx.message.get("sender_user_id")
    business = ctx.message.get("business_id")
    group = ctx.message.get("group_id")

    for m, sim in zip(candidates, sims):
        same_sender = bool(sender) and m.get("sender_user_id") == sender
        same_business = bool(business) and m.get("business_id") == business
        same_group = bool(group) and m.get("group_id") == group
        boost = 0.0
        if same_sender:
            boost += 0.25
        if same_business:
            boost += 0.25
        if same_group:
            boost += 0.10
        score = float(sim) + boost
        if score <= 0.0:
            continue
        scored.append((score, m, sim, same_sender, same_business, same_group))

    scored.sort(key=lambda x: x[0], reverse=True)

    out = []
    for score, m, sim, same_sender, same_business, same_group in scored[:top_k]:
        out.append(EvidenceCandidate(
            message_id=m["message_id"],
            text=(m.get("message_text") or "")[:280],
            created_at=m.get("created_at", ""),
            similarity=round(float(sim), 3),
            same_sender=same_sender,
            same_business=same_business,
            same_group=same_group,
            reaction_summary=_reaction_summary(m["message_id"], ds),
        ))
    return out
