"""
Orchestrates one message end-to-end: build context -> retrieve evidence ->
handle media (image / voice) -> prompt -> LLM call -> validated result.
"""
from __future__ import annotations

from . import llm_client, prompts
from .data_loader import Dataset, build_context
from .media_utils import transcribe_voice_note
from .retrieval import retrieve_evidence


def route_one(msg: dict, ds: Dataset, system_prompt: str, use_cache: bool = True) -> dict:
    ctx = build_context(msg, ds)
    evidence = retrieve_evidence(ctx, ds)

    voice_transcript = None
    if ctx.voice_note_path:
        voice_transcript = transcribe_voice_note(ctx.voice_note_path)

    user_prompt = prompts.build_user_prompt(ctx, evidence, voice_transcript)

    result = llm_client.route_message(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        evidence=evidence,
        image_path=ctx.image_path,
        use_cache=use_cache,
        message_id=msg["message_id"],
    )
    result["message_id"] = msg["message_id"]
    return result
