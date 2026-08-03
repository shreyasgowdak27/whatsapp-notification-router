"""
LLM client wrapper for the routing decision call. Supports two providers,
switched via the LLM_PROVIDER env var (default "gemini"):

- gemini: Google's Gemini API, which has a genuine ongoing free tier
  (Flash models, no credit card) -- the default so this pipeline can run
  at zero cost. Includes a rate limiter to stay under free-tier RPM caps.
- anthropic: Claude API (paid beyond the one-time signup trial credit).

Both paths share the same JSON parsing/validation and disk caching, so
the rest of the pipeline (router.py, main.py) is provider-agnostic.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time

from . import config
from .media_utils import encode_image_b64
from .retrieval import EvidenceCandidate

_client = None
_last_call_lock = threading.Lock()
_last_call_time = 0.0


def _throttle_for_free_tier():
    """Blocks just long enough to respect Gemini's free-tier RPM cap.
    Shared across threads via a lock so concurrent workers don't burst
    past the limit together."""
    global _last_call_time
    if config.LLM_PROVIDER != "gemini":
        return
    min_interval = 60.0 / max(1, config.GEMINI_FREE_TIER_RPM)
    with _last_call_lock:
        now = time.time()
        wait = (_last_call_time + min_interval) - now
        if wait > 0:
            time.sleep(wait)
        _last_call_time = time.time()


def _get_anthropic_client():
    global _client
    if _client is None:
        import anthropic
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it as an environment "
                "variable before running (see .env.example)."
            )
        _client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    return _client


def _get_gemini_client():
    global _client
    if _client is None:
        from google import genai
        if not config.GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a free key at "
                "https://aistudio.google.com/apikey and export it as an "
                "environment variable before running (see .env.example)."
            )
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _cache_path(message_id: str):
    # Include provider+model in the cache key so switching models never
    # silently serves you a different model's cached answer.
    model = config.ANTHROPIC_MODEL if config.LLM_PROVIDER == "anthropic" else config.GEMINI_MODEL
    safe_model = model.replace("/", "_")
    return config.CACHE_DIR / f"llm_{config.LLM_PROVIDER}_{safe_model}_{message_id}.json"


def _extract_json(text: str) -> dict:
    text = text.strip()
    # Strip accidental markdown code fences if the model adds them.
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {text[:200]!r}")
    return json.loads(match.group(0))


def _validate(parsed: dict, evidence: list[EvidenceCandidate]) -> dict:
    action = parsed.get("action")
    message_type = parsed.get("message_type")
    if action not in config.ACTIONS:
        action = "digest"
    if message_type not in config.MESSAGE_TYPES:
        message_type = "unknown"

    reason = str(parsed.get("reason") or "").strip() or "No reason provided by model."

    try:
        confidence = float(parsed.get("confidence"))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = max(0.0, min(1.0, confidence))

    valid_ids = {e.message_id for e in evidence}
    raw_ev = str(parsed.get("evidence_message_ids") or "none").strip()
    if raw_ev.lower() == "none" or not raw_ev:
        evidence_ids = "none"
    else:
        ids = [i.strip() for i in raw_ev.split(";") if i.strip()]
        kept = [i for i in ids if i in valid_ids]
        evidence_ids = ";".join(kept) if kept else "none"

    return {
        "action": action,
        "message_type": message_type,
        "reason": reason,
        "confidence": round(confidence, 2),
        "evidence_message_ids": evidence_ids,
    }


def _call_anthropic(system_prompt: str, user_prompt: str, image_path: str | None) -> str:
    content = [{"type": "text", "text": user_prompt}]
    if image_path:
        encoded = encode_image_b64(image_path)
        if encoded:
            data, media_type = encoded
            content.insert(0, {
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": data},
            })

    client = _get_anthropic_client()
    response = client.messages.create(
        model=config.ANTHROPIC_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        system=system_prompt,
        messages=[{"role": "user", "content": content}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def _call_gemini(system_prompt: str, user_prompt: str, image_path: str | None) -> str:
    from google.genai import types

    parts = [types.Part.from_text(text=user_prompt)]
    if image_path:
        encoded = encode_image_b64(image_path)
        if encoded:
            data_b64, media_type = encoded
            parts.insert(0, types.Part.from_bytes(data=base64.b64decode(data_b64), mime_type=media_type))

    client = _get_gemini_client()

    # This task legitimately classifies scam/phishing/spam text as part of
    # its job (that's the whole point of the router) -- default safety
    # thresholds can misfire on exactly the messages we most need routed
    # correctly, returning an empty response. Relax them for this
    # classification-only use case. Not every model/account combination
    # accepts custom safety_settings or thinking_config though (can 400),
    # so both are treated as optional and stripped progressively on error.
    safety_settings = [
        types.SafetySetting(category=cat, threshold="BLOCK_ONLY_HIGH")
        for cat in (
            "HARM_CATEGORY_HARASSMENT",
            "HARM_CATEGORY_HATE_SPEECH",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "HARM_CATEGORY_DANGEROUS_CONTENT",
        )
    ]

    last_exc = None
    include_thinking = True
    include_safety = True

    for attempt in range(5):
        _throttle_for_free_tier()

        gen_config_kwargs = dict(
            system_instruction=system_prompt,
            temperature=config.LLM_TEMPERATURE,
            max_output_tokens=config.LLM_MAX_TOKENS,
            response_mime_type="application/json",
        )
        if include_safety:
            gen_config_kwargs["safety_settings"] = safety_settings
        if include_thinking:
            # Newer Gemini models "think" by default, and those hidden
            # reasoning tokens draw from the same max_output_tokens budget
            # as the actual answer -- for a bounded classification task
            # like this, that can exhaust the budget before any JSON is
            # emitted at all. Disable it; this task doesn't need extended
            # reasoning. Some models/accounts reject this parameter (400),
            # so it's dropped after a failure and never retried.
            gen_config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

        try:
            response = client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=[types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(**gen_config_kwargs),
            )
            text = response.text
            if not text:
                # Empty response -- most often a safety block or MAX_TOKENS
                # cutoff. Surface *why* instead of a bare "no JSON found".
                reason = "empty response"
                try:
                    cand = response.candidates[0]
                    reason = f"finish_reason={cand.finish_reason}"
                    if getattr(cand, "safety_ratings", None):
                        blocked = [r for r in cand.safety_ratings if getattr(r, "blocked", False)]
                        if blocked:
                            reason += f", blocked_categories={[r.category for r in blocked]}"
                except Exception:
                    pass
                raise ValueError(f"Gemini returned no text ({reason})")
            return text
        except Exception as exc:
            last_exc = exc
            is_400 = "400" in str(exc) and "INVALID_ARGUMENT" in str(exc)
            is_rate_limit = "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)

            if is_400:
                # Progressive degradation: strip one optional parameter per
                # 400, so a parameter this model/account doesn't accept can
                # never permanently fail a message -- retry immediately
                # with a plainer request (no point backing off, the server
                # isn't busy, the request was just malformed for this model).
                if include_thinking:
                    include_thinking = False
                elif include_safety:
                    include_safety = False
                continue

            if attempt < 4:
                time.sleep((2 ** attempt) * (3 if is_rate_limit else 1))
            continue
    raise last_exc


def route_message(
    system_prompt: str,
    user_prompt: str,
    evidence: list[EvidenceCandidate],
    image_path: str | None = None,
    use_cache: bool = True,
    message_id: str | None = None,
) -> dict:
    cache_file = _cache_path(message_id) if message_id else None
    if use_cache and cache_file and cache_file.exists():
        return json.loads(cache_file.read_text())

    if config.LLM_PROVIDER == "anthropic":
        raw_text = _call_anthropic(system_prompt, user_prompt, image_path)
    else:
        raw_text = _call_gemini(system_prompt, user_prompt, image_path)

    try:
        parsed = _extract_json(raw_text)
        result = _validate(parsed, evidence)
    except Exception as exc:
        result = {
            "action": "digest",
            "message_type": "unknown",
            "reason": f"Model output could not be parsed ({exc.__class__.__name__}: {exc}); defaulted to safe digest.",
            "confidence": 0.3,
            "evidence_message_ids": "none",
        }

    if cache_file:
        cache_file.write_text(json.dumps(result))
    return result
