"""Custom DSPy LM for Gemini via google-genai SDK.

Supports two modes:
1. Vertex AI (recommended for paid tier): Set GOOGLE_CLOUD_PROJECT + run `gcloud auth application-default login`
2. AI Studio (API key): Set GEMINI_API_KEY — subject to free-tier rate limits unless pay-as-you-go enabled

Vertex AI is preferred because it uses project billing directly (no separate free-tier quota).
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import dspy
from google import genai
from google.genai import types

log = logging.getLogger(__name__)


# OpenAI-compatible response objects (DSPy uses attribute access)
@dataclass
class _Message:
    role: str = "assistant"
    content: str = ""

@dataclass
class _Choice:
    index: int = 0
    message: _Message = field(default_factory=_Message)
    finish_reason: str = "stop"

class _Usage:
    """Usage object that supports dict() conversion like OpenAI's."""
    def __init__(self, prompt_tokens=0, completion_tokens=0, total_tokens=0,
                 cached_content_token_count=0):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens
        self.cached_content_token_count = cached_content_token_count

    def __iter__(self):
        yield "prompt_tokens", self.prompt_tokens
        yield "completion_tokens", self.completion_tokens
        yield "total_tokens", self.total_tokens
        yield "cached_content_token_count", self.cached_content_token_count

    def get(self, key, default=None):
        return getattr(self, key, default)

@dataclass
class _CompletionResponse:
    id: str = ""
    object: str = "chat.completion"
    model: str = ""
    choices: list[_Choice] = field(default_factory=list)
    usage: _Usage = field(default_factory=_Usage)


def create_gemini_lm(
    model: str = "gemini-2.5-flash-lite",
    api_key: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    thinking_level: str | None = None,
) -> dspy.BaseLM:
    """Create a DSPy LM backed by Gemini via google-genai SDK.

    Auth priority:
    1. Vertex AI: If GOOGLE_CLOUD_PROJECT is set, uses ADC (run `gcloud auth application-default login`)
    2. AI Studio: Falls back to GEMINI_API_KEY (subject to free-tier limits)

    Args:
        thinking_level: Gemini thinking depth — "none", "low", "medium", "high".
    """
    # Try Vertex AI first (pay-as-you-go, no free-tier quota issues)
    # Falls back to AI Studio API key if Vertex AI auth isn't available
    gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    gcp_location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    client = None

    if gcp_project:
        try:
            client = genai.Client(vertexai=True, project=gcp_project, location=gcp_location)
            # Test auth with a lightweight call
            client.models.get(model=model)
            log.info(f"Using Vertex AI endpoint (project={gcp_project}, location={gcp_location})")
        except Exception as e:
            log.warning(f"Vertex AI auth failed ({e}), falling back to API key")
            client = None

    if client is None:
        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "Set GOOGLE_CLOUD_PROJECT + run `gcloud auth application-default login` for Vertex AI, "
                "or set GEMINI_API_KEY for AI Studio"
            )
        log.info("Using AI Studio endpoint (API key auth)")
        client = genai.Client(api_key=api_key)

    # Build thinking config if requested
    _thinking_config = None
    if thinking_level:
        level_map = {
            "none": "MINIMAL",
            "minimal": "MINIMAL",
            "low": "LOW",
            "medium": "MEDIUM",
            "high": "HIGH",
        }
        level_str = level_map.get(thinking_level.lower(), thinking_level.upper())
        try:
            _thinking_config = types.ThinkingConfig(thinking_level=level_str)
            log.info(f"Gemini thinking enabled: {level_str}")
        except (AttributeError, TypeError) as e:
            log.warning(f"ThinkingConfig not available in google-genai SDK: {e}")

    class GeminiVertexLM(dspy.BaseLM):

        def __init__(self):
            super().__init__(
                model=f"vertex_ai/{model}",
                model_type="chat",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            self._client = client
            self._model_name = model
            self._thinking_config = _thinking_config

        def forward(self, prompt=None, messages=None, **kwargs):
            """Forward pass. Returns OpenAI-compatible response format."""
            contents = []
            system_instruction = None

            msgs = messages or []
            if prompt and not msgs:
                msgs = [{"role": "user", "content": prompt}]

            for msg in msgs:
                role = msg.get("role", "user")
                content = msg.get("content", "")

                if role == "system":
                    system_instruction = (system_instruction or "") + "\n" + content
                    continue

                genai_role = "model" if role == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=genai_role,
                        parts=[types.Part.from_text(text=str(content))]
                    )
                )

            # Fix consecutive same-role messages (Gemini requirement)
            contents = _fix_consecutive_roles(contents)

            if not contents:
                contents = [types.Content(role="user", parts=[types.Part.from_text(text="Respond.")])]

            config = types.GenerateContentConfig(
                max_output_tokens=kwargs.get("max_tokens", max_tokens),
                temperature=kwargs.get("temperature", temperature),
            )
            if system_instruction:
                config.system_instruction = system_instruction.strip()
            if self._thinking_config:
                config.thinking_config = self._thinking_config

            config.http_options = types.HttpOptions(timeout=120_000)  # 120s timeout
            response = self._client.models.generate_content(
                model=self._model_name,
                contents=contents,
                config=config,
            )

            text = response.text or ""

            # Extract real usage from Gemini response
            usage = _Usage()
            meta = getattr(response, "usage_metadata", None)
            if meta:
                usage = _Usage(
                    prompt_tokens=getattr(meta, "prompt_token_count", 0) or 0,
                    completion_tokens=getattr(meta, "candidates_token_count", 0) or 0,
                    total_tokens=getattr(meta, "total_token_count", 0) or 0,
                    cached_content_token_count=getattr(meta, "cached_content_token_count", 0) or 0,
                )
                if usage.cached_content_token_count > 0:
                    log.debug(
                        f"Gemini cache hit: {usage.cached_content_token_count}/{usage.prompt_tokens} "
                        f"prompt tokens cached ({100 * usage.cached_content_token_count / max(usage.prompt_tokens, 1):.0f}%)"
                    )

            # Return OpenAI-compatible response with attribute access
            return _CompletionResponse(
                id=f"gemini-{int(time.time())}",
                model=self.model,
                choices=[_Choice(
                    index=0,
                    message=_Message(role="assistant", content=text),
                    finish_reason="stop",
                )],
                usage=usage,
            )

    return GeminiVertexLM()


def _fix_consecutive_roles(contents):
    """Gemini requires alternating user/model roles."""
    if not contents:
        return contents

    fixed = [contents[0]]
    for c in contents[1:]:
        if c.role == fixed[-1].role:
            existing_text = fixed[-1].parts[0].text if fixed[-1].parts else ""
            new_text = c.parts[0].text if c.parts else ""
            fixed[-1] = types.Content(
                role=c.role,
                parts=[types.Part.from_text(text=existing_text + "\n" + new_text)]
            )
        else:
            fixed.append(c)

    if fixed and fixed[0].role != "user":
        fixed.insert(0, types.Content(
            role="user",
            parts=[types.Part.from_text(text="Please respond to the following.")]
        ))

    return fixed
