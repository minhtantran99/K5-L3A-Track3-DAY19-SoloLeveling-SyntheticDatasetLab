"""LLM client supporting Google GenAI SDK (Gemini / Gemma) and OpenAI-compatible endpoints."""

from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
import httpx

SYSTEM_PROMPT = (
    "You are an exact grid logistics planner. "
    "Think step-by-step concisely (under 200 words) about coordinates, battery budget, "
    "carry capacity, charging stations, and package deadlines. "
    "Then output ONE final executable block starting with 'PLAN:' on its own new line, "
    "followed by exact valid actions one per line, ending with 'FINISH'. "
    "Do not repeat the PLAN block."
)


@dataclass
class GenerationResult:
    text: str
    model: str
    temperature: float
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    error: str | None = None


def load_llm_env(env_file: str | None = None) -> tuple[str, str]:
    """Load API key and optional OpenAI-compatible base URL from env or env_file."""
    if env_file:
        load_dotenv(env_file, override=False)
    else:
        load_dotenv(override=False)

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    base_url = os.getenv("OPENAI_BASE_URL") or ""
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY or OPENAI_API_KEY. Set it in .env or environment."
        )
    return api_key, base_url


def _is_google_model(model: str, base_url: str) -> bool:
    ml = model.lower()
    if ml.startswith(("gemini-", "gemma-")):
        return True
    return "generativelanguage.googleapis.com" in base_url


def call_chat_completion(
    prompt: str,
    *,
    model: str,
    temperature: float,
    api_key: str,
    base_url: str = "",
    max_tokens: int = 2048,
    timeout_s: float = 60.0,
    max_retries: int = 4,
) -> GenerationResult:
    """Generate a response via Google GenAI SDK (for Gemini/Gemma) or OpenAI-compatible HTTP."""
    if _is_google_model(model, base_url):
        return _call_google_genai(
            prompt,
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_tokens=max_tokens,
            max_retries=max_retries,
        )
    return _call_openai_compat(
        prompt,
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )


def _call_google_genai(
    prompt: str,
    *,
    model: str,
    temperature: float,
    api_key: str,
    max_tokens: int,
    max_retries: int,
) -> GenerationResult:
    client = genai.Client(api_key=api_key)
    cfg_kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": temperature,
        "max_output_tokens": max(max_tokens, 4096),
    }
    if "gemini-" in model.lower():
        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=1024)
    cfg = types.GenerateContentConfig(**cfg_kwargs)
    last_err = ""
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=cfg,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            usage = getattr(resp, "usage_metadata", None)
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            return GenerationResult(
                text=resp.text or "",
                model=model,
                temperature=temperature,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=latency_ms,
                error=None,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            # Do not retry permanent 400/401/403/404 client errors
            if any(code in last_err for code in ("400", "401", "403", "404")):
                break
            if "429" in last_err or "RESOURCE_EXHAUSTED" in last_err:
                time.sleep(38.0)
            else:
                time.sleep(min(2.0 * (2**attempt), 15.0))

    return GenerationResult(
        text="",
        model=model,
        temperature=temperature,
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=0,
        error=last_err,
    )


def _call_openai_compat(
    prompt: str,
    *,
    model: str,
    temperature: float,
    api_key: str,
    base_url: str,
    max_tokens: int,
    timeout_s: float,
    max_retries: int,
) -> GenerationResult:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }

    last_err = ""
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=timeout_s)
            latency_ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(min(2.0 * (2**attempt), 15.0))
                continue
            if 400 <= resp.status_code < 500:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                break
            resp.raise_for_status()
            data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            return GenerationResult(
                text=content,
                model=model,
                temperature=temperature,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                latency_ms=latency_ms,
                error=None,
            )
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            time.sleep(min(2.0 * (2**attempt), 15.0))

    return GenerationResult(
        text="",
        model=model,
        temperature=temperature,
        prompt_tokens=0,
        completion_tokens=0,
        latency_ms=0,
        error=last_err,
    )
