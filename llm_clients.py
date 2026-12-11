"""
Small wrappers around the OpenAI (ChatGPT) and Google Gemini APIs.

Each function takes a prompt and returns a dict:
    {"text": <answer>, "seconds": <time taken>, "error": <message or None>}

Model names change often. The defaults below were current in December 2026;
you can change them in the app's sidebar or in the .env file.
"""
import time

DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"     # cheaper alternative: gpt-6-luna
DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"  # cheaper alternative: gemini-3.5-flash-lite
REQUEST_TIMEOUT_SECONDS = 45


def _result(text="", seconds=0.0, error=None):
    return {"text": text, "seconds": round(seconds, 2), "error": error}


def _answer(provider, text, start):
    if text and text.strip():
        return _result(text.strip(), time.monotonic() - start)
    return _result(seconds=time.monotonic() - start,
                   error=f"{provider} returned no usable text. Try a different prompt or model.")


def _api_error(provider, exc, start):
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    error_type = type(exc).__name__
    if status == 429 and getattr(exc, "code", None) == "insufficient_quota":
        message = "API quota is exhausted. Check your provider account's quota or use Demo mode."
    elif status == 429:
        message = "Rate or quota limit reached. Check your quota or wait and retry with one parallel request."
    elif status in (401, 403) or (status == 400 and getattr(exc, "status", None) == "INVALID_ARGUMENT"
                                   and "API_KEY_INVALID" in str(exc)):
        message = "Check the API key and whether its project has access to this model."
    elif status == 404:
        message = "Model unavailable. Check the model ID and your project's access."
    elif status in (400, 413, 422):
        message = "Request rejected. Check the model ID and try a shorter text-based PDF."
    elif status in (408, 504) or "Timeout" in error_type:
        message = "Request timed out. Try a shorter paper or retry in a moment."
    elif isinstance(status, int) and status >= 500:
        message = "The provider is temporarily unavailable. Retry in a moment."
    elif "Connection" in error_type or "Network" in error_type or "Connect" in error_type:
        message = "Could not connect. Check your internet access and retry."
    elif isinstance(exc, ImportError):
        message = "The provider SDK is missing or incompatible. Install requirements.txt and restart the app."
    else:
        message = f"Request failed ({error_type}). Try again and check the model settings."
    return _result(seconds=time.monotonic() - start, error=f"{provider}: {message}")


def call_openai(prompt: str, api_key: str, model: str, system: str) -> dict:
    """Send one prompt to OpenAI using the Responses API."""
    start = time.monotonic()
    try:
        from openai import OpenAI

        with OpenAI(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0) as client:
            response = client.responses.create(model=model, instructions=system, input=prompt)
        return _answer("ChatGPT", response.output_text, start)
    except Exception as exc:
        return _api_error("ChatGPT", exc, start)


def call_gemini(prompt: str, api_key: str, model: str, system: str) -> dict:
    """Send one prompt to Gemini using the google-genai SDK."""
    start = time.monotonic()
    try:
        from google import genai
        from google.genai import types

        with genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
        ) as client:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system),
            )
        return _answer("Gemini", response.text, start)
    except Exception as exc:
        return _api_error("Gemini", exc, start)


def call_demo(prompt: str, provider: str) -> dict:
    """Fake answers so the app can be tried without API keys (no cost)."""
    time.sleep(0.2)
    instruction = prompt.split("PAPER>>>")[-1].strip()
    if "Question:" in instruction or "Answer this question" in instruction:
        if "ONLY the attached paper" in instruction:
            text = f"[DEMO {provider}] Not stated in the paper."
        else:
            text = f"[DEMO {provider}] This is a sample answer generated without calling any API."
    else:
        text = (
            f"[DEMO {provider}] This is a sample summary. Turn off Demo mode and add "
            "your API keys to get real model outputs."
        )
    return _result(text, 0.2)


def ask(provider: str, prompt: str, settings: dict, system: str) -> dict:
    """Route one prompt to the right provider ('ChatGPT' or 'Gemini')."""
    if settings.get("demo"):
        return call_demo(prompt, provider)
    if provider == "ChatGPT":
        if not settings.get("openai_key", "").strip():
            return _result(error="No OpenAI API key provided.")
        return call_openai(prompt, settings["openai_key"].strip(), settings["openai_model"].strip(), system)
    if provider == "Gemini":
        if not settings.get("gemini_key", "").strip():
            return _result(error="No Gemini API key provided.")
        return call_gemini(prompt, settings["gemini_key"].strip(), settings["gemini_model"].strip(), system)
    return _result(error=f"Unknown provider: {provider}")
