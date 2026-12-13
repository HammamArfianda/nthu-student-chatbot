"""Talk to the language model. Two options, picked with LLM_PROVIDER:

- "ollama": a free model running on your own laptop (install https://ollama.com,
  then `ollama pull qwen2.5:3b`). No API key, nothing leaves your machine.
- "gemini": Google's cloud model. Needs GEMINI_API_KEY in your .env file.
"""

from . import config


def generate(system: str, user: str) -> str:
    provider = config.LLM_PROVIDER.lower()
    if provider == "ollama":
        return _ollama(system, user)
    if provider == "gemini":
        return _gemini(system, user)
    raise ValueError(f"Unknown LLM_PROVIDER {config.LLM_PROVIDER!r}: use 'ollama' or 'gemini'")


def _ollama(system: str, user: str) -> str:
    import ollama

    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options={"temperature": 0.1},  # low temperature = fewer creative guesses
    )
    return response["message"]["content"].strip()


def _gemini(system: str, user: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=user,
        config=types.GenerateContentConfig(system_instruction=system, temperature=0.1),
    )
    return (response.text or "").strip()
