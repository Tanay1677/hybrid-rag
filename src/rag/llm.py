"""Free-tier LLM calls (Gemini generator, Groq judge) through the OpenAI-compatible API, cached on disk."""
import functools
import hashlib
import json
import logging
import os

from rag.config import CONFIG, ROOT

log = logging.getLogger(__name__)
G = CONFIG["generation"]


@functools.cache
def _client(base_url: str, key_env: str):
    from openai import OpenAI, OpenAIError
    if not os.environ.get(key_env):
        raise OpenAIError(f"{key_env} is not set (see .env.example)")  # the API maps OpenAIError to 503
    # The SDK retries 429s honouring retry-after. shortcut: no client-side pacing; add it if F6 runs keep hitting TPM limits.
    return OpenAI(base_url=base_url, api_key=os.environ[key_env], max_retries=5)


def _cache_path(m: dict, system: str, user: str, schema: dict):
    key = json.dumps([m["model"], m["base_url"], m["effort"], G["max_tokens"], system, user, schema], sort_keys=True)
    return ROOT / G["cache_dir"] / f"{hashlib.sha256(key.encode()).hexdigest()}.json"


def llm(role: str, system: str, user: str, schema: dict, client=None) -> tuple[dict | None, dict]:
    """role: "generator" | "judge" (a key under config models). Returns (parsed JSON or None, usage)."""
    m = CONFIG["models"][role]
    path = _cache_path(m, system, user, schema)
    if path.exists():
        hit = json.loads(path.read_text())
        return hit["out"], {**hit["usage"], "cached": True}

    r = (client or _client(m["base_url"], m["key_env"])).chat.completions.create(
        model=m["model"], max_tokens=G["max_tokens"], reasoning_effort=m["effort"],
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema", "json_schema": {"name": role, "strict": True, "schema": schema}})
    usage = {"model": m["model"], "input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens,
             "cached": False}
    choice = r.choices[0]
    try:
        if choice.finish_reason != "stop":  # "length" or "content_filter": no usable JSON
            raise ValueError(choice.finish_reason)
        out = json.loads(choice.message.content)
    except (ValueError, TypeError) as e:
        log.warning("%s returned no usable JSON (%s)", m["model"], e)
        return None, usage  # failures aren't cached, so a later run retries them
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"out": out, "usage": usage}))
    return out, usage
