"""Optional LLM hook.

The agent is deterministic by default: routing, retrieval, stock checks and
shortlist maths are code, not model output, so it runs with no API key and
every decision is reproducible. If OPENAI_API_KEY is set, an LLM may be used
only to rephrase the final answer; it can never change tool calls, prices,
or quantities. Any failure falls back to the deterministic text.
"""
import json, os, urllib.request

def maybe_rephrase(text: str) -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return text
    try:
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps({
                "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                "messages": [
                    {"role": "system", "content":
                     "Rephrase briefly. Keep every product id, price, quantity "
                     "and total exactly as given."},
                    {"role": "user", "content": text}],
            }).encode(),
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    except Exception:
        return text
