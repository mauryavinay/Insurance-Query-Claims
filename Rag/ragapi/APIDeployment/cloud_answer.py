from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_cloud_config() -> dict[str, str]:
    return {
        "url": os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"),
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    }


def generate_cloud_answer(query: str, context: str, timeout_seconds: float = 300) -> tuple[str, list[int]]:
    """Ask the configured Groq cloud model to rank sources and summarize two sources."""

    cloud = load_cloud_config()
    if not cloud["api_key"]:
        raise RuntimeError("Groq API key is missing")

    system_prompt = (
        "You are Claim Intelligence Assistant. Analyze all supplied policy sources. "
        "Select the two sources that are most relevant to the question. "
        "Return a concise Markdown answer based only on those two sources. "
        "Use 3-5 short bullets or 2-3 short sections. "
        "Do not invent policy terms, coverage, exclusions, deadlines, or claim decisions. "
        "Return valid JSON only in this exact format: "
        '{"selected_sources":[1,2],"summary":"..."}'
    )

    response = requests.post(
        cloud["url"],
        headers={
            "Authorization": f"Bearer {cloud['api_key']}",
            "Content-Type": "application/json",
        },
        json={
            "model": cloud["model"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Policy sources:\n{context}\n\nQuestion:\n{query}"},
            ],
            "temperature": 0.1,
            "max_completion_tokens": 500,
            "response_format": {"type": "json_object"},
        },
        timeout=timeout_seconds,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        error_text = response.text[:500] if hasattr(response, "text") else str(exc)
        raise RuntimeError(f"Groq cloud request failed ({response.status_code}): {error_text}") from exc

    payload: dict[str, Any] = response.json()
    raw_answer = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise RuntimeError("Groq did not return an answer")

    try:
        parsed = json.loads(raw_answer)
        summary = parsed["summary"]
        selected_sources = parsed["selected_sources"]
        if not isinstance(summary, str) or not isinstance(selected_sources, list):
            raise ValueError("Invalid Groq JSON")

        valid_indices = [
            int(index) for index in selected_sources
            if isinstance(index, int) and 1 <= int(index) <= 5
        ]
        valid_indices = list(dict.fromkeys(valid_indices))[:2]
        return summary.strip(), valid_indices
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return raw_answer.strip(), []


def generate_cloud_autosuggestions(query: str, answer: str, sources: list[Any] | None = None, timeout_seconds: float = 120) -> list[str]:
    cloud = load_cloud_config()
    if not cloud["api_key"]:
        return []

    source_context = ""
    if sources:
        source_context = "\n".join(
            f"- {getattr(source, 'document', '') or 'Unknown document'}: "
            f"{getattr(source, 'heading_path', '') or 'Policy source'}"
            for source in sources
        )

    try:
        response = requests.post(
            cloud["url"],
            headers={"Authorization": f"Bearer {cloud['api_key']}", "Content-Type": "application/json"},
            json={
                "model": cloud["model"],
                "messages": [
                    {"role": "system", "content": (
                        "Generate exactly three short follow-up questions for a claim intelligence chat. "
                        "Use the original question, final answer, and policy sources. "
                        "Do not repeat the original question or invent claims. "
                        'Return valid JSON only: {"suggestions":["Question one?","Question two?","Question three?"]}'
                    )},
                    {"role": "user", "content": f"Original question: {query}\n\nFinal answer:\n{answer}\nRelevant sources:\n{source_context or 'None'}"},
                ],
                "temperature": 0.1,
                "max_completion_tokens": 1024,
                "reasoning_effort": "low",
                "response_format": {"type": "json_object"},
            },
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        raw = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        if not isinstance(raw, str):
            return []

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            start = raw.find("{")
            end = raw.rfind("}")
            if start < 0 or end <= start:
                return []
            parsed = json.loads(raw[start:end + 1])

        suggestions = parsed.get("suggestions", []) if isinstance(parsed, dict) else []

        result: list[str] = []
        seen: set[str] = set()
        for item in suggestions:
            if not isinstance(item, str):
                continue
            text = " ".join(item.strip().split())
            if not text:
                continue
            if not text.endswith("?"):
                text += "?"
            if text.lower() in seen:
                continue
            seen.add(text.lower())
            result.append(text)
            if len(result) == 3:
                break
        return result
    except (requests.RequestException, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return []
