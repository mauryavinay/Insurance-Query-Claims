from __future__ import annotations

import json
import os
from typing import Any

import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:4b")


def generate_autosuggestions(
    question: str,
    answer: str,
    sources: list[Any] | None = None,
    timeout_seconds: float = 120,
) -> list[str]:
    """Ask the chat model for three relevant follow-up questions from the final answer."""

    source_context = ""
    if sources:
        source_context = "\n".join(
            f"- {getattr(source, 'document', '') or 'Unknown document'}: "
            f"{getattr(source, 'heading_path', '') or 'Policy source'}"
            for source in sources
        )

    system_prompt = (
        "You generate follow-up questions for a claim intelligence chat. "
        "Using the original question, final answer, and source names, suggest exactly three "
        "short, useful, relevant follow-up questions. "
        "Questions must be answerable from the claim/policy context. "
        "Do not repeat the original question or invent claims. "
        "Return valid JSON only in this exact format: "
        '{"suggestions":["Question one?","Question two?","Question three?"]}'
    )

    user_prompt = (
        f"Original question: {question}\n\n"
        f"Final answer:\n{answer}\n"
        f"Relevant sources:\n{source_context or 'No named sources'}"
    )

    try:
        response = requests.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={
                "model": CHAT_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "think": False,
                "format": "json",
                "options": {
                    "temperature": 0.1,
                    "num_ctx": 4096,
                    "num_predict": 180,
                },
            },
            timeout=timeout_seconds,
        )
        response.raise_for_status()
        content = response.json().get("message", {}).get("content", "")

        parsed = json.loads(content)
        raw_suggestions = parsed.get("suggestions", [])
        if not isinstance(raw_suggestions, list):
            return []

        suggestions: list[str] = []
        seen: set[str] = set()

        for item in raw_suggestions:
            if not isinstance(item, str):
                continue

            question_text = " ".join(item.strip().split())
            if not question_text:
                continue
            if not question_text.endswith("?"):
                question_text += "?"

            normalized = question_text.lower()
            if normalized in seen:
                continue

            seen.add(normalized)
            suggestions.append(question_text)
            if len(suggestions) == 3:
                break

        return suggestions
    except (requests.RequestException, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return []
