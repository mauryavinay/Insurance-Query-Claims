from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
from qdrant_client import QdrantClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = PROJECT_ROOT / "Evaluation" / "EvaluationDataset" / "rag_eval_50_qa.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "Evaluation" / "EvaluationRetAndAns" / "rag_eval_retrieval_and_answer.csv"
DEFAULT_TOP_K = 5


CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_AI_TOKEN = os.getenv("CLOUDFLARE_AI_TOKEN") or os.getenv("CLOUDFLARE_AUTH_TOKEN")
CLOUDFLARE_BGE_M3_URL = os.getenv(
    "CLOUDFLARE_BGE_M3_URL",
    f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/baai/bge-m3",
)

QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "acko_policy_chunks")
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "6"))
GROQ_MIN_WAIT_SECONDS = float(os.getenv("GROQ_MIN_WAIT_SECONDS", "60"))


def load_groq_config() -> dict[str, str]:
    return {
        "url": os.getenv("GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"),
        "api_key": os.getenv("GROQ_API_KEY", ""),
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    }


def require_config() -> None:
    missing: list[str] = []
    if not CLOUDFLARE_ACCOUNT_ID:
        missing.append("CLOUDFLARE_ACCOUNT_ID")
    if not CLOUDFLARE_AI_TOKEN:
        missing.append("CLOUDFLARE_AI_TOKEN or CLOUDFLARE_AUTH_TOKEN")
    if not QDRANT_URL:
        missing.append("QDRANT_URL")
    if not QDRANT_API_KEY:
        missing.append("QDRANT_API_KEY")

    groq = load_groq_config()
    if not groq["api_key"]:
        missing.append("GROQ_API_KEY")

    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


def get_cloudflare_embedding(text: str, timeout_seconds: float = 120) -> list[float]:
    response = requests.post(
        CLOUDFLARE_BGE_M3_URL,
        headers={
            "Authorization": f"Bearer {CLOUDFLARE_AI_TOKEN}",
            "Content-Type": "application/json",
        },
        json={"text": [text]},
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()

    if not payload.get("success"):
        raise RuntimeError(f"Cloudflare AI failed: {payload.get('errors')}")

    result = payload.get("result")
    if isinstance(result, dict):
        embedding = result.get("data")
        if isinstance(embedding, list) and embedding:
            embedding = embedding[0]
    else:
        embedding = None

    if not isinstance(embedding, list) or not embedding or not all(isinstance(v, (int, float)) for v in embedding):
        raise RuntimeError("Cloudflare BGE-M3 did not return a valid embedding")

    return [float(v) for v in embedding]


def retrieve_from_qdrant(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
    query_embedding = get_cloudflare_embedding(query)
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    points = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_embedding,
        limit=max(1, top_k),
        with_payload=True,
    ).points

    results: list[dict[str, Any]] = []
    for point in points:
        payload = dict(point.payload or {})
        score = float(point.score)
        results.append(
            {
                "text": str(payload.get("text", "")),
                "document_name": payload.get("document_name"),
                "policy_id": payload.get("policy_id"),
                "insurer": payload.get("insurer"),
                "heading_path": payload.get("heading_path"),
                "page": payload.get("page"),
                "similarity": round(max(0.0, score), 6),
            }
        )
    return results


def build_context(retrieved: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for index, item in enumerate(retrieved, start=1):
        heading = item.get("heading_path") or item.get("policy_id") or "Source"
        sections.append(
            f"Source {index}\n"
            f"Policy: {item.get('policy_id') or 'Unknown'}\n"
            f"Section: {heading}\n"
            f"Page: {item.get('page') if item.get('page') is not None else 'Unknown'}\n"
            f"Text: {str(item.get('text') or '')[:900]}"
        )
    return "\n\n".join(sections)


def _extract_retry_seconds(response: requests.Response, error_text: str) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return max(float(retry_after), 1.0)
        except ValueError:
            pass

    match = re.search(r"Please try again in\s*([0-9]+(?:\.[0-9]+)?)s", error_text)
    if match:
        try:
            return max(float(match.group(1)), 1.0)
        except ValueError:
            pass

    return 1.0


def _post_groq_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    allow_json_validate_400: bool = False,
) -> requests.Response:
    last_error = ""
    for attempt in range(1, GROQ_MAX_RETRIES + 1):
        response = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds)

        if response.status_code < 400:
            return response

        error_text = response.text[:1000] if hasattr(response, "text") else ""
        last_error = f"Groq cloud request failed ({response.status_code}): {error_text}"

        if allow_json_validate_400 and response.status_code == 400 and "json_validate_failed" in error_text:
            return response

        if response.status_code == 429 and "rate_limit_exceeded" in error_text:
            wait_seconds = _extract_retry_seconds(response, error_text)
            wait_seconds = max(wait_seconds, GROQ_MIN_WAIT_SECONDS)
            if attempt < GROQ_MAX_RETRIES:
                time.sleep(wait_seconds)
                continue

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise RuntimeError(last_error) from exc

    raise RuntimeError(last_error or "Groq cloud request failed after retries")


def generate_groq_answer(query: str, context: str, timeout_seconds: float = 300) -> tuple[str, list[int]]:
    groq = load_groq_config()

    system_prompt = (
        "You are Claim Intelligence Assistant. Analyze all supplied policy sources. "
        "Select the two sources that are most relevant to the question. "
        "Return a concise Markdown answer based only on those two sources. "
        "Use 3-5 short bullets or 2-3 short sections. "
        "Do not invent policy terms, coverage, exclusions, deadlines, or claim decisions. "
        "Return valid JSON only in this exact format: "
        '{"selected_sources":[1,2],"summary":"..."}'
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Policy sources:\n{context}\n\nQuestion:\n{query}"},
    ]

    headers = {
        "Authorization": f"Bearer {groq['api_key']}",
        "Content-Type": "application/json",
    }
    json_payload = {
        "model": groq["model"],
        "messages": messages,
        "temperature": 0.1,
        "max_completion_tokens": 500,
        "response_format": {"type": "json_object"},
    }

    response = _post_groq_with_retry(
        groq["url"],
        headers,
        json_payload,
        timeout_seconds,
        allow_json_validate_400=True,
    )

    # Fallback to non-JSON mode if the model fails JSON validation.
    if response.status_code == 400 and "json_validate_failed" in response.text:
        fallback_payload = {
            "model": groq["model"],
            "messages": messages,
            "temperature": 0.1,
            "max_completion_tokens": 700,
        }
        response = _post_groq_with_retry(
            groq["url"],
            headers,
            fallback_payload,
            timeout_seconds,
        )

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
            int(index)
            for index in selected_sources
            if isinstance(index, int) and 1 <= int(index) <= DEFAULT_TOP_K
        ]
        valid_indices = list(dict.fromkeys(valid_indices))[:2]
        return summary.strip(), valid_indices
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return raw_answer.strip(), []


def row_to_output(
    row: dict[str, str],
    retrieved: list[dict[str, Any]],
    generated_answer: str,
    selected_sources: list[int],
    top_k: int,
    processing_error: str = "",
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "id": row.get("id", ""),
        "question": row.get("question", ""),
        "ground_truth_answer": row.get("answer", ""),
        "related_pdf": row.get("related_pdf", ""),
        "reference_section": row.get("reference_section", ""),
        "selected_source_indices": "|".join(str(i) for i in selected_sources),
        "generated_answer": generated_answer,
        "processing_error": processing_error,
    }

    for i in range(1, top_k + 1):
        item = retrieved[i - 1] if i - 1 < len(retrieved) else {}
        output[f"retrieval_{i}_document_name"] = item.get("document_name", "")
        output[f"retrieval_{i}_policy_id"] = item.get("policy_id", "")
        output[f"retrieval_{i}_insurer"] = item.get("insurer", "")
        output[f"retrieval_{i}_heading_path"] = item.get("heading_path", "")
        output[f"retrieval_{i}_page"] = item.get("page", "")
        output[f"retrieval_{i}_similarity"] = item.get("similarity", "")
        output[f"retrieval_{i}_text"] = item.get("text", "")

    return output


def run_evaluation(input_csv: Path = DEFAULT_INPUT_CSV, output_csv: Path = DEFAULT_OUTPUT_CSV, top_k: int = DEFAULT_TOP_K) -> None:
    require_config()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with input_csv.open("r", encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        rows = list(reader)

    outputs: list[dict[str, Any]] = []
    for row in rows:
        question = (row.get("question") or "").strip()
        if not question:
            continue

        try:
            retrieved = retrieve_from_qdrant(question, top_k=top_k)
            context = build_context(retrieved)
            answer, selected_sources = generate_groq_answer(question, context)
            outputs.append(
                row_to_output(
                    row,
                    retrieved,
                    answer,
                    selected_sources,
                    top_k=top_k,
                    processing_error="",
                )
            )
        except Exception as exc:
            outputs.append(
                row_to_output(
                    row,
                    [],
                    "",
                    [],
                    top_k=top_k,
                    processing_error=str(exc),
                )
            )

    # Keep one stable schema by deriving columns from the first output row.
    if not outputs:
        raise RuntimeError("No valid question rows were found in the input CSV")

    fieldnames = list(outputs[0].keys())
    with output_csv.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(outputs)


if __name__ == "__main__":
    run_evaluation()
