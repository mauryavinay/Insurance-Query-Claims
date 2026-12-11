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
INFERENCE_MAX_RETRIES = int(os.getenv("INFERENCE_MAX_RETRIES", "6"))
INFERENCE_MIN_WAIT_SECONDS = float(os.getenv("INFERENCE_MIN_WAIT_SECONDS", "5"))


def load_inference_config() -> dict[str, str]:
    base_url = os.getenv("DEEPINFRA_URL", "https://api.deepinfra.com/v1/openai")
    return {
        "url": f"{base_url.rstrip('/')}/chat/completions",
        "api_key": os.getenv("TestDeepInfraKey", ""),
        "model": os.getenv("DEEPINFRA_MODEL", "openai/gpt-oss-120b"),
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

    inference = load_inference_config()
    if not inference["api_key"]:
        missing.append("TestDeepInfraKey")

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


def _post_inference_with_retry(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    allow_json_validate_400: bool = False,
) -> requests.Response:
    last_error = ""
    for attempt in range(1, INFERENCE_MAX_RETRIES + 1):
        print(f"DeepInfra request attempt {attempt}/{INFERENCE_MAX_RETRIES}", flush=True)
        response = requests.post(url, headers=headers, json=payload, timeout=timeout_seconds)

        if response.status_code < 400:
            print(f"DeepInfra request succeeded on attempt {attempt}", flush=True)
            return response

        error_text = response.text[:1000] if hasattr(response, "text") else ""
        last_error = f"DeepInfra request failed ({response.status_code}): {error_text}"

        if allow_json_validate_400 and response.status_code == 400 and "json_validate_failed" in error_text:
            return response

        if response.status_code == 429 and "rate_limit_exceeded" in error_text:
            wait_seconds = _extract_retry_seconds(response, error_text)
            wait_seconds = max(wait_seconds, INFERENCE_MIN_WAIT_SECONDS)
            if attempt < INFERENCE_MAX_RETRIES:
                print(
                    f"DeepInfra rate limited on attempt {attempt}; waiting {wait_seconds:.1f}s before retry",
                    flush=True,
                )
                time.sleep(wait_seconds)
                continue

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise RuntimeError(last_error) from exc

    raise RuntimeError(last_error or "DeepInfra request failed after retries")


def generate_inference_answer(query: str, context: str, timeout_seconds: float = 300) -> tuple[str, list[int]]:
    inference = load_inference_config()

    system_prompt = (
        "You are Claim Intelligence Assistant. Analyze all supplied policy sources. "
        "Select the two sources that are most relevant and useful for answering the question. "
        "Then provide a concise Markdown summary based on those two sources. "
        "Use relevant headings such as '## Summary', '## Coverage', '## Exclusions', '## Key Conditions', or '## Action Required' only when applicable. "
        "Use 3-5 short bullet points under headings; do not write a long narrative. "
        "Do not repeat source text. Do not mention all five sources. "
        "If neither source answers the question sufficiently, say that it cannot be determined. "
        "Do not invent coverage, exclusions, deadlines, claim decisions, or policy terms. "
        "Return valid JSON only in this exact format: "
        '{"selected_sources":[1,2],"summary":"..."}'
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Policy sources:\n{context}\n\nQuestion:\n{query}"},
    ]

    headers = {
        "Authorization": f"Bearer {inference['api_key']}",
        "Content-Type": "application/json",
    }
    json_payload = {
        "model": inference["model"],
        "messages": messages,
        "temperature": 0.1,
        "max_completion_tokens": 500,
        "response_format": {"type": "json_object"},
    }

    response = _post_inference_with_retry(
        inference["url"],
        headers,
        json_payload,
        timeout_seconds,
        allow_json_validate_400=True,
    )

    # Fallback to non-JSON mode if the model fails JSON validation.
    if response.status_code == 400 and "json_validate_failed" in response.text:
        fallback_payload = {
            "model": inference["model"],
            "messages": messages,
            "temperature": 0.1,
            "max_completion_tokens": 700,
        }
        response = _post_inference_with_retry(
            inference["url"],
            headers,
            fallback_payload,
            timeout_seconds,
        )

    payload: dict[str, Any] = response.json()
    raw_answer = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise RuntimeError("DeepInfra did not return an answer")

    try:
        parsed = json.loads(raw_answer)
        summary = parsed["summary"]
        selected_sources = parsed["selected_sources"]
        if not isinstance(summary, str) or not isinstance(selected_sources, list):
            raise ValueError("Invalid DeepInfra JSON")

        valid_indices = [
            int(index)
            for index in selected_sources
            if isinstance(index, int) and 1 <= int(index) <= DEFAULT_TOP_K
        ]
        valid_indices = list(dict.fromkeys(valid_indices))[:2]
        return summary.strip(), valid_indices
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return raw_answer.strip(), []


def _normalize_answer_text(text: str) -> str:
    # Normalize common Unicode punctuation so CSV consumers render text consistently.
    replacements = {
        "\u2011": "-",  # non-breaking hyphen
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u202f": " ",  # narrow no-break space
        "\u00a0": " ",  # non-breaking space
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    normalized = text
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    return normalized


def _selected_retrieval_items(retrieved: list[dict[str, Any]], selected_sources: list[int]) -> list[dict[str, Any]]:
    if selected_sources:
        picked = [retrieved[index - 1] for index in selected_sources if 1 <= index <= len(retrieved)]
        if picked:
            return picked
    return retrieved[:2]


def _append_sources_to_answer(answer: str, retrieved: list[dict[str, Any]], selected_sources: list[int]) -> str:
    base_answer = _normalize_answer_text(answer.strip())
    if not base_answer:
        return base_answer

    selected_items = _selected_retrieval_items(retrieved, selected_sources)
    source_names: list[str] = []
    seen: set[str] = set()
    for item in selected_items:
        name = str(item.get("document_name") or "").strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        source_names.append(name)
        if len(source_names) == 3:
            break

    if not source_names:
        return base_answer

    if "sources:" in base_answer.lower():
        return base_answer

    return f"{base_answer}\n\nSources: {', '.join(source_names)}"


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

    valid_rows = [row for row in rows if (row.get("question") or "").strip()]
    total_queries = len(valid_rows)
    print(f"Starting evaluation run: {total_queries} queries to process", flush=True)

    outputs: list[dict[str, Any]] = []
    processed_count = 0
    success_count = 0
    error_count = 0

    for row in rows:
        question = (row.get("question") or "").strip()
        if not question:
            continue

        processed_count += 1
        row_id = row.get("id", "")
        print(
            f"[{processed_count}/{total_queries}] Executing query"
            f"{f' (id={row_id})' if row_id else ''}: {question[:120]}",
            flush=True,
        )

        try:
            retrieval_start = time.perf_counter()
            retrieved = retrieve_from_qdrant(question, top_k=top_k)
            retrieval_seconds = time.perf_counter() - retrieval_start
            print(
                f"[{processed_count}/{total_queries}] Retrieval completed in {retrieval_seconds:.2f}s",
                flush=True,
            )

            context = build_context(retrieved)

            answer_start = time.perf_counter()
            answer, selected_sources = generate_inference_answer(question, context)
            answer_seconds = time.perf_counter() - answer_start
            print(
                f"[{processed_count}/{total_queries}] Inference completed in {answer_seconds:.2f}s",
                flush=True,
            )

            final_answer = _append_sources_to_answer(answer, retrieved, selected_sources)
            success_count += 1
            print(
                f"[{processed_count}/{total_queries}] Response received"
                f" (sources_selected={len(selected_sources)}, retrieved={len(retrieved)})",
                flush=True,
            )
            outputs.append(
                row_to_output(
                    row,
                    retrieved,
                    final_answer,
                    selected_sources,
                    top_k=top_k,
                    processing_error="",
                )
            )
        except Exception as exc:
            error_count += 1
            print(f"[{processed_count}/{total_queries}] Failed: {exc}", flush=True)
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

    print(
        f"Completed evaluation run: processed={processed_count}, success={success_count}, errors={error_count}",
        flush=True,
    )
    print(f"Output written to: {output_csv}", flush=True)


if __name__ == "__main__":
    run_evaluation()
