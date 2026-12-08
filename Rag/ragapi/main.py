from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import chromadb
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

try:
    from .autosuggestion import generate_autosuggestions
except ImportError:
    from autosuggestion import generate_autosuggestions

try:
    from .cloud_answer import generate_cloud_answer, generate_cloud_autosuggestions
except ImportError:
    from cloud_answer import generate_cloud_answer, generate_cloud_autosuggestions

CHROMA_PATH = Path(__file__).resolve().parents[2] / "Rag" / "chromadb"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_AI_TOKEN = os.getenv("CLOUDFLARE_AI_TOKEN") or os.getenv("CLOUDFLARE_AUTH_TOKEN")
CLOUDFLARE_BGE_M3_URL = os.getenv(
    "CLOUDFLARE_BGE_M3_URL",
    f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/baai/bge-m3",
)
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:4b")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "acko_policy_chunks")


def load_qdrant_config() -> tuple[str, str]:
    return os.getenv("QDRANT_URL", ""), os.getenv("QDRANT_API_KEY", "")


QDRANT_URL, QDRANT_API_KEY = load_qdrant_config()
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", COLLECTION_NAME)
DEFAULT_ENVIRONMENT: Literal["dev", "test"] = "dev"


app = FastAPI(title="Claim Intelligence RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:4200",
                   "http://localhost:4200",
                   "https://agreeable-flower-09dd69a00.3.azurestaticapps.net"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    result_count: int = Field(default=5, ge=1, le=20)
    environment: Literal["dev", "test"] = DEFAULT_ENVIRONMENT


class Source(BaseModel):
    document: str | None = None
    policy_id: str | None = None
    insurer: str | None = None
    heading_path: str | None = None
    page: int | str | None = None
    text: str
    similarity: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    suggestions: list[str] = []
    model_used: str


class AutoSuggestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    answer: str = Field(..., min_length=1, max_length=10000)
    sources: list[Source] = []
    environment: Literal["dev", "test"] = DEFAULT_ENVIRONMENT


class AutoSuggestionResponse(BaseModel):
    suggestions: list[str] = []


def get_embedding(text: str, environment: Literal["dev", "test"] = "dev") -> list[float]:
    if environment == "test":
        if not CLOUDFLARE_ACCOUNT_ID:
            raise RuntimeError("Cloudflare account ID is missing")
        if not CLOUDFLARE_AI_TOKEN:
            raise RuntimeError("Cloudflare AI token is missing")

        response = requests.post(
            CLOUDFLARE_BGE_M3_URL,
            headers={
                "Authorization": f"Bearer {CLOUDFLARE_AI_TOKEN}",
                "Content-Type": "application/json",
            },
            json={"text": [text]},
            timeout=120,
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

        if not isinstance(embedding, list) or not embedding or not all(
            isinstance(value, (int, float)) for value in embedding
        ):
            raise RuntimeError("Cloudflare BGE-M3 did not return a valid embedding")
        return [float(value) for value in embedding]

    response = requests.post(
        f"{OLLAMA_URL.rstrip('/')}/api/embed",
        json={"model": EMBEDDING_MODEL, "input": [text]},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    embeddings = payload.get("embeddings")
    if not embeddings:
        raise RuntimeError("Ollama did not return an embedding")
    return embeddings[0]


def retrieve(query: str, result_count: int, environment: Literal["dev", "test"] = "dev") -> tuple[list[str], list[dict[str, Any]], list[float]]:
    query_embedding = get_embedding(query, environment)

    if environment == "test":
        if not QDRANT_URL or not QDRANT_API_KEY:
            raise RuntimeError("Qdrant Cloud configuration is missing")
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        results = client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_embedding,
            limit=min(result_count, 20),
            with_payload=True,
        ).points

        documents = [str(point.payload.get("text", "")) for point in results]
        metadatas = [dict(point.payload or {}) for point in results]
        distances = [max(0.0, 1.0 - float(point.score)) for point in results]
        return documents, metadatas, distances

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(result_count, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return documents, metadatas, distances


def build_context(documents: list[str], metadatas: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for index, (document, metadata) in enumerate(zip(documents, metadatas), start=1):
        heading = metadata.get("heading_path") or metadata.get("policy_id") or "Source"
        page = metadata.get("page")
        policy_id = metadata.get("policy_id")
        sections.append(
            f"Source {index}\n"
            f"Policy: {policy_id or 'Unknown'}\n"
            f"Section: {heading}\n"
            f"Page: {page if page is not None else 'Unknown'}\n"
            f"Text: {document[:900]}"
        )
    return "\n\n".join(sections)


def generate_answer(query: str, context: str) -> tuple[str, list[int]]:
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
    user_prompt = f"Policy sources:\n{context}\n\nQuestion:\n{query}"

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
                "num_predict": 280,
            },
        },
        timeout=300,
    )
    response.raise_for_status()
    payload = response.json()
    raw_answer = payload.get("message", {}).get("content")
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        raise RuntimeError("Ollama did not return an answer")

    try:
        parsed = json.loads(raw_answer)
        summary = parsed["summary"]
        selected_sources = parsed["selected_sources"]
        if not isinstance(summary, str) or not isinstance(selected_sources, list):
            raise ValueError("Invalid model JSON")
        valid_indices = [
            int(index) for index in selected_sources
            if isinstance(index, int) and 1 <= int(index) <= 5
        ]
        valid_indices = list(dict.fromkeys(valid_indices))[:2]
        return summary.strip(), valid_indices
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return raw_answer.strip(), []


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        requests.get(f"{OLLAMA_URL.rstrip('/')}/api/tags", timeout=5).raise_for_status()
        dev_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        dev_collection = dev_client.get_collection(name=COLLECTION_NAME)

        test_status = "not_configured"
        test_documents = 0
        if QDRANT_URL and QDRANT_API_KEY:
            test_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
            test_documents = test_client.count(QDRANT_COLLECTION, exact=True).count
            test_status = "connected"

        return {
            "status": "ok",
            "default_environment": DEFAULT_ENVIRONMENT,
            "dev": {"collection": COLLECTION_NAME, "documents": dev_collection.count()},
            "test": {"collection": QDRANT_COLLECTION, "documents": test_documents, "status": test_status},
            "model": CHAT_MODEL,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    try:
        documents, metadatas, distances = retrieve(request.query.strip(), request.result_count, request.environment)
        if not documents:
            model_used = "openai/gpt-oss-120b" if request.environment == "test" else CHAT_MODEL
            return ChatResponse(
                answer="I could not find relevant information in the claim policy corpus.",
                sources=[],
                model_used=model_used,
            )

        context = build_context(documents, metadatas)
        if request.environment == "test":
            answer, selected_indices = generate_cloud_answer(request.query.strip(), context)
        else:
            answer, selected_indices = generate_answer(request.query.strip(), context)

        if selected_indices:
            response_documents = [documents[index - 1] for index in selected_indices if index <= len(documents)]
            response_metadatas = [metadatas[index - 1] for index in selected_indices if index <= len(metadatas)]
            response_distances = [distances[index - 1] for index in selected_indices if index <= len(distances)]
        else:
            response_documents = documents[:2]
            response_metadatas = metadatas[:2]
            response_distances = distances[:2]

        sources = []
        for document, metadata, distance in zip(response_documents, response_metadatas, response_distances):
            sources.append(Source(
                document=metadata.get("document_name"),
                policy_id=metadata.get("policy_id") or metadata.get("heading_path"),
                insurer=metadata.get("insurer"),
                heading_path=metadata.get("heading_path"),
                page=metadata.get("page"),
                text=document,
                similarity=round(max(0.0, 1.0 - float(distance)), 4),
            ))

        # Generate follow-up suggestions from the final answer and selected sources
        model_used = "openai/gpt-oss-120b" if request.environment == "test" else CHAT_MODEL
        return ChatResponse(
            answer=answer,
            sources=sources,
            suggestions=[],
            model_used=model_used,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Ollama or retrieval service failed: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"Cloud or embedding service failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/autosuggest", response_model=AutoSuggestionResponse)
def autosuggest(request: AutoSuggestionRequest) -> AutoSuggestionResponse:
    try:
        # Use the same logic as in the /chat endpoint to generate suggestions
        documents, metadatas, distances = retrieve(request.question.strip(), 5, "dev")
        if not documents:
            return AutoSuggestionResponse(suggestions=[])

        context = build_context(documents, metadatas)
        answer, selected_indices = generate_answer(request.question.strip(), context)

        sources = [
            Source(
                document=metadata.get("document_name"),
                policy_id=metadata.get("policy_id") or metadata.get("heading_path"),
                insurer=metadata.get("insurer"),
                heading_path=metadata.get("heading_path"),
                page=metadata.get("page"),
                text=document,
                similarity=round(max(0.0, 1.0 - float(distance)), 4),
            )
            for document, metadata, distance in zip(documents, metadatas, distances)
        ]

        suggestions = generate_autosuggestions(
            question=request.question.strip(),
            answer=answer,
            sources=sources,
        )

        return AutoSuggestionResponse(suggestions=suggestions)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Ollama or retrieval service failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/autosuggestions", response_model=AutoSuggestionResponse)
def autosuggestions(request: AutoSuggestionRequest) -> AutoSuggestionResponse:
    try:
        if request.environment == "test":
            suggestions = generate_cloud_autosuggestions(
                request.question,
                request.answer,
                request.sources,
            )
        else:
            suggestions = generate_autosuggestions(
                request.question,
                request.answer,
                request.sources,
            )
        return AutoSuggestionResponse(suggestions=suggestions)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Autosuggestion model failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
