from __future__ import annotations

import argparse
import csv
import sys
import types
from pathlib import Path
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings

# Compatibility shim: some ragas builds import this optional module unconditionally.
if "langchain_community.chat_models.vertexai" not in sys.modules:
    shim = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:  # pragma: no cover
        pass

    shim.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = shim

from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import AnswerSimilarity, BleuScore, RougeScore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_CSV = PROJECT_ROOT / "Evaluation" / "EvaluationRetAndAns" / "rag_eval_retrieval_and_answer.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "Evaluation" / "EvaluationRetAndAns" / "rag_eval_ragas_scores.csv"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _get_contexts(row: dict[str, Any], top_k: int) -> list[str]:
    contexts: list[str] = []
    for i in range(1, top_k + 1):
        text = str(row.get(f"retrieval_{i}_text", "") or "").strip()
        if text:
            contexts.append(text)
    return contexts


def load_eval_rows(input_csv: Path, top_k: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as infile:
        reader = csv.DictReader(infile)
        for row in reader:
            question = (row.get("question") or "").strip()
            answer = (row.get("generated_answer") or "").strip()
            ground_truth = (row.get("ground_truth_answer") or "").strip()
            contexts = _get_contexts(row, top_k)
            rows.append(
                {
                    "id": row.get("id", ""),
                    "user_input": question,
                    "response": answer,
                    "reference": ground_truth,
                    "contexts": contexts,
                }
            )
    return rows


def run_ragas(
    input_csv: Path,
    output_csv: Path,
    top_k: int,
    embedding_model: str,
) -> None:
    eval_rows = load_eval_rows(input_csv, top_k=top_k)
    if not eval_rows:
        raise RuntimeError("No valid rows found for RAGAS evaluation")

    embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=embedding_model))

    semantic_similarity_metric = AnswerSimilarity(embeddings=embeddings)
    bleu_metric = BleuScore()
    rouge_metric = RougeScore()

    scored_rows: list[dict[str, Any]] = []
    for row in eval_rows:
        output = {
            "id": row["id"],
            "user_input": row["user_input"],
            "response": row["response"],
            "reference": row["reference"],
            "semantic_similarity": "",
            "bleu_score": "",
            "rouge_score(mode=fmeasure)": "",
            "metric_error": "",
        }

        if not row["user_input"] or not row["response"] or not row["reference"]:
            output["metric_error"] = "Missing question/response/reference"
            scored_rows.append(output)
            continue

        try:
            sample = SingleTurnSample(
                user_input=row["user_input"],
                response=row["response"],
                reference=row["reference"],
                retrieved_contexts=row["contexts"],
            )

            output["semantic_similarity"] = semantic_similarity_metric.single_turn_score(sample)
            output["bleu_score"] = bleu_metric.single_turn_score(sample)
            output["rouge_score(mode=fmeasure)"] = rouge_metric.single_turn_score(sample)
        except Exception as exc:
            output["metric_error"] = str(exc)

        scored_rows.append(output)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=list(scored_rows[0].keys()))
        writer.writeheader()
        writer.writerows(scored_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation for generated RAG answers")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ragas(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        top_k=max(1, args.top_k),
        embedding_model=args.embedding_model,
    )
