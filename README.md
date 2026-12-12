# Claim Intelligence Project

## Overview

Claim Intelligence is a retrieval-augmented generation (RAG) application for answering health-insurance policy and claim-related questions. It combines a policy corpus, vector retrieval, cloud or local language-model inference, a FastAPI backend, and an Angular frontend.

The repository also contains tooling to build the RAG corpus, migrate vectors to Qdrant, and evaluate generated responses with retrieval and answer-quality datasets.

## Architecture

```text
Policy PDFs / Documents
        |
        v
Chunking and Extraction
        |
        v
Embeddings -> ChromaDB (local) / Qdrant (cloud)
        |
        v
FastAPI RAG API
  - retrieval
  - answer generation
  - follow-up suggestions
        |
        v
Angular Chat UI

Evaluation CSV -> Retrieval + Answer Generation -> RAGAS Metrics
```

## Main Components

- `UI/` — Angular chat application.
- `Rag/ragapi/` — FastAPI service for local development.
- `Rag/ragapi/APIDeployment/` — deployment-ready FastAPI package.
- `Rag/chunking/` — PDF/document chunking tools.
- `Rag/encoding/` — embedding and ChromaDB population tools.
- `Rag/qdrantdbmigration/` — ChromaDB-to-Qdrant migration tooling.
- `Dataset/rag/` — source corpus, extracted policy content, manifests, and vectors.
- `Evaluation/` — retrieval/answer generation and RAGAS evaluation scripts.
- `azure-pipelines-angular.yml` — Angular UI deployment pipeline.
- `azure-pipelines-fastapi.yml` — FastAPI Azure App Service deployment pipeline.

## Technology Stack

- Frontend: Angular 20, TypeScript, RxJS
- Backend: FastAPI, Uvicorn, Pydantic
- Retrieval: ChromaDB and Qdrant
- Embeddings: BGE-M3 via Ollama locally or Cloudflare Workers AI
- Inference: Groq for the deployed FastAPI cloud path; DeepInfra for evaluation
- Evaluation: RAGAS, BLEU, ROUGE, semantic answer similarity
- Deployment: Azure Static Web Apps and Azure App Service

## Prerequisites

- Node.js 20+
- Python 3.11+
- npm
- Access to the required cloud services when using cloud mode:
  - Cloudflare Workers AI
  - Qdrant Cloud
  - Groq Cloud or DeepInfra

For local mode, Ollama and the ChromaDB corpus are also required.

## Configuration

Do not commit real credentials. Use environment variables and Azure App Service application settings.

Use `Rag/ragapi/.env.example` as a template. Configure the values appropriate to the component you run:

```text
OLLAMA_URL=http://127.0.0.1:11434
EMBEDDING_MODEL=bge-m3
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
DEEPINFRA_URL=https://api.deepinfra.com/v1/openai
TestDeepInfraKey=your_deepinfra_api_key
DEEPINFRA_MODEL=openai/gpt-oss-120b
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id
CLOUDFLARE_AI_TOKEN=your_cloudflare_api_token
QDRANT_URL=https://your-qdrant-cluster.example.com
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION=acko_policy_chunks
CHAT_MODEL=qwen3:4b
CHROMA_COLLECTION=acko_policy_chunks
```

## Run the FastAPI Backend Locally

```powershell
cd Rag/ragapi
..\..\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Useful endpoints:

- API docs: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- Chat: `POST http://127.0.0.1:8000/chat`
- Suggestions: `POST http://127.0.0.1:8000/autosuggestions`

## Run the Angular UI

```powershell
cd UI
npm ci
npm start
```

Open `http://localhost:4200/`.

The UI sends requests to the FastAPI service at `http://127.0.0.1:8000` during local development.

## Evaluation Workflow

### 1. Generate retrieval results and answers

```powershell
cd Evaluation
python generate_eval_retrieval_and_answer.py
```

This reads the question dataset from:

```text
Evaluation/EvaluationDataset/rag_eval_50_qa.csv
```

and overwrites:

```text
Evaluation/EvaluationRetAndAns/rag_eval_retrieval_and_answer.csv
```

The script performs cloud embedding, Qdrant retrieval, inference, and appends source filenames to generated answers.

### 2. Run RAGAS evaluation

```powershell
cd Evaluation
python evaluate_final_with_ragas.py
```

The generated scores are written to the configured output CSV under `Evaluation/EvaluationRetAndAns/`.

## Azure Deployment

### Angular UI

`azure-pipelines-angular.yml` builds the Angular app and deploys it to Azure Static Web Apps.

Required pipeline secret:

- `deployment_token`

### FastAPI

`azure-pipelines-fastapi.yml` packages `Rag/ragapi/APIDeployment` and deploys it to an Azure Linux App Service.

Before using it:

1. Create an Azure Resource Manager service connection in Azure DevOps.
2. Set the pipeline `azureSubscription` value to that connection name.
3. Set `webAppName` to the Azure App Service resource name.
4. Configure all required API keys and endpoints as Azure App Service application settings.
5. Ensure the startup command is:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

## Security Guidelines

- Never commit `.env` files containing real credentials.
- Keep `.env.example` limited to placeholders.
- Store production secrets in Azure App Service settings or Azure DevOps secret variables.
- Rotate any credential that has appeared in source control or logs.
- Avoid using hardcoded API keys in Python, YAML, JSON, TypeScript, or JavaScript files.
- Review repository history with secret scanning after credential exposure.

## Troubleshooting

### FastAPI cannot find required configuration

Verify that the required environment variables are available in the terminal or Azure App Service settings.

### Angular cannot call the API

- Confirm FastAPI is running on port `8000`.
- Check `apiUrl` in `UI/src/app/chat.component.ts`.
- Verify the API CORS configuration includes the UI origin.

### Evaluation appears slow

Evaluation performs multiple network calls per question: Cloudflare embedding, Qdrant retrieval, and DeepInfra inference. Inspect terminal progress and provider rate limits.

### Azure deployment fails to start

- Confirm `requirements.txt` is included in the deployment package.
- Confirm the App Service startup command points to `main:app`.
- Check Azure Log Stream and Application Insights for runtime errors.
- Confirm all required application settings exist.
