Sequence Solver - Fun little math game that tests the user's arithmetic skills.



Gravedad - Game that tests the user's Spanish skills (Spansish equivalent of English words and verb conjugations)
          (Apologies for the Gravedad file, didn't have the zip file:(  )



Sports Anaylysis - Developed a YOLO-based pipeline to extract pose and trajectory features from sports videos and detect form errors against graded reference annotations. Also applied statistical curve analysis to localize form breakdowns and benchmark detection against vision-language models using standardized prompts. All this work has been listed on Can LLMs Judge Form? A Benchmark for Sports Movement Assessment


# Pathfinder — AI Career Counselor

A multilingual, personalized career guidance platform built using Retrieval-Augmented Generation (RAG), hybrid information retrieval, knowledge graphs, and adaptive query routing.

Pathfinder helps students explore career opportunities, identify relevant skills, and discover personalized learning pathways through source-grounded conversational interactions.

## Features

- **Hybrid Retrieval** — Combines vector similarity search and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Adaptive Query Routing** — Routes questions between semantic retrieval, SQL queries, and knowledge graph traversal.
- **Personalized Recommendations** — Matches student interests and skills against career profiles using vector similarity and multi-stage ranking.
- **Conversational Memory** — Maintains multi-turn context and consent-based student profiles.
- **Grounded Responses** — Provides source citations and relevance-based fallback mechanisms.
- **Multilingual Support** — Supports English and Odia through bilingual retrieval.
- **Safety Guardrails** — Implements input filtering, prompt-injection checks, and human escalation workflows.
- **Evaluation Framework** — Measures retrieval accuracy, citation coverage, response latency, and routing performance.

## System Architecture

```mermaid
flowchart TD
    A[Student Query] --> B[Input Guardrails]
    B --> C[Adaptive Query Router]

    C --> D[Vector Search]
    C --> E[BM25 Search]
    C --> F[SQL Retrieval]
    C --> G[Knowledge Graph]

    D --> H[Reciprocal Rank Fusion]
    E --> H
    H --> I[Reranking]

    I --> J[Context Assembly]
    F --> J
    G --> J

    K[Student Profile and Memory] --> J
    J --> L[Grounded Response Generation]
    L --> M[Response Validation]
    M --> N[Personalized Answer with Citations]
```

## Tech Stack

| Category | Technologies |
|----------|-------------|
| Backend | Python, FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Databases | SQLite, PostgreSQL integration |
| Vector Processing | NumPy, Sentence Transformers integration |
| Information Retrieval | BM25, Cosine Similarity, RRF |
| Knowledge Graph | Relational Graph Traversal |
| LLM Integration | OpenAI-compatible API |
| Deployment | Docker, Docker Compose |
| Testing | Unittest, HTTPX, Playwright |

## Retrieval Pipeline

### 1. Data Ingestion

- Cleans and normalizes structured and unstructured data.
- Performs structure-aware document chunking.
- Enriches chunks with contextual metadata and heading paths.
- Generates vector representations for semantic retrieval.

### 2. Hybrid Search

The retrieval engine combines dense vector search with sparse
keyword-based retrieval using Reciprocal Rank Fusion.

$$
RRF(d) = \sum_{r \in R} \frac{1}{k + rank_r(d)}
$$

Retrieved candidates are reranked using semantic similarity,
career relevance, and query intent.

### 3. Adaptive Query Routing

Different query types are handled through specialized retrieval methods.

| Example Query | Retrieval Method |
|--------------|------------------|
| What skills does a data analyst need? | Hybrid Retrieval |
| Which projects take under four weeks? | SQL |
| What skills do web and game developers share? | Knowledge Graph |
| I enjoy coding and mathematics. What careers suit me? | Recommendation Engine |

### 4. Personalization

The recommendation engine constructs student interest profiles
and ranks careers using vector similarity, skill overlap, and
user-defined constraints.

Every recommendation includes an explanation of why it was selected.

## Performance and Evaluation

The platform includes an automated evaluation framework containing
120 synthetic bilingual question-answer-source triples.

### Retrieval Performance

| Retrieval Method | Recall@1 | Recall@3 |
|-----------------|----------|----------|
| Vector Search | 36.7% | 96.7% |
| Hybrid Search | 33.3% | 98.3% |
| Hybrid Search + Reranking | 100% | 100% |
| Cross-Language Retrieval | 100% | 100% |

### System Performance

| Metric | Result |
|--------|--------|
| Evaluation Questions | 120 |
| Citation Coverage | 100% |
| Automated Integration Tests | 14/14 Passed |
| Load Test Requests | 100 |
| Concurrent Workers | 8 |
| P95 Response Latency | 172 ms |
| Request Failure Rate | 0% |

These benchmarks were collected locally using a synthetic dataset
of 12 careers and the offline bilingual retrieval engine.
Real-world retrieval quality and hosted model performance require
additional evaluation.

## Project Structure

```text
career/
├── app.py              # API, routing, personalization and conversation
├── engine.py           # Ingestion and retrieval engine
├── evaluate.py         # Automated evaluation framework
├── ops.py              # Monitoring and load testing
├── test_app.py         # Integration tests
├── browser_check.py    # Browser testing
├── catalog.csv         # Sample career dataset
├── sources.json        # Source metadata
├── gold.json           # Evaluation dataset
├── benchmark.json      # Benchmark results
├── guides/             # Multilingual career documents
├── index.html          # Web interface
├── ui.js               # Frontend logic
├── Dockerfile
├── compose.yaml
└── requirements.txt
```

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Docker (optional)

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/pathfinder.git
cd pathfinder
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate the environment.

**Windows**

```bash
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install dependencies and initialize the retrieval index.

```bash
pip install -r requirements.txt
python engine.py
```

Start the application.

```bash
python -m uvicorn app:app --reload
```

Access the application at http://localhost:8000.

Interactive API documentation is available at
http://localhost:8000/docs.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/chat` | Generate grounded responses |
| POST | `/search` | Retrieve relevant documents |
| GET | `/profile` | Retrieve student preferences |
| POST | `/profile` | Manage profile consent |
| POST | `/feedback` | Submit recommendation feedback |
| GET | `/roles` | Retrieve available careers |
| GET | `/health` | Check application health |

## Running Tests

Run automated integration tests.

```bash
python -m unittest -v
```

Evaluate retrieval performance.

```bash
python evaluate.py
```

Run concurrent load testing against a running server.

```bash
python ops.py load http://localhost:8000 8 100
```

## Future Improvements

- Integrate verified educational and occupational datasets.
- Validate multilingual neural embeddings.
- Implement cross-encoder-based reranking.
- Expand knowledge graph relationships.
- Evaluate LLM-generated responses against human-reviewed benchmarks.
- Deploy cloud infrastructure and conduct student pilot testing.

## Author

Anay Murali Putty
University of California, Irvine
