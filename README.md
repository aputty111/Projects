Sequence Solver - Fun little math game that tests the user's arithmetic skills.



Gravedad - Game that tests the user's Spanish skills (Spansish equivalent of English words and verb conjugations)
          (Apologies for the Gravedad file, didn't have the zip file:(  )



Sports Anaylysis - Developed a YOLO-based pipeline to extract pose and trajectory features from sports videos and detect form errors against graded reference annotations. Also applied statistical curve analysis to localize form breakdowns and benchmark detection against vision-language models using standardized prompts. All this work has been listed on Can LLMs Judge Form? A Benchmark for Sports Movement Assessment


# Pathfinder — AI Career Counselor

A multilingual career guidance platform built using Retrieval-Augmented Generation (RAG), hybrid search, knowledge graphs, and personalized recommendation algorithms.

## Features

- **Hybrid Retrieval:** Combines vector search and BM25 using Reciprocal Rank Fusion and reranking.
- **Adaptive Query Routing:** Routes queries across semantic search, SQL, and knowledge graphs.
- **Personalized Recommendations:** Matches student interests and skills with relevant careers using vector similarity.
- **Conversational Memory:** Maintains multi-turn context and consent-based student profiles.
- **Multilingual Support:** Supports English and Odia retrieval.
- **Grounded Responses:** Provides source citations, relevance filtering, and safety guardrails.

## Tech Stack

Python · FastAPI · NumPy · PostgreSQL · SQLite · Docker · JavaScript

## Performance

| Metric | Result |
|--------|--------|
| Baseline Recall@1 | 36.7% |
| Reranked Recall@1 | 100% |
| Citation Coverage | 100% |
| P95 Response Latency | 172 ms |
| Automated Tests | 14/14 Passed |

Evaluated locally using 120 synthetic bilingual questions and a 100-request load test.

## Getting Started

~~~bash
pip install -r requirements.txt
python engine.py
python -m uvicorn app:app --reload
~~~

Open http://localhost:8000 to access the application.

## Evaluation

~~~bash
python evaluate.py
python -m unittest -v
~~~

## Author

Anay Murali Putty  
University of California, Irvine
