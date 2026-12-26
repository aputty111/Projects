# Pathfinder | Career counselor

A local reference implementation for the 14-week plan. This is a synthetic classroom demo. The careers, skills and project lengths are examples. There are no verified qualifications, pay, course or admissions records. Do not use it for real decisions.

## Start in the extracted directory

Use Python 3.12. On Windows use py -3.12 for the first command and .venv\Scripts\activate in Command Prompt for the second.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python engine.py
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Try “I enjoy coding and math”, “What skills do a web developer and game developer have in common?”, “Data analyst guide for averages”, “How long does it take?” and “ଡାଟା ବିଶ୍ଳେଷକ ପାଇଁ ପ୍ରକଳ୍ପ”. Click a citation for its excerpt. Use separate browser profiles for different students. Stop with Ctrl+C.

## Data and retrieval

- sources.json describes one public collection. Replace the demo attribution, date, permissions and reviewer. Do not mix sources, restricted material or student records into this collection. Use one catalog.csv row per role, a lowercase alphabetic ID, unique translated titles, aligned pipe-separated skills and a positive whole number of practice weeks. Update the UI field options for new fields. Store optional Markdown as guides/ID.en.md and guides/ID.or.md. Use a single # title and ## sections. Only the demo analyst has guides.
- Stop the server, back up the database and run python engine.py to rebuild. Restart to clear the in-memory cache. Ingestion replaces catalog, edge, chunk and manifest tables in a transaction, preserving profiles and anonymous events. Changing skill labels requires profile migration or deletion. Keep ingestion offline and review the content manually. Pattern checks cannot detect every malicious instruction.
- engine.py stores vectors in SQL and uses exact NumPy scans in memory. The default concept-v1 uses bilingual role and skill indicators. It only understands explicit phrases. For neural embeddings install sentence-transformers and set EMBED_MODEL=intfloat/multilingual-e5-small before both ingestion and serving. Allow network access for model download or use a reviewed local model path. Rebuild and re-evaluate Odia coverage after changing models. No neural weights are bundled.
- POST /search accepts {"question":"Data analyst project"} and returns candidates, including weak matches. POST /chat uses a constrained intent router, role/section relevance check, normalized retrieval query and fallback. Search combines vector and BM25 lists by reciprocal rank fusion then reranks by role, section and cosine. Repeated supported questions share a role/section cache entry. The cache holds up to 512 query strings in process memory. Do not send private data. Numeric requests use parameterized SQL templates for durations and upper bounds. Shared skills follow career → skill → career edges. Unsupported comparisons can be declined or misunderstood.
- Recommendations use vector similarity, skill overlap, optional field and max_weeks filters. POST /feedback accepts career ID and vote 1 or -1. Votes are stored for review and do not retrain ranking. Session summaries keep recent roles and interests for 30 minutes of inactivity. POST /profile with {"remember":true} enables saving recognized skills from explicit interest statements in SQL under a browser cookie. False erases that profile and context. A lost session cookie can orphan a profile. This is a single-process demo with no account recovery or automated retention schedule.
- Responses use extractive templates. Optional CHAT_URL is a complete OpenAI-compatible chat completions endpoint. Set CHAT_KEY, CHAT_MODEL, INPUT_PER_M and OUTPUT_PER_M in USD. For multi-line guides and recommendations the model selects cited sentence indices. Invalid responses fall back to local text. The service can transmit guide queries and recognized interests to that provider. Leave disabled without explicit data-sharing authorization. No free-form LLM generation, autonomous SQL or agent tools. Telemetry counts returned usage only and excludes infrastructure, embedding compute and failed calls.

## Verify on a disposable database

```sh
python -m unittest -v
python evaluate.py
python ops.py load http://127.0.0.1:8000 8 100
python ops.py stats
```

The last two commands need the server and its database. The load driver alternates four prompts and uses a shared client. For optional desktop/mobile checks install playwright and Chromium and run python browser_check.py http://127.0.0.1:8000. The browser check needs a working Chromium binary. Tests create synthetic profile and event data. Keep evaluation databases separate from pilots.

gold.json contains 120 synthetic question, answer and source triples. Run python evaluate.py --build only to replace this fixture after catalog changes. Preserve independently reviewed tests separately. benchmark.json reports retrieval ranks for the target role and section, cross-language retrieval against the opposite language, answer substring plus source checks, citation presence and routing counts. The mismatch proxy cannot establish factual reliability. Questions come from the same catalog. The 120 templates exercise text and SQL routes. Graph, recommendations and refusal behavior have separate unit tests. load.txt records a local offline run. No hosted cost or real traffic was measured.

## Docker and PostgreSQL

Set DB_PASSWORD to a long random alphanumeric password in a local .env. Run docker compose up --build and open the same local URL. Compose builds the default offline model, waits for PostgreSQL and reindexes on container start. Stop with docker compose down. The named volume persists. Use docker compose exec app python ops.py stats to inspect metrics. For standalone PostgreSQL install psycopg[binary] and set DATABASE_URL to a PostgreSQL connection URI. Docker and PostgreSQL were unavailable for live validation. This setup binds to loopback and uses one database owner for simplicity. Read HANDOFF.md before any external use.
