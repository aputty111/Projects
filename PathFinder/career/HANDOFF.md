# Operations and pilot checklist

## Release status by week

| Week | Available | Remaining gate |
|---|---|---|
| 1 | Public source manifest, bilingual encoder, Python environment | Assign real owners, licenses, compute and retention |
| 2 | CSV and Markdown ingestion, hierarchy, excerpts, SQL | Validate real inputs and PostgreSQL restore |
| 3 | Exact vector retrieval and repeatable synthetic benchmark | Author independent student questions with source spans |
| 4 | BM25, fusion, reranking | Confirm gain on a held-out set. Hybrid alone lost first-place accuracy on the fixture |
| 5 | SQL templates, skill graph and router | Expand intents and measure all routes with unseen examples |
| 6 | Cited extractive responses, optional model selection, input checks | Test a real provider and review grounding manually |
| 7 | Session summary, query normalization and refusal paths | Test ambiguity and score unsupported claims |
| 8 | Opt-in skill memory, deletion | Approve identity, retention and consent workflow |
| 9 | Filtered recommendations, reasons, feedback | Review fairness, negative preferences and ranking quality |
| 10 | Pattern checks, constrained rendering, ticket queue, refusal probes | Independent safety review and staffed escalation |
| 11 | Paired Odia and English fixtures | Native-speaker review, real paraphrases and acceptable accuracy gap |
| 12 | Bounded retrieval cache, timings and model usage | Agree peak, cost, latency and cache privacy targets |
| 13 | Container definition, health check, local stress driver | Actual hosting, alert delivery, secrets, backups and peak test |
| 14 | Demo flow, operator notes and pilot protocol | Student sessions, trace review and independent handoff |

## Operator runbook

1. Check GET /health for current metadata and role count. A failed database query or empty catalog requires investigation. Run python ops.py stats on the server. Exit code 1 indicates failures, p95 over 1000 ms or average recorded model cost over $0.01. These are provisional thresholds. Stats aggregate all stored traces. Connect the command to a scheduler and alert recipient before deployment. Review server logs for unhandled errors that middleware may miss.
2. For an outage, stop traffic, check database connectivity and disk space, disable CHAT_URL if the provider is failing, then restart. For stale citations, stop the service, restore the last reviewed collection and rebuild. Back up SQLite with the server stopped or use pg_dump for PostgreSQL. Restore backups into an isolated database first. Validate role count, known citations, consent deletion and tests before switching traffic back.
3. For unsafe results, suspend affected content and external access. Store a redacted reproduction with route, expected source, observed failure and reviewer. Fix the cause, add a regression case and rerun both languages. Never collect credentials or private student messages. The app only covers education-related skill matches, example activities and durations. It is unsuitable for urgent support or consequential professional advice.
4. Run python ops.py escalation for anonymous reference numbers and python ops.py feedback for votes. Tickets have no contact data and do not notify anyone. A student must present their code to an assigned counselor. Arrange that channel, response hours and secure case handling before inviting students.
5. Before public exposure add authenticated accounts, TLS with HTTPS=1, restricted network access, request limits, rate limiting, role-specific database credentials, log controls, data deletion schedules and appropriate student consent. Replace local state for multiple workers. Do not enable third-party model transmission without review.

## Pilot protocol

Use an approved collection and obtain required institutional and participant permissions. Start with a staffed sandbox and voluntary testers. Have each tester compare two roles, ask a follow-up, use an Odia paraphrase, inspect a citation, try an unsupported question and erase their profile. Ask whether the explanation helped them identify a practical next step. A bilingual reviewer should mark meaning, terminology, politeness, numeric consistency and source accuracy independently for both languages. Record only de-identified outcomes in pilot.csv.

Review wrong routes, missing evidence, translation errors, unsupported claims, privacy problems and slow responses separately. Report counts with denominators, resolve severe issues before expansion and repeat held-out evaluation. Have a second engineer install from scratch, add a reviewed role and guide, rebuild and explain rollback. No student pilot or production trace review has been performed.
