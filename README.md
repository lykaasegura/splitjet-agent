# TripSplit Multi-Agent Travel Expense Concierge

TripSplit is a hybrid Google Agent Development Kit (ADK 2.17.1) multi-agent concierge for group travel expense tracking, itemized restaurant receipt splitting, multi-currency conversion, and verified minimum-transfer settlements.

## Problem and Solution

Group trips create messy expense ledgers fast: one person covers flights in EUR, another splits a restaurant receipt with tax and tip in USD, and someone else asks who owes whom at the end of the week. Floating-point division drops cents, unconstrained LLM agents crash on typos or bad participant names, and unguarded mutations risk recording wrong payouts or leaking sensitive PII into logs and memory.

TripSplit solves these issues with four concrete design choices:

1. **Deterministic minor-unit math:** Every split and settlement runs in integer cents using exact rational weights, largest-remainder allocation, and alphabetical participant tie-breaking. Net balances across every trip always sum to exact zero.
2. **Non-monolithic multi-agent routing:** Fast intake work runs on `gemini-3.8-flash` while settlement optimization and independent self-verification run on `gemini-4-neon` inside a read-only `SequentialAgent`.
3. **Fail-closed safety and privacy:** High-stakes mutations enforce Human-in-the-Loop (HITL) confirmation, `TripGuardrailPlugin` blocks prompt injection, extreme amounts, and secret leaks, and `PiiRedactor` masks emails, phones, Luhn-valid credit cards, IBANs, and SSNs before logs or memory writes.
4. **Hybrid local-to-cloud portability:** The exact same codebase runs offline locally (SQLite + `InMemoryMemoryService` + local redaction) and scales to Google Cloud (Cloud Run, Cloud SQL PostgreSQL, Vertex AI Memory Bank, Model Armor, Cloud DLP, Secret Manager, and Cloud Trace) through environment variables.

## Multi-Agent Architecture

```text
App(
  name="tripsplit_agent",
  events_compaction_config=EventsCompactionConfig(interval=5, overlap=1, gemini-3.8-flash),
  context_cache_config=ContextCacheConfig(min_tokens=1024, ttl=1800s, intervals=5),
  resumability_config=ResumabilityConfig(is_resumable=True),
  plugins=[TripGuardrailPlugin, ObservabilityPlugin, AsyncMemoryConsolidationPlugin, optional ModelArmorPlugin]
)
  └── trip_concierge_coordinator [LlmAgent, gemini-3.8-flash]
        tools: PreloadMemoryTool, execute_settlement_payout (HITL required)
        ├── expense_intake_agent [LlmAgent, gemini-3.8-flash]
        │     tools: create_travel_trip,
        │            record_shared_trip_expense (conditional HITL > $500 USD),
        │            itemize_restaurant_receipt,
        │            convert_trip_currency_amount,
        │            delete_trip_expense_entry (HITL required)
        └── settlement_workflow_agent [SequentialAgent, read-only]
              ├── settlement_planner_agent [LlmAgent, gemini-4-neon, output_key="settlement_draft"]
              │     tools: get_trip_spending_summary, compute_minimum_settlement_transfers
              └── settlement_verifier_agent [LlmAgent, gemini-4-neon, output_key="verified_settlement"]
                    checks zero-sum conservation and participant integrity; rejects with VERIFICATION_FAILED
```

## Requirement and Evidence Map

| Area | Implementation | Verification |
| :--- | :--- | :--- |
| Domain tools, strict schemas, cent-exact math (`REQ-0001`) | `tripsplit_agent/schemas.py`, `tripsplit_agent/tools.py` | `tests/test_tools_and_schemas.py` |
| Guided error envelopes for LLM self-recovery (`REQ-0002`) | `tripsplit_agent/schemas.py`, `tripsplit_agent/tools.py` | `tests/test_tools_and_schemas.py` |
| Hybrid SQLite/PostgreSQL ledger & sessions + Memory Bank (`REQ-0003`) | `tripsplit_agent/config.py`, `tripsplit_agent/storage.py` | `tests/test_tools_and_schemas.py` |
| Constitutions, compaction, context cache, resumability (`REQ-0004`) | `tripsplit_agent/agent.py` | `tests/test_agent_and_evals.py` |
| Non-blocking async memory consolidation (`REQ-0005`) | `tripsplit_agent/plugins.py` | `tests/test_observability_and_plugins.py` |
| Multi-agent DAG topology & Gemini 3.8+ routing (`REQ-0006`) | `tripsplit_agent/agent.py`, `tripsplit_agent/tools.py` | `tests/test_agent_and_evals.py` |
| Fail-closed HITL confirmation hooks (`REQ-0007`) | `tripsplit_agent/tools.py`, `tripsplit_agent/agent.py` | `tests/test_tools_and_schemas.py` |
| Structured JSON intent/outcome logging (`REQ-0008`) | `tripsplit_agent/observability.py`, `tripsplit_agent/plugins.py` | `tests/test_observability_and_plugins.py` |
| OpenTelemetry distributed tracing (`REQ-0009`) | `tripsplit_agent/observability.py`, `tripsplit_agent/storage.py`, `tripsplit_agent/tools.py` | `tests/test_observability_and_plugins.py` |
| Golden evaluation dataset & CI workflow (`REQ-0010`) | `evals/tripsplit.evalset.json`, `evals/test_config.json`, `.github/workflows/ci.yml` | `tests/test_agent_and_evals.py` |
| Guardrails & optional Model Armor plugin (`GOV-0001`) | `tripsplit_agent/plugins.py`, `tripsplit_agent/agent.py` | `tests/test_observability_and_plugins.py` |
| Active PII redaction + Cloud DLP fallback (`GOV-0002`) | `tripsplit_agent/observability.py`, `tripsplit_agent/plugins.py` | `tests/test_observability_and_plugins.py` |
| Secret Manager, declarative Cloud Run, hash-pinned supply chain (`GOV-0003`) | `tripsplit_agent/config.py`, `deploy/cloud-run-service.yaml`, `Dockerfile`, `.github/workflows/ci.yml` | `tests/test_deploy_and_security.py` |

## Local Development

### 1. Create a virtual environment and install hash-pinned dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir --require-hashes -r requirements.txt -r requirements-dev.txt
```

### 2. Configure local environment variables

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY for interactive runs or ADK evals.
```

Offline unit tests and static security checks require no API key or cloud credentials.

### 3. Run the automated test suite

```bash
pytest -v
```

### 4. Launch the interactive ADK developer UI

```bash
adk web .
```

Select `tripsplit_agent` in the browser UI to create trips, log multi-currency expenses, itemize receipts, review verified settlements, and approve HITL confirmation prompts.

### 5. Run the ADK golden evaluation suite

With `GOOGLE_API_KEY` or Vertex AI ADC configured:

```bash
adk eval tripsplit_agent evals/tripsplit.evalset.json \
  --config_file_path evals/test_config.json \
  --print_detailed_results
```

## Google Cloud Deployment

All cloud deployments use placeholder identifiers and Secret Manager references. Never commit live credentials or environment files.

### Option A: Deploy to Cloud Run via ADK CLI

```bash
adk deploy cloud_run \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --service_name=tripsplit-agent \
  --app_name=tripsplit_agent \
  --with_ui \
  --otel_to_cloud \
  tripsplit_agent \
  -- --no-allow-unauthenticated
```

### Option B: Deploy declarative Cloud Run service manifest

Build and push the non-root container image, create the `tripsplit-gemini-api-key` and `tripsplit-database-url` secrets in Secret Manager, replace `YOUR_PROJECT_ID` and `YOUR_AGENT_ENGINE_ID` in a local copy of `deploy/cloud-run-service.yaml`, and deploy:

```bash
gcloud builds submit --tag us-central1-docker.pkg.dev/YOUR_PROJECT_ID/tripsplit/tripsplit-agent:latest .
gcloud run services replace deploy/cloud-run-service.yaml --region=us-central1
```

`deploy/cloud-run-service.yaml` enforces a dedicated runtime service account, `internal-and-cloud-load-balancing` ingress, Cloud SQL PostgreSQL connectivity, and `secretKeyRef` Secret Manager injection.

### Option C: Deploy to Vertex AI Agent Engine

```bash
adk deploy agent_engine \
  --project=YOUR_PROJECT_ID \
  --region=us-central1 \
  --staging_bucket=gs://YOUR_STAGING_BUCKET \
  --display_name="TripSplit Concierge" \
  tripsplit_agent
```

## Security and Governance Notes

- **Synthetic ledger only:** TripSplit does not connect to banks or external payment processors. Settlement payouts record synthetic ledger entries after explicit user confirmation.
- **No Terraform in this public repository:** `.gitignore` and automated tests enforce exclusion of Terraform files and state artifacts.
- **Supply-chain integrity:** Both `Dockerfile` and `.github/workflows/ci.yml` install dependencies strictly with `pip install --require-hashes`, and the container runs as `USER nonroot`.
