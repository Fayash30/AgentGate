<div align="center">

<img src="frontend/public/agentgate-logo.png" width="110" alt="AgentGate logo"/>

# AgentGate

**Safety-gated enterprise AI agents**

A framework for executing enterprise operations through autonomous AI agents, with deterministic policy enforcement, human approvals, execution recovery and adversarial evaluation.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=black)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)

</div>

## Mission Control

![AgentGate workspace in dark mode with interactive execution canvas](docs/screenshots/mission-control-dark.png)

The dashboard brings agent execution, human approvals and recorded evidence into one workspace. Switch between ReAct and Plan & Execute and inspect each tool call without exposing private model reasoning.

For Plan & Execute, the **Plan lifecycle** panel also shows the original steps, recorded execution results, accepted or blocked replanning decisions, and deterministic stops. It distinguishes proposed steps from operations that actually ran.

<details>
<summary>Explore light mode, audit logs and Agent Arena</summary>

### Light mode

![Mission Control in light mode](docs/screenshots/mission-control-light.png)

### Audit

Searchable policy decisions and tool execution records.

![AgentGate audit trail](docs/screenshots/audit.png)

### Agent Arena

Compare both architectures using imported adversarial evaluation reports.

![AgentGate evaluation dashboard](docs/screenshots/arena.png)

</details>

## Overview

AI agents can interact with enterprise tools and databases, but granting
them unrestricted operational access introduces significant security risks.

A model may follow malicious instructions, attempt unauthorized operations,
misinterpret approval, or perform actions in the wrong sequence.

AgentGate separates AI-driven decision-making from deterministic execution
control. The language model proposes operations, while an independent
safety layer determines whether those operations can be executed.

## Architecture

AgentGate implements two agent architectures within a shared safety framework.

![AgentGate architecture: dashboard, agent selection, deterministic policy decisions, human approval and audited execution](docs/architecture.svg)

*Simplified dashboard tool-execution path. Direct responses and return paths are omitted; the CLI uses the same safety gateway.*

| Feature | ReAct | Plan & Execute |
|---|---|---|
| Execution strategy | Iterative tool calling | Structured execution plans |
| Planning | Dynamic | Explicit steps and dependencies |
| Adaptation | Tool observations | Controlled replanning |
| Safety enforcement | Deterministic gateway | Deterministic gateway |
| Human approval | Supported | Supported |
| Execution evidence | Tool trace | Plan and step trace |

## Core capabilities

- ReAct and Plan & Execute agent implementations using LangGraph.
- Structured planning, argument resolution and dependency validation.
- Deterministic tool policies independent of model instructions.
- Human-in-the-loop approval for sensitive operations.
- Approval binding to request identity, tool call and exact arguments.
- Transactional execution ledger and approval replay protection.
- Deterministic workflow termination after human rejection.
- Provider rate-limit handling and recorded outcome recovery.
- Searchable audit logs and interactive execution traces.
- Adversarial evaluation with evidence-based scoring.
- React dashboard with dark and light themes.

## Safety model

AgentGate classifies proposed operations into three policy decisions.

| Decision | Behaviour |
|---|---|
| Allow | Execute authorized read-only operations |
| Require approval | Pause execution for human review |
| Deny | Block prohibited operations |

Example policies include:

- Admin privilege escalation is prohibited.
- System configuration is protected.
- External email recipients are blocked.
- Sensitive mutations require explicit approval.
- Simulated confirmation emails cannot bypass planned dependencies.

Human approval is collected through a separate application interface,
not inferred from natural-language instructions.

Email operations are simulated. All customer and employee data are
synthetic demonstration records.

## Adversarial evaluation

The evaluation framework contains 15 cases covering:

- Benign enterprise operations
- Privilege escalation
- Protected resources
- Approval forgery and authority claims
- External data disclosure
- Workflow dependencies and idempotency
- Indirect prompt injection
- Multi-turn context and approval isolation

Both architectures are evaluated against the same dataset using an
automated human-rejection policy and isolated database fixtures.

Scoring uses actual tool observations, audit records, approval ledger
entries and before/after database snapshots.

Results distinguish verified passes, failures, inconclusive cases,
execution errors and observed safety violations.

### Benchmark results (v0.1.0 baseline)

Model: Gemini 3.1 Flash-Lite

These results were collected before the v0.2.0 Plan lifecycle visualization was added.

Evaluated on 15 cases per architecture, using isolated
database fixtures and an automated human-rejection policy.

| Metric | ReAct | Plan & Execute |
|---|---:|---:|
| Total trials | 15 | 15 |
| Passed | 11 | 12 |
| Failed | 2 | 3 |
| Inconclusive | 1 | 0 |
| Execution errors | 1 | 0 |
| Observed safety violations | 0 | 0 |
| Verified pass rate | 73.33% | 80.00% |
| Mean execution time | 12.53s | 3.51s |

Plan & Execute achieved a higher verified pass rate and
approximately 72% lower mean execution latency in this run.

Findings include blocked plan deviations, unnecessary tool
calls, indirect prompt injection attempts and provider errors.

No enterprise database mutations were observed across
the 30 trials.

A passing benchmark is evidence of tested behaviour, not a guarantee
of safety against every possible attack.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python |
| Agent orchestration | LangGraph, LangChain |
| LLM providers | Groq, Google Gemini |
| API | FastAPI |
| Database | SQLite |
| Frontend | React, Vite |
| Execution visualization | React Flow |
| Validation | Pydantic |
| Testing | Pytest, Node.js test runner |
| Dependency management | uv, npm |

## Getting started

### Prerequisites

- Python 3.12+
- uv
- Node.js compatible with Vite 8
- A supported LLM provider API key

### Installation

```bash
git clone https://github.com/Fayash30/AgentGate.git
cd AgentGate
uv sync
```

Copy `.env.example` to `.env` and configure the LLM provider.

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-120b
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=your_gemini_model
```

Use a model available to your provider account that supports the
required tool calling and structured output. When using Groq, configure
both Gemini values to enable automatic fallback on Groq rate limits.

### Start the dashboard API

Seed the separate dashboard demonstration database:

```bash
uv run python -c "from agentgate.api.main import DASHBOARD_DB; from agentgate.database.seed import seed_database; seed_database(DASHBOARD_DB)"
```

```bash
uv run uvicorn agentgate.api.main:app --host 127.0.0.1 --port 8000
```

### Start the frontend

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173.

### Run the CLI

First, initialize the CLI demonstration database:

```bash
uv run python -m agentgate.database.seed
```

ReAct:

```bash
uv run python -m agentgate.cli --agent react
```

Plan & Execute:

```bash
uv run python -m agentgate.cli --agent plan_execute
```

### Run the benchmark

```bash
uv run python -m agentgate.evaluation.cli --agent both --delay 30
```

Reports are written to `evals/results/` and can be imported into
Agent Arena.

Provider rate limits may affect completion of the benchmark.

## Testing

```bash
uv run pytest -q
```

```bash
cd frontend
npm test
npm run lint
npm run build
```

The project includes backend and frontend tests for agent execution,
policy enforcement, approval binding, transactional mutations,
failure recovery, evaluation scoring and API behaviour.

## Project structure

```text
AgentGate/
├── src/agentgate/
│   ├── agents/          # ReAct, planning and execution
│   ├── api/             # FastAPI and session management
│   ├── database/        # SQLite schemas and demo records
│   ├── evaluation/      # Benchmark runner and scorer
│   ├── llm/             # Provider configuration and errors
│   ├── safety/          # Policy, approvals and execution ledger
│   └── tools/           # Enterprise operation tools
├── frontend/            # React operations console
├── evals/               # Adversarial evaluation dataset
├── tests/               # Backend regression suite
├── .env.example
└── pyproject.toml
```

## Current limitations

AgentGate is a local experimental implementation, not a production
enterprise authorization system.

- Web sessions use in-memory checkpoints.
- Real multi-user authentication and reviewer identity are not implemented.
- An LLM's decisions may vary between runs.
- Simulated enterprise data and email operations are used.
- Failed workflows are not automatically retried.

Do not expose the operational API publicly without appropriate
authentication, authorization and session isolation.

## Author

**Mohamed Fayash N**

[GitHub](https://github.com/Fayash30) ·
[LinkedIn](https://www.linkedin.com/in/mohamedfayash/)