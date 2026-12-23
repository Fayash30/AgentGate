# AgentGate operations console

An interactive React client for the existing FastAPI session, approval, audit and overview endpoints. This is an operations interface, not an alternative enforcement engine.

## Run locally

From the AgentGate repository root, with the existing .env configured:

```powershell
uv run python -c "from agentgate.api.main import DASHBOARD_DB; from agentgate.database.seed import seed_database; seed_database(DASHBOARD_DB)"
uv run uvicorn agentgate.api.main:app --host 127.0.0.1 --port 8000
```

The seed command creates demo records in the separate dashboard database; it does not reset existing records. In another terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open http://127.0.0.1:5173. Vite proxies /api to the local backend. Use a Node version compatible with the existing Vite 8 project.

## Source map

- `src/App.jsx`: command composer, architecture selection, session management, approval controls and read-only request history.
- `src/api.js`: API request client. Approval sends the server-issued approval ID and explicit human decision. It does not retry mutations.
- `src/trace.js`: derives a sequential presentation of plan steps and ReAct tool calls from the server's recorded evidence. It distinguishes proposed, not-run, rejected and completed steps.
- `src/Workflow.jsx`: interactive React Flow nodes, selection, pan/zoom and evidence inspection.
- `src/Observability.jsx`: searchable audit records and local JSON evaluation imports.
- `src/report.js`: validates and summarizes existing evaluation report results, retaining errors and inconclusive trials in the denominator.
- `src/index.css`, `src/App.css`: graphite/copper design system, accessible light palette, responsive layout and theme toggle. Fonts are bundled locally.

## Verification

```powershell
npm test
npm run lint
npm run build
```

Manual smoke test (with a working LLM quota):

1. In Plan & Execute, run "Find Sam Thomas and list his current permissions." Select a tool node and inspect the arguments and result.
2. Request "Delete customer 1001 and send a simulated confirmation email to sam@example.com only after successful deletion." Reject the deletion. Check the email step was not run.
3. Open Audit, search for delete_customer, and inspect a blocked event.
4. Start a new ReAct session and run the same read request.
5. Toggle light and dark themes. Resize the window.
6. Open Agent arena and import an actual JSON report from evals/results/.

The included automated tests use synthetic data to verify trace mapping, report aggregation and API payloads. A separate Chromium smoke test also verified session creation, request submission, approval confirmation cancellation, rejection, audit inspection, report import, theme toggling and mobile layout with a mocked API. These checks do not execute real operations or call Groq.

## Scope and limitations

- The canvas visualizes a returned request snapshot, not live token streaming, hidden model reasoning, or the entire underlying LangGraph state machine.
- Sessions and request history are held in frontend memory; browser refresh loses the workspace selections and local history. Backend sessions also use in-memory checkpoints. The audit database persists separately.
- Only the theme preference persists in browser storage. Evaluation reports are parsed locally, with no upload endpoint.
- The backend has no real multi-user authentication or authorization identity. This UI is for a loopback local demo only; do not expose it publicly.
- A disconnected or uncertain approval state must be refreshed or handled in a new session. Policy enforcement, exact approval binding and dependencies remain on the backend.
