# Hands-On Lab: From Notebook Agent to FastAPI

Build a tiny café assistant, then make it callable by another application. You will keep the same agent and change how a user sends a question and receives an answer.

**Level:** Beginner · **Duration:** 120 minutes · **Language:** English

Start with [the participant guide](hands-on.md), open [the notebook](walkthrough.ipynb), and keep [the instructor notes](instructor-notes.md) for preparation and answer guidance.

## What you will run

```text
Notebook (first)           Web page or notebook (later)
       |                              |
       |                         FastAPI route
       |                              |
       +--------> create_agent <------+
                       |
                 Chat model <--> get_menu_price
                       |
              Full answer or text chunks
```

The model chooses whether to call one read-only tool. The tool reads three synthetic menu prices. The core lab needs no database, GPU, model download, or conversation history. A separate [optional memory extension](memory.md) adds a third endpoint with a small in-memory history dictionary.

| Request | What comes back |
|---|---|
| `POST /chat` with `{"message":"How much is a latte?"}` | One JSON object: `{"answer":"..."}` |
| `POST /chat/stream` with the same body | SSE `delta` events followed by `done`, or a terminal `error` |
| `POST /chat/memory` with `user_id`, `conversation_id`, and `message` | JSON answer with separate in-memory conversation history; optional extension |
| `GET /health` | `{"status":"ok"}`; liveness only |
| `GET /` | Supplied comparison page |
| `GET /docs` | Interactive FastAPI documentation |

## Quick start

Open a terminal **in this folder**, using Python 3.11 or newer (verified with Python 3.12.14).

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`: fill `API_KEY` and `AGENT_MODEL`. Set `API_BASE_URL` only if your instructor supplies a different endpoint. Use a model supporting **Chat Completions, tool calling, and streaming**. Compatibility with just plain text chat is insufficient. Keys stay on the server; never paste one into the notebook, page, or a screenshot. Requests may incur provider charges.

If your model requires reasoning to be disabled for tools on Chat Completions (for example, `gpt-6-luna`), add `REASONING_EFFORT=none` to `.env`. Leave this optional setting unset for providers that do not support it. After changing `.env`, restart the API and the notebook kernel, then run the notebook again so old environment values are not reused.

```bash
python -m jupyter lab walkthrough.ipynb
```

Work through the first notebook sections. When prompted, open a **second terminal**, activate the same environment, and start the API:

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open [the comparison page](http://127.0.0.1:8000) and [the API docs](http://127.0.0.1:8000/docs). Keep the server running while executing the notebook's API cells.

On the comparison page, **Behind the buttons** preserves the latest request and response for each mode. Participants can see the actual POST body, status and selected response headers, complete JSON body, and raw SSE `delta`/`done` events as they arrive. No browser developer tools are required. Panels sit side by side on wide screens and stack on narrow screens.

## Files

```text
hands-on-simple-agent/
├── README.md                  # Entry point and commands
├── hands-on.md                # Participant instructions and rubric
├── memory.md                  # Optional 20–30 minute history extension
├── walkthrough.ipynb          # Notebook → Python module → API clients
├── agent.py                   # Menu, tool, prompt, agent construction
├── main.py                    # Validation, routes and SSE framing
├── static/                    # Supplied browser client; no frontend build
├── instructor-notes.md        # Facilitation and independent-task answers
├── syllabus-alignment.md      # Source row and outcome mapping
├── references.md              # Official technical references
├── requirements.txt           # Pinned direct dependencies
├── .env.example               # Configuration template
├── pytest.ini
├── tests/                     # Offline tests and opt-in live checks
└── scripts/                   # Instructor verification utilities
```

## Verification

```bash
python -m pytest -q
node --test tests/test_sse.mjs
python scripts/verify_notebook.py
```

The first and third commands use clearly labeled test doubles, not a real model; they need no key, internet or billing **after dependency installation**. Node is optional for participants and required only for the browser parser checks. The notebook verification also exercises local HTTP; it does not claim live model quality.

The notebook follows the same six guided steps as `hands-on.md`, then offers an optional memory section. Its `RUN_MEMORY_DEMO` setting defaults to `False` to avoid extra requests during the core lab. The verification script enables that section only in a temporary in-memory notebook copy and checks both recall and separate user histories. It leaves the distributed notebook unexecuted and does not start a persistent server.

Only when deliberately checking your configured provider:

```bash
python -m pytest -q -m live
```

See `verification.md` for what was actually verified. This folder is a focused educational prototype. Authentication, rate limiting, durable memory, deployment, and production monitoring require additional engineering.
