# FieldMedic (`BHL-AI-h8ers`)

**Offline AI assistant for mass-casualty triage (SALT) and field hospital resource coordination**, built for the **12th BEST Hacking League** (AI track — Crisis Management).

FieldMedic connects to **JetBrains Air** over the **Agent Client Protocol (ACP / `stdio`)** or runs directly in the terminal (`scripts/chat.py`) and can display information in a browser dashboard. All clinical logic, triage scoring, specialist & supply allocation, wound image classification (YOLO ONNX), SQLite persistence, audit logging, and QR card generation run **100% locally without Internet access**.

> Detailed technical architecture, anti-hallucination guardrails, clinical modules, and database schema are documented in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

---

## Key Capabilities

- **SALT Mass-Casualty Triage (`RED` / `YELLOW` / `GREEN` / `BLACK`)**: Deterministic clinical algorithm (`medic/logic/salt_triage.py`) with automatic Polish keyword consistency checks, differential diagnosis warnings, and zero parameter guessing (missing vital signs produce concise numbered follow-up questions).
- **Deterministic Post-Triage Pipeline & Markdown Cards**: The local LLM is used strictly as a Polish natural-language-to-JSON extractor. Once a patient is classified, Python deterministically executes the right workflow (`RED`/`YELLOW` -> specialist + supplies + fallback QR; `GREEN` -> self-care + red flags + QR + supplies without wasting doctors; `BLACK` -> no staff/supplies allocated) and renders clean Markdown cards (`medic/render.py`).
- **Human-in-the-Loop Approvals (ACP & CLI)**: Every state-changing action — patient registration/update, specialist assignment/preemption, supply allocation, and manual inventory adjustment — requires explicit operator approval (`session/request_permission` `[Zatwierdź] / [Odrzuć]` in JetBrains Air or `[T/n]` in CLI) and creates a SQLite backup before writing.
- **Offline Wound Photo Classification (YOLO11 ONNX)**: Image paths attached in JetBrains Air or CLI are detected and classified deterministically *before* the LLM runs (`data/vision/wound_cls_yolo11s.onnx`, CPU-only via `onnxruntime`). Low-confidence predictions trigger an operator verification question instead of silently injecting an unconfirmed injury.
- **Offline QR Cards with Auto-Refresh**: Self-contained UTF-8 (ECI) QR codes (`data/qr/*.png`) readable by phone cameras with zero network access — separate profiles for **specialists** (clinical actions, ICD-10, red flags) and **patients** (self-care/bridge steps, red flags, live assignment status). Re-generated automatically when a specialist is assigned or preempted (`RED > YELLOW`).
- **Unified Status & Exportable Reports (Markdown / CSV for Excel)**: Single `get_status` tool covering triage queue (`overview`), patient card & **MIST** handover report (`patient`), doctor/staff load & availability (`staff`), warehouse stock & shortages (`inventory`), and report exports to `data/reports/` (`.md` / `.csv`).
- **Tamper-Evident Audit Log ("Black Box")**: Every action (proposals, approvals, rejections, triage decisions) is recorded in SQLite `audit_log` with a **SHA-256 hash chain** (`verify_audit`), alongside JSONL runtime traces in `logs/trace.jsonl`.

---

## Quick Start

### 1. Environment Setup (one-time)

Requires **Python 3.10+**.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> If PowerShell blocks script activation: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 2. Local Model Setup (Offline Mode — Ollama)

Install [Ollama](https://ollama.com/) and pull the recommended Polish-capable model (fits in ~4.7 GB RAM):

```bash
ollama pull qwen2.5:7b
```

Create a `.env` file in the repository root:

```env
# --- Offline mode (recommended for hackathon / no Internet) ---
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=qwen2.5:7b
OPENAI_API_KEY=ollama
OPENAI_TIMEOUT_SECONDS=120

# --- Paths ---
MEDIC_DB_PATH=data/medic.db
MEDIC_DOCS_DIR=data/tccc
MEDIC_LOG_DIR=logs

# --- Agent ---
MEDIC_MAX_ITERATIONS=6
```

> **Optional cloud mode (OpenAI API):** If you omit `OPENAI_BASE_URL` and provide `OPENAI_API_KEY=sk-...` with e.g. `OPENAI_MODEL=gpt-5-mini`, `medic/llm_client.py` automatically routes to `https://api.openai.com/v1` and disables `temperature` for reasoning models.

### 3. Initialize Database & Verify Offline Readiness

The SQLite database (`data/medic.db`, WAL mode) auto-initializes and runs migrations on first connection. You can also initialize or reset it manually (e.g. before a demo):

```bash
python -m medic.db          # initialize / run migrations + load seed & ICD-10
python -m medic.db --reset  # wipe data/medic.db and re-seed from scratch
```

Verify full offline readiness (best run with Wi-Fi turned off):

```bash
python scripts/check_offline.py
```

*(Optional, one-time with Internet)* Refresh the official Polish ICD-10 dictionary (`data/icd10_pl.csv`, already committed in the repo):
```bash
python scripts/import_icd10_pl.py
```

---

## Running FieldMedic

### Option A: JetBrains Air (ACP Server — Primary Interface)

Configure an ACP agent in JetBrains Air pointing to the repository virtual environment:
- **Command:** `/path/to/BHL-AI-h8ers/.venv/bin/python`
- **Arguments:** `-m medic`
- **Working directory:** `/path/to/BHL-AI-h8ers`

The ACP server (`medic/acp_server.py`) communicates over `stdio` (all logs go strictly to `stderr`).

### Option B: Interactive Terminal CLI

```bash
python scripts/chat.py
```

Supports full tool execution, deterministic Markdown output, and `[T/n]` operator approvals in the terminal.

### Option C: Live Read-Only Triage Board (Optional)

```bash
python -m medic.dashboard              # http://localhost:8000
python -m medic.dashboard --port 8080  # custom port
```

Reads the same SQLite WAL database every 3 seconds without blocking agent writes.

### Option D: Standalone Offline QR Generator

```bash
python -m medic.logic.qr_card Kowalski                   # auto: specialist if assigned, else patient
python -m medic.logic.qr_card "Jan Kowalski" --dla patient
python -m medic.logic.qr_card P-0001 --terminal          # render QR in terminal
```

## Mobile app (chat with the agent on a phone)

A volunteer talks to the agent in the phone's browser: they describe the casualty, answer questions,
take a photo of the wound and approve proposals with buttons. Under the hood it uses the same agent, tools
and database (`data/medic.db`) as JetBrains Air. The server uses only the Python standard library.

```bash
python -m medic.mobile --host 0.0.0.0      # chat: port 8001
hostname -I                                # the laptop's address on the network
```

On a phone connected to the same network, open `http://<laptop_IP>:8001` (include the `http://`).

- The model is configured the same way as for the agent, in `.env` (`OPENAI_BASE_URL`, `OPENAI_MODEL`).
- Photos are saved to `data/zdjecia/` and attached to the patient once the card is approved (`notes` field).
- Without `--host 0.0.0.0` the page works only on the laptop itself (`http://localhost:8001`).
- Public networks often block traffic between devices. If so, connect the laptop to the phone's hotspot.
  If the phone still can't connect, check the firewall (`sudo ufw allow 8001/tcp`).
---

## Agent Tools

| Tool | Purpose | Approval Required |
|---|---|---|
| `register_patient` | Register or update a casualty, run SALT triage, keyword/photo consistency checks, ICD-10 & injury matrix lookup | Yes (when finalized) |
| `get_status` | Unified read & export tool: `overview` (SALT queue), `patient` (card + MIST report), `staff` (free/busy doctors), `inventory` (stock & shortages), `export` (`markdown` / `csv`) | No (read-only) |
| `assign_specialists` | Match `RED`/`YELLOW` casualties to qualified, least-loaded staff; supports `RED > YELLOW` preemption and auto-refreshes QR codes | Yes |
| `allocate_supplies` | Match medical supplies from inventory to casualty injuries/triage priority with low-stock warnings | Yes |
| `patient_guidance` | Generate/refresh specialist or patient self-care instructions, red flags, and offline UTF-8 QR PNG | No |
| `manage_inventory` | Record manual stock issue (`use`), restock (`restock`), or correction (`set`) | Yes |
| `relieve_staff` | Suggest handing off `YELLOW`/`GREEN` patients from overloaded/fatigued doctors and rotating rested staff | No (proposal) |
| `release_patient` | Mark casualty `evacuated` or `deceased` and free assigned staff capacity | Direct action |
| *(pre-LLM)* `classify_wound_photo` | Runs automatically in Python before LLM when a photo path is detected (with JetBrains Air duplicate attachment deduplication) | Automatic |

---

## Scanning Offline QR Codes

QR codes store plain UTF-8 text (with ECI marker, up to ~1200 chars) directly inside the matrix — no URLs, no server, no Internet required.

- **iPhone (offline):** The default Camera app tries to search plain text in Safari. Create a 3-step shortcut in Apple **Shortcuts**:
  1. **Scan QR or Barcode**
  2. **Get Text from Input**
  3. **Quick Look** -> Add to Home Screen (e.g. *"Patient Scanner"*).
- **Android (offline):** Use an offline QR scanner (e.g. **Binary Eye** or built-in Samsung scanner; avoid Google Lens).

---

## Offline Packaging (Zero-Internet Machine)

Before disconnecting from the network:
```bash
pip download -r requirements.txt -d vendor/wheels
ollama pull qwen2.5:7b
```
On the offline machine (same OS & Python version):
```bash
pip install --no-index --find-links vendor/wheels -r requirements.txt
```

---

## Repository Layout

```text
medic/
├── __main__.py              # ACP server entry point (`python -m medic`)
├── acp_server.py            # JetBrains Air ACP server + request_permission HITL
├── agent.py                 # Tool loop, pre-LLM YOLO vision, deterministic post-triage pipeline
├── llm_client.py            # OpenAI Responses API client (Ollama & OpenAI) + rolling context cap
├── prompts.py               # Compact Polish system prompt for JSON extraction
├── render.py                # Deterministic Markdown card & tool output renderer
├── constants.py             # Shared enums (TriageColor, InjuryType, PatientStatus, etc.)
├── dashboard.py             # Optional read-only HTTP triage board (stdlib only)
├── db/                      # SQLite WAL persistence, migrations, Pydantic models, SHA-256 audit
├── logic/                   # SALT triage, injury matrix, consistency, differential, self-care, QR
├── tools/                   # Agent tools + Human-in-the-loop approvals.py
└── vision/                  # Offline ONNX/YOLO wound & body-region classifiers
data/                        # Seed staff/inventory, roles, injury cells, conditions, ICD-10 PL, ONNX models
docs/
├── ARCHITECTURE.md          # Full technical documentation
└── wound_model/             # YOLO training metrics & confusion matrices
scripts/                     # chat.py (CLI), check_offline.py, import_icd10_pl.py, smoke_test.py
```

---

## Troubleshooting

| Symptom | Cause / Fix |
|---|---|
| `ModuleNotFoundError: No module named 'medic'` | Run commands from the repository root using `python -m ...`. |
| `Error code: 404 - model '...' not found` | Check `.env`: for local Ollama set `OPENAI_BASE_URL=http://localhost:11434/v1` and `OPENAI_MODEL=qwen2.5:7b` (after `ollama pull qwen2.5:7b`). |
| `request exceeds available context size (4096)` | Compact schemas + `get_status` + `MEDIC_MAX_HISTORY_CHARS=4500` keep requests under ~3000 tokens; restart the ACP session if an old process is still running. |
| `ICD-10: 0` | Run `python scripts/import_icd10_pl.py` or ensure `data/icd10_pl.csv` is present, then `python -m medic.db --reset`. |
| `database is locked` | Another process holds a write lock; close extra instances (DB runs in WAL mode). |
| Schema mismatch after `git pull` | Run `python -m medic.db --reset`. |
