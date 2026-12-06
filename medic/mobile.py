"""
FieldMedic na telefonie — czat wolontariusza z agentem w przeglądarce (bez IDE, bez internetu).

    python -m medic.mobile                    # http://localhost:8001
    python -m medic.mobile --host 0.0.0.0     # telefon w tej samej sieci / hotspot: http://<IP laptopa>:8001

Jak działa:
  * ten sam agent co w IDE (medic.agent.Agent + narzędzia + data/medic.db), model z .env (Ollama),
  * telefon wysyła wiadomość (POST /api/send), agent pracuje w wątku w tle,
  * strona co sekundę pyta o stan (GET /api/state): kroki narzędzi, pytanie o zgodę, odpowiedź,
  * propozycje (rejestracja, przydział, sprzęt, magazyn) czekają na przycisk Zatwierdź / Odrzuć
    na telefonie (POST /api/approve) — dopiero wtedy trafiają do bazy,
  * zdjęcie z aparatu telefonu (POST /api/photo) zapisuje się w data/zdjecia/, agent dostaje jego
    ścieżkę (rozpoznanie rany: classify_wound_photo), a po turze zdjęcie jest przypinane do karty
    pacjenta w bazie (pole notes: "Zdjęcie: data/zdjecia/....jpg").
Tylko biblioteka standardowa po stronie serwera i czysty HTML/JS na stronie — działa offline.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import os
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:          # python-dotenv opcjonalne: zmienne można ustawić w terminalu
    pass

APPROVAL_TIMEOUT_S = 600     # brak decyzji przez 10 min = odrzucone
PHOTO_DIR = ROOT / "data" / "zdjecia"
PHOTO_MAX_BYTES = 8_000_000  # telefon zmniejsza zdjęcie przed wysłaniem, to tylko zabezpieczenie
PHOTO_NAME_RE = re.compile(r"^[0-9a-f]{32}\.(jpg|png)$")


# =============================================================================
# Sesje rozmów
# =============================================================================

class Session:
    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []     # historia dla agenta (jak w ACP)
        self.items: list[dict[str, Any]] = []       # to, co widzi telefon: user / step / answer / error
        self.busy = False
        self.pending: dict[str, Any] | None = None  # {"id", "title", "summary"} gdy czekamy na zgodę
        self._decision: bool | None = None
        self._event = threading.Event()
        self.lock = threading.Lock()
        self.pending_photo: str | None = None       # zdjęcie bez karty (np. agent najpierw dopytywał)

    def add(self, kind: str, text: str, photo: str | None = None) -> None:
        with self.lock:
            item = {"kind": kind, "text": text}
            if photo:
                item["photo"] = photo
            self.items.append(item)

    # wywoływane z wątku agenta — blokuje, dopóki operator nie kliknie na telefonie
    def confirm(self, tool_name: str, title: str, summary: str) -> bool:
        with self.lock:
            self.pending = {"id": uuid.uuid4().hex, "tool": tool_name, "title": title, "summary": summary}
            self._decision = None
            self._event.clear()
        got = self._event.wait(APPROVAL_TIMEOUT_S)
        with self.lock:
            self.pending = None
            return bool(got and self._decision)

    def decide(self, approval_id: str, ok: bool) -> bool:
        with self.lock:
            if not self.pending or self.pending["id"] != approval_id:
                return False
            self._decision = ok
            self._event.set()
            return True

    def state(self, since: int) -> dict[str, Any]:
        with self.lock:
            return {"items": self.items[since:], "next": len(self.items),
                    "busy": self.busy, "pending": self.pending}


_sessions: dict[str, Session] = {}
_sessions_lock = threading.Lock()
_agent = None
_agent_lock = threading.Lock()


def get_session(sid: str) -> Session:
    with _sessions_lock:
        if sid not in _sessions:
            _sessions[sid] = Session()
        return _sessions[sid]


def get_agent():
    """Agent tworzony leniwie (przy pierwszej wiadomości), żeby serwer wstał nawet bez modelu."""
    global _agent
    with _agent_lock:
        if _agent is None:
            from medic.agent import Agent, AgentConfig
            from medic.llm_client import OpenAIModelClient
            from medic.prompts import SYSTEM_PROMPT
            _agent = Agent(
                OpenAIModelClient.from_environ(os.environ),
                SYSTEM_PROMPT,
                AgentConfig(max_iterations=int(os.getenv("MEDIC_MAX_ITERATIONS", "8")),
                            trace_file=ROOT / "logs" / "trace.jsonl"),
            )
        return _agent


def save_photo(data_url: str) -> str:
    """dataURL z telefonu -> plik w data/zdjecia/. Zwraca nazwę pliku."""
    _, _, b64 = data_url.partition(",")
    raw = base64.b64decode(b64 or data_url, validate=False)
    if len(raw) > PHOTO_MAX_BYTES:
        raise ValueError("zdjęcie za duże")
    if raw[:3] == b"\xff\xd8\xff":
        ext = "jpg"
    elif raw[:8] == b"\x89PNG\r\n\x1a\n":
        ext = "png"
    else:
        raise ValueError("to nie jest zdjęcie JPG/PNG")
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.{ext}"
    (PHOTO_DIR / name).write_bytes(raw)
    return name


def attach_photo(result, photo_rel: str) -> list[str]:
    """Przypina zdjęcie do kart pacjentów, których dotyczyła ta tura (register_patient).
    Robione w kodzie, a nie przez model, żeby zdjęcie nie przepadło, gdy model zapomni o image_path."""
    ids = []
    for tr in result.tool_results:
        r = tr.get("result") or {}
        if tr.get("tool") == "register_patient" and r.get("patient_id") and r.get("approved") is not False:
            ids.append(r["patient_id"])
    ids = list(dict.fromkeys(ids))
    if not ids:
        return []
    from medic.db import db
    con = db.connect()
    done = []
    try:
        for pid in ids:
            p = db.get_patient(con, pid)
            if p is None:                    # karta odrzucona przez operatora -> nie ma czego opisać
                continue
            note = f"Zdjęcie: {photo_rel}"
            if note in (p.notes or ""):
                continue
            p = p.model_copy(update={"notes": f"{p.notes or ''}\n{note}".strip()})
            db.save_patient(con, p, actor="operator")
            done.append(pid)
    finally:
        con.close()
    return done


def analyze_photo(photo_rel: str) -> tuple[str, str]:
    """YOLO na zdjęciu PRZED modelem językowym (jak w IDE). Zwraca (blok dla agenta, krótki tekst na telefon).

    Wynik trafia do wiadomości jako [ANALIZA ZDJĘCIA ...] — register_patient wycina ten blok z meldunku
    przy kontroli słów kluczowych, a model dostaje gotową podpowiedź zamiast samej ścieżki do pliku.
    Wewnątrz bloku nie może być znaku ']' (koniec bloku dla wyrażenia regularnego w register.py)."""
    import contextlib
    try:
        from medic.vision.wound_classifier import classify
        with contextlib.redirect_stdout(sys.stderr):      # biblioteki ML lubią pisać na stdout
            r = classify(str(ROOT / photo_rel))
    except Exception as exc:                               # brak modelu/onnxruntime, uszkodzony plik...
        print(f"[mobile] YOLO: {exc!r}", file=sys.stderr)
        reason = str(exc).replace("]", ")")[:200]
        return (f"[ANALIZA ZDJĘCIA: automatyczne rozpoznawanie niedostępne ({reason}). "
                f"Oceń ranę z opisu operatora. Plik: {photo_rel}]",
                f"📷 Rozpoznawanie zdjęcia niedostępne: {reason}")
    inj = r.get("injury") or {}
    others = ", ".join(f"{t['label_pl']} {t['confidence']:.0%}" for t in r.get("top", [])[1:])
    region = r.get("body_region") or {}
    parts = [f"{r['label_pl']}, pewność {r['confidence']:.0%}",
             f"sugerowane obrażenie: type={inj.get('type')}" + (f", severity={inj['severity']}" if inj.get("severity") else "")]
    if region:
        parts.append(f"okolica ciała: {region.get('region')} ({region.get('region_pl')}, {region.get('confidence', 0):.0%})")
    if others:
        parts.append(f"inne możliwości: {others}")
    if r.get("low_confidence"):
        parts.append("PEWNOŚĆ NISKA: dopytaj operatora, co to za rana")
    block = ("[ANALIZA ZDJĘCIA (YOLO offline, już wykonana, NIE wywołuj classify_wound_photo): "
             + "; ".join(parts).replace("]", ")")
             + f". Przy register_patient podaj image_path='{photo_rel}'. To podpowiedź, nie diagnoza.]")
    flag = " (niepewne)" if r.get("low_confidence") else ""
    return block, f"📷 YOLO: {r['label_pl']} {r['confidence']:.0%}{flag}"


def run_turn(session: Session, text: str, photo: str | None = None) -> None:
    session.add("user", text, photo)
    agent_text = text
    photo_rel = None
    if photo:
        photo_rel = f"data/zdjecia/{photo}"
        session.add("step", "📷 Analizuję zdjęcie…")
        block, short = analyze_photo(photo_rel)
        session.add("step", short)
        agent_text = f"{text}\n\n{block}"
    try:
        result = get_agent().run(
            session.history, agent_text,
            on_event=lambda e: session.add("step", e),
            confirm_proposal=session.confirm,
        )
        if result.final_answer:
            session.add("answer", result.final_answer)
        else:
            session.add("error", f"Nie udało się: {result.reason}")
        new_photo = photo_rel is not None
        if not photo_rel and session.pending_photo:
            photo_rel, session.pending_photo = session.pending_photo, None
        if photo_rel:
            linked = attach_photo(result, photo_rel)
            if linked:
                session.add("step", f"📎 Zdjęcie dołączone do karty: {', '.join(linked)}")
            elif new_photo:
                session.add("step", "📎 Zdjęcie zapisane — dołączy się do karty, gdy agent zarejestruje rannego.")
            if not linked:
                with session.lock:
                    session.pending_photo = photo_rel
    except Exception as exc:     # noqa: BLE001 — błąd agenta pokazujemy na telefonie, serwer działa dalej
        print(f"[mobile] agent crashed: {exc!r}", file=sys.stderr)
        session.add("error", f"Błąd agenta: {exc}")
    finally:
        with session.lock:
            session.busy = False


# =============================================================================
# Strona
# =============================================================================

PAGE = r"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#111418">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>FieldMedic</title>
<style>
  :root { --bg:#111418; --panel:#1a1f26; --line:#2a313b; --text:#e6e8eb; --muted:#8b95a3;
          --me:#2b4a7a; --red:#e5484d; --yellow:#f5c542; --green:#3dbb6c; --accent:#4f7fd1; }
  * { box-sizing:border-box; }
  html, body { height:100%; }
  body { margin:0; background:var(--bg); color:var(--text); font:16px/1.45 system-ui, sans-serif;
         display:flex; flex-direction:column; }
  header { display:flex; align-items:center; gap:10px; padding:12px 14px; border-bottom:1px solid var(--line);
           padding-top:max(12px, env(safe-area-inset-top)); }
  header h1 { font-size:17px; margin:0; }
  header .st { margin-left:auto; font-size:12px; color:var(--muted); }
  header button { background:none; border:1px solid var(--line); color:var(--muted); border-radius:6px;
                  padding:4px 10px; font-size:13px; }
  #log { flex:1; overflow-y:auto; padding:12px; display:flex; flex-direction:column; gap:8px; }
  .msg { max-width:88%; padding:9px 12px; border-radius:14px; white-space:pre-wrap; word-wrap:break-word; }
  .user { align-self:flex-end; background:var(--me); border-bottom-right-radius:4px; }
  .answer { align-self:flex-start; background:var(--panel); border:1px solid var(--line); border-bottom-left-radius:4px;
            white-space:normal; }
  .answer p { margin:0 0 6px; } .answer p:last-child { margin:0; }
  .answer ul, .answer ol { margin:4px 0; padding-left:20px; }
  .step { align-self:flex-start; color:var(--muted); font-size:13px; padding:2px 6px; }
  .error { align-self:flex-start; background:#3a1d20; border:1px solid var(--red); }
  .c-RED, .c-CZERWONY { color:var(--red); font-weight:700; }
  .c-YELLOW, .c-ŻÓŁTY { color:var(--yellow); font-weight:700; }
  .c-GREEN, .c-ZIELONY { color:var(--green); font-weight:700; }
  .typing { align-self:flex-start; color:var(--muted); font-size:13px; padding:2px 6px; }
  .empty { margin:auto; text-align:center; color:var(--muted); padding:20px; }
  .empty b { color:var(--text); }
  #approve { margin:0 12px 8px; background:#2a2410; border:1px solid var(--yellow); border-radius:12px; padding:12px; }
  #approve[hidden] { display:none; }
  #approve .t { font-weight:700; margin-bottom:4px; }
  #approve .s { font-size:14px; color:#d9d2b8; white-space:pre-wrap; max-height:30vh; overflow-y:auto; }
  #approve .b { display:flex; gap:8px; margin-top:10px; }
  #approve button { flex:1; padding:12px; border-radius:10px; border:none; font:700 16px system-ui, sans-serif; }
  .yes { background:var(--green); color:#0b1a10; } .no { background:#3a4350; color:var(--text); }
  form { display:flex; gap:8px; padding:10px 12px; border-top:1px solid var(--line); background:var(--bg);
         padding-bottom:max(10px, env(safe-area-inset-bottom)); }
  textarea { flex:1; resize:none; background:var(--panel); color:var(--text); border:1px solid var(--line);
             border-radius:12px; padding:10px 12px; font:16px/1.35 system-ui, sans-serif; max-height:30vh; }
  form button { background:var(--accent); color:#fff; border:none; border-radius:12px; padding:0 16px;
                font:700 16px system-ui, sans-serif; }
  form button:disabled { opacity:.4; }
  .msg img { display:block; max-width:100%; max-height:240px; border-radius:10px; margin-bottom:6px; }
  #cam { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:0 12px; font-size:22px; }
  #preview { display:flex; align-items:center; gap:10px; margin:0 12px 6px; padding:6px; background:var(--panel);
             border:1px solid var(--line); border-radius:10px; font-size:14px; color:var(--muted); }
  #preview[hidden] { display:none; }
  #preview img { width:56px; height:56px; object-fit:cover; border-radius:8px; }
  #preview button { margin-left:auto; background:none; border:none; color:var(--text); font-size:20px; padding:4px 10px; }
  .quick { display:flex; gap:6px; padding:0 12px 6px; overflow-x:auto; }
  .quick button { white-space:nowrap; background:var(--panel); color:var(--text); border:1px solid var(--line);
                  border-radius:16px; padding:6px 12px; font-size:14px; }
</style>
</head>
<body>
<header>
  <h1>FieldMedic</h1>
  <span class="st" id="st"></span>
  <button id="newchat" title="Nowa rozmowa">Nowa</button>
</header>
<div id="log">
  <div class="empty" id="empty">Opisz rannego własnymi słowami, np.<br>
    <b>„mężczyzna leży, krwawi mocno z uda”</b><br>Asystent dopyta o resztę.</div>
</div>
<div id="approve" hidden>
  <div class="t" id="ap-t"></div>
  <div class="s" id="ap-s"></div>
  <div class="b"><button class="yes" id="ap-yes">Zatwierdź</button><button class="no" id="ap-no">Odrzuć</button></div>
</div>
<div class="quick" id="quick">
  <button>tak</button><button>nie</button><button>nie wiem</button><button>stan kolejki</button><button>stan magazynu</button>
</div>
<div id="preview" hidden><img id="pv-img" alt=""><span id="pv-t">Zdjęcie gotowe — dopisz opis i wyślij</span><button id="pv-x" type="button">✕</button></div>
<form id="f">
  <button id="cam" type="button" title="Zrób zdjęcie rany">📷</button>
  <input id="file" type="file" accept="image/*" capture="environment" hidden>
  <textarea id="txt" rows="1" placeholder="Meldunek albo odpowiedź…" enterkeyhint="send"></textarea>
  <button id="send">Wyślij</button>
</form>
<script>
let sid = null, next = 0, busy = false, pendingId = null, typing = null;
try { sid = localStorage.getItem("medic_sid"); } catch (e) {}
if (!sid) { sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)); save(); }
function save() { try { localStorage.setItem("medic_sid", sid); } catch (e) {} }

const log = document.getElementById("log");
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

// minimalny markdown odpowiedzi agenta: **pogrubienie**, listy "- " i "1. ", kolory triażu
function md(text) {
  const lines = esc(text).split("\n"); let html = "", list = null;
  const inline = s => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
    .replace(/\b(CZERWONY|ŻÓŁTY|ZIELONY|RED|YELLOW|GREEN)\b/g, '<span class="c-$1">$1</span>');
  for (const raw of lines) {
    const l = raw.trim(); const ul = l.match(/^[-•*]\s+(.*)/), ol = l.match(/^\d+[.)]\s+(.*)/);
    const want = ul ? "ul" : ol ? "ol" : null;
    if (list && want !== list) { html += `</${list}>`; list = null; }
    if (want) { if (!list) { html += `<${want}>`; list = want; } html += `<li>${inline((ul || ol)[1])}</li>`; }
    else if (l) html += `<p>${inline(l)}</p>`;
  }
  if (list) html += `</${list}>`;
  return html;
}

function add(item) {
  document.getElementById("empty")?.remove();
  const d = document.createElement("div");
  d.className = "msg " + item.kind;
  if (item.kind === "answer") d.innerHTML = md(item.text); else d.textContent = item.text;
  if (item.photo) { const im = document.createElement("img"); im.src = "/photo/" + item.photo; im.alt = "zdjęcie"; d.prepend(im); }
  if (item.kind === "step") d.className = "step";
  log.insertBefore(d, typing && typing.parentNode ? typing : null);
  log.scrollTop = log.scrollHeight;
}

function setBusy(b) {
  busy = b;
  document.getElementById("send").disabled = b;
  if (b && !typing) { typing = document.createElement("div"); typing.className = "typing"; typing.textContent = "Asystent pracuje…"; log.append(typing); }
  if (!b && typing) { typing.remove(); typing = null; }
  log.scrollTop = log.scrollHeight;
}

function showPending(p) {
  const box = document.getElementById("approve");
  if (!p) { box.hidden = true; pendingId = null; return; }
  if (p.id === pendingId) return;
  pendingId = p.id;
  document.getElementById("ap-t").textContent = p.title || "Zatwierdzić?";
  document.getElementById("ap-s").textContent = p.summary || "";
  box.hidden = false;
  if (navigator.vibrate) navigator.vibrate(150);
}

async function decide(ok) {
  const id = pendingId; if (!id) return;
  document.getElementById("approve").hidden = true;
  await fetch("/api/approve", {method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({session: sid, id, ok})});
  poll();
}
document.getElementById("ap-yes").onclick = () => decide(true);
document.getElementById("ap-no").onclick = () => decide(false);

let photo = null;   // nazwa pliku na serwerze, gdy zdjęcie czeka na wysłanie
async function send(text) {
  text = text.trim();
  if (!text && photo) text = "Zdjęcie rany";
  if (!text || busy) return;
  document.getElementById("txt").value = ""; grow();
  const ph = photo; clearPhoto();
  setBusy(true);
  try {
    const r = await fetch("/api/send", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({session: sid, text, photo: ph})});
    if (!r.ok) throw new Error((await r.json()).error || r.status);
  } catch (e) { add({kind:"error", text:"Nie wysłano: " + e.message}); setBusy(false); }
  poll();
}

async function poll() {
  const st = document.getElementById("st");
  try {
    const r = await fetch(`/api/state?session=${encodeURIComponent(sid)}&since=${next}`, {cache:"no-store"});
    const d = await r.json();
    for (const it of d.items) add(it);
    next = d.next; setBusy(d.busy); showPending(d.pending);
    st.textContent = ""; st.style.color = "";
  } catch (e) { st.textContent = "brak połączenia"; st.style.color = "var(--red)"; }
}

// --- zdjęcie: aparat telefonu -> zmniejszenie do 1600 px (JPEG) -> /api/photo
function clearPhoto() { photo = null; document.getElementById("preview").hidden = true; document.getElementById("file").value = ""; }
document.getElementById("cam").onclick = () => document.getElementById("file").click();
document.getElementById("pv-x").onclick = clearPhoto;
document.getElementById("file").onchange = async (e) => {
  const f = e.target.files && e.target.files[0]; if (!f) return;
  const pv = document.getElementById("preview"), t = document.getElementById("pv-t");
  pv.hidden = false; t.textContent = "Wysyłam zdjęcie…"; photo = null;
  try {
    const url = await shrink(f, 1600);
    document.getElementById("pv-img").src = url;
    const r = await fetch("/api/photo", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({session: sid, data: url})});
    const d = await r.json(); if (!r.ok) throw new Error(d.error || r.status);
    photo = d.name; t.textContent = "Zdjęcie gotowe — dopisz opis (np. kto to) i wyślij";
  } catch (err) { t.textContent = "Nie udało się wysłać zdjęcia: " + err.message; }
};
function shrink(file, max) {
  return new Promise((ok, fail) => {
    const img = new Image(), u = URL.createObjectURL(file);
    img.onload = () => {
      const k = Math.min(1, max / Math.max(img.width, img.height));
      const c = document.createElement("canvas"); c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height); URL.revokeObjectURL(u);
      ok(c.toDataURL("image/jpeg", 0.85));
    };
    img.onerror = () => fail(new Error("nie można odczytać zdjęcia"));
    img.src = u;
  });
}

const txt = document.getElementById("txt");
function grow() { txt.style.height = "auto"; txt.style.height = Math.min(txt.scrollHeight, 160) + "px"; }
txt.addEventListener("input", grow);
txt.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(txt.value); } });
document.getElementById("f").onsubmit = e => { e.preventDefault(); send(txt.value); };
for (const b of document.querySelectorAll("#quick button")) b.onclick = () => send(b.textContent);
document.getElementById("newchat").onclick = () => {
  if (busy || !confirm("Zacząć nową rozmowę? Karty w bazie zostają.")) return;
  sid = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)); save();
  next = 0; log.replaceChildren(); showPending(null);
  const e = document.createElement("div"); e.className = "empty"; e.textContent = "Nowa rozmowa. Opisz rannego."; log.append(e);
};
poll(); setInterval(poll, 1000);
</script>
</body>
</html>
"""


# =============================================================================
# Serwer HTTP (biblioteka standardowa)
# =============================================================================

class Handler(BaseHTTPRequestHandler):
    def _json(self, code: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict[str, Any]:
        try:
            n = int(self.headers.get("Content-Length") or 0)
            data = json.loads(self.rfile.read(min(n, 12_000_000)) or b"{}")
            return data if isinstance(data, dict) else {}
        except (ValueError, json.JSONDecodeError):
            return {}

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/photo/"):
            name = self.path[len("/photo/"):].split("?")[0]
            f = PHOTO_DIR / name
            if not PHOTO_NAME_RE.match(name) or not f.is_file():
                return self._json(404, {"error": "brak zdjęcia"})
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png" if name.endswith(".png") else "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/state"):
            from urllib.parse import parse_qs, urlparse
            q = parse_qs(urlparse(self.path).query)
            sid = (q.get("session") or [""])[0][:64]
            if not sid:
                return self._json(400, {"error": "brak session"})
            since = int((q.get("since") or ["0"])[0] or 0)
            self._json(200, get_session(sid).state(max(0, since)))
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        data = self._body()
        sid = str(data.get("session") or "")[:64]
        if not sid:
            return self._json(400, {"error": "brak session"})
        session = get_session(sid)
        if self.path == "/api/photo":
            try:
                name = save_photo(str(data.get("data") or ""))
            except (ValueError, OSError) as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, {"ok": True, "name": name})
        if self.path == "/api/send":
            text = str(data.get("text") or "").strip()[:4000]
            photo = str(data.get("photo") or "") or None
            if photo and not (PHOTO_NAME_RE.match(photo) and (PHOTO_DIR / photo).is_file()):
                photo = None
            if not text:
                return self._json(400, {"error": "pusta wiadomość"})
            with session.lock:
                if session.busy:
                    return self._json(409, {"error": "asystent jeszcze odpowiada"})
                session.busy = True
            threading.Thread(target=run_turn, args=(session, text, photo), daemon=True).start()
            self._json(200, {"ok": True})
        elif self.path == "/api/approve":
            ok = session.decide(str(data.get("id") or ""), bool(data.get("ok")))
            self._json(200 if ok else 409, {"ok": ok})
        else:
            self._json(404, {"error": "not found"})

    def log_message(self, *args):   # bez logu każdego zapytania co sekundę
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="FieldMedic — czat z agentem na telefonie")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = dostęp z telefonu w tej samej sieci")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"FieldMedic mobile: http://localhost:{args.port}  "
          f"(model: {os.getenv('OPENAI_MODEL', 'qwen2.5:3b')}, Ctrl+C = koniec)")
    if args.host == "0.0.0.0":
        print("Na telefonie: http://<IP laptopa>:%d  (IP: hostname -I)" % args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()