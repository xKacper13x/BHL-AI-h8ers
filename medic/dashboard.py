"""
Panel podglądu FieldMedic — tablica rannych na żywo (tylko do odczytu).

    python -m medic.dashboard                 # http://localhost:8000
    python -m medic.dashboard --port 8080
    python -m medic.dashboard --host 0.0.0.0  # dostęp z innych komputerów w sieci lokalnej

Jak działa:
  * agent zapisuje karty do data/medic.db (nic w agencie nie trzeba zmieniać),
  * ten proces otwiera TĘ SAMĄ bazę tylko do odczytu,
  * strona co 3 s pyta /api/board i przerysowuje tablicę (polling).
Baza działa w trybie WAL, więc odczyt z panelu nie blokuje zapisów agenta.
Bez zewnętrznych bibliotek — działa offline.
"""
import argparse
import json
import sqlite3
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from medic.db import db
from Qr import qr_svg

REFRESH_SECONDS = 3
QR_COLORS = {"GREEN", "YELLOW"}        # kod QR tylko dla czekających (zielony / żółty)
COLOR_NAME = {"RED": "CZERWONY", "YELLOW": "ŻÓŁTY", "GREEN": "ZIELONY", "BLACK": "CZARNY"}

INJURY_PL = {
    "amputation": "amputacja", "gunshot_wound": "rana postrzałowa", "penetrating_wound": "rana kłuta",
    "bleeding_wound": "rana krwawiąca", "open_fracture": "złamanie otwarte", "closed_fracture": "złamanie",
    "burn": "oparzenie", "head_injury": "uraz głowy", "chest_injury": "uraz klatki", "abdominal_injury": "uraz brzucha",
    "minor_wound": "otarcie", "sprain": "skręcenie/stłuczenie", "other": "nieokreślone",
}
REGION_PL = {
    "head": "głowa", "neck": "szyja", "chest": "klatka", "abdomen_pelvis": "brzuch/miednica", "spine": "kręgosłup",
    "junctional": "pachwina/pacha", "upper_limb": "ręka", "lower_limb": "noga", "multiple": "wiele okolic",
}


# Dane

_lock = threading.Lock()
_con: sqlite3.Connection | None = None


def _connection(path: Path) -> sqlite3.Connection:
    global _con
    if _con is None:
        _con = db.connect(path, do_seed=False)   # bez seedowania: panel niczego nie zapisuje
    return _con


def _injuries(raw: str | None) -> str:
    try:
        items = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return ""
    parts = []
    for inj in items:
        name = INJURY_PL.get(inj.get("type"), inj.get("type") or "?")
        if "podejrzen" in (inj.get("note") or "").lower():
            name += " (podejrz.)"
        region = REGION_PL.get(inj.get("region") or "")
        parts.append(f"{name} — {region}" if region else name)
    return "; ".join(parts)


def board(path: Path) -> dict:
    now = datetime.now()
    with _lock:
        con = _connection(path)
        rows = db.triage_board(con)
        staff = [dict(r) for r in con.execute("SELECT * FROM staff ORDER BY id")]
        inventory = [dict(r) for r in con.execute("SELECT * FROM inventory ORDER BY id")]

    patients, counts = [], {"RED": 0, "YELLOW": 0, "GREEN": 0, "BLACK": 0, "NONE": 0}
    for r in rows:
        color = r.get("triage_color") or "NONE"
        counts[color] = counts.get(color, 0) + 1
        patients.append({
            "id": r["id"],
            "label": r.get("label") or r.get("description") or "",
            "color": color,
            "reason": r.get("triage_reason") or "",
            "injuries": _injuries(r.get("injuries")),
            "staff": r.get("staff_name") or "",
            "status": r.get("status") or "",
            "created_at": (r.get("created_at") or "")[:16],
            "tourniquet_time": r.get("tourniquet_time") or "",
            "notes": r.get("notes") or "",
        })

    for s in staff:
        try:
            s["competencies"] = json.loads(s.get("competencies") or "[]")
        except json.JSONDecodeError:
            s["competencies"] = []
    for it in inventory:
        it["low"] = it["quantity"] < it["min_quantity"]

    return {
        "time": now.strftime("%H:%M:%S"),
        "counts": counts,
        "patients": patients,
        "staff": staff,
        "inventory": inventory,
    }


def card_qr(path: Path, patient_id: str) -> dict | None:
    """Kod QR z danymi karty — działa bez sieci (dane są w samym kodzie)."""
    with _lock:
        con = _connection(path)
        row = con.execute(
            """SELECT p.*, s.name AS staff_name FROM patients p
               LEFT JOIN staff s ON s.id = p.assigned_staff_id WHERE p.id = ?""", (patient_id,)
        ).fetchone()
    if row is None or row["triage_color"] not in QR_COLORS:
        return None
    r = dict(row)
    lines = [
        "FieldMedic — karta rannego",
        f"{r['id']} | {COLOR_NAME[r['triage_color']]}",
    ]
    if r.get("label"):
        lines.append(r["label"][:80])
    injuries = _injuries(r.get("injuries"))
    if injuries:
        lines.append(f"Obrażenia: {injuries[:160]}")
    if r.get("tourniquet_time"):
        lines.append(f"Staza: {r['tourniquet_time']}")
    if r.get("staff_name"):
        lines.append(f"Opieka: {r['staff_name']}")
    if r.get("created_at"):
        lines.append(f"Przyjęty: {r['created_at'][:16]}")
    text = "\n".join(lines)
    return {"id": r["id"], "color": r["triage_color"], "text": text, "svg": qr_svg(text)}


# =============================================================================
# Strona
# =============================================================================

PAGE = r"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FieldMedic — tablica rannych</title>
<style>
  :root { --bg:#111418; --panel:#1a1f26; --line:#2a313b; --text:#e6e8eb; --muted:#8b95a3;
          --red:#e5484d; --yellow:#f5c542; --green:#3dbb6c; --black:#5b6470; --none:#4f7fd1; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:14px/1.4 system-ui, sans-serif; }
  header { display:flex; align-items:center; gap:24px; padding:14px 20px; border-bottom:1px solid var(--line); }
  h1 { font-size:18px; margin:0; letter-spacing:.3px; }
  .counts { display:flex; gap:8px; }
  .count { padding:4px 10px; border-radius:6px; font-weight:700; color:#111; }
  .time { margin-left:auto; color:var(--muted); font-variant-numeric:tabular-nums; }
  .time.stale { color:var(--red); }
  main { display:grid; grid-template-columns: 1fr 340px; gap:16px; padding:16px 20px; }
  section { background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }
  h2 { font-size:13px; text-transform:uppercase; letter-spacing:.8px; color:var(--muted); margin:0;
       padding:10px 14px; border-bottom:1px solid var(--line); }
  table { width:100%; border-collapse:collapse; }
  td, th { padding:8px 12px; border-bottom:1px solid var(--line); vertical-align:top; text-align:left; }
  th { font-size:12px; color:var(--muted); font-weight:600; }
  tr:last-child td { border-bottom:none; }
  .badge { display:inline-block; min-width:78px; text-align:center; padding:3px 8px; border-radius:5px;
           font-weight:700; font-size:12px; color:#111; }
  .RED { background:var(--red); } .YELLOW { background:var(--yellow); } .GREEN { background:var(--green); }
  .BLACK { background:var(--black); color:#fff; } .NONE { background:var(--none); color:#fff; }
  tr.row-RED td:first-child { box-shadow: inset 4px 0 0 var(--red); }
  .id { font-weight:700; font-variant-numeric:tabular-nums; white-space:nowrap; }
  td:last-child, .badge { white-space:nowrap; }
  .muted { color:var(--muted); font-size:12px; }
  .new { animation: flash 2s ease-out; }
  @keyframes flash { from { background:#2d3b52; } to { background:transparent; } }
  .side { display:flex; flex-direction:column; gap:16px; }
  .low td { color:var(--red); font-weight:600; }
  .off { opacity:.45; }
  .bar { height:6px; background:var(--line); border-radius:3px; overflow:hidden; margin-top:4px; }
  .bar > div { height:100%; background:var(--green); }
  .bar > div.full { background:var(--red); }
  .empty { padding:24px; color:var(--muted); text-align:center; }
  @media (max-width: 1000px) { main { grid-template-columns: 1fr; } }
  .qrbtn { margin-top:6px; background:#2a313b; color:var(--text); border:1px solid #3a4350; border-radius:5px;
           padding:2px 8px; font-size:12px; cursor:pointer; }
  .qrbtn:hover { background:#3a4350; }
  #modal { position:fixed; inset:0; background:rgba(0,0,0,.6); display:flex; align-items:center; justify-content:center; }
  #modal[hidden] { display:none; }
  .card { background:#fff; color:#111; border-radius:12px; padding:20px; width:340px; text-align:center; }
  .card .qr svg { width:260px; height:260px; }
  .card pre { text-align:left; white-space:pre-wrap; font:12px/1.4 system-ui, sans-serif; margin:10px 0; }
  .card .actions { display:flex; gap:8px; justify-content:center; }
  .card button { padding:6px 14px; border-radius:6px; border:1px solid #bbb; background:#f2f2f2; cursor:pointer; }
  @media print { body > *:not(#modal) { display:none !important; } #modal { position:static; background:none; }
                 .card .actions { display:none; } }
</style>
</head>
<body>
<header>
  <h1>FieldMedic — tablica rannych</h1>
  <div class="counts" id="counts"></div>
  <div class="time" id="time">łączenie…</div>
</header>
<main>
  <section>
    <h2>Kolejka (od najpilniejszych)</h2>
    <table>
      <thead><tr><th>Kolor</th><th>Pacjent</th><th>Obrażenia / powód</th><th>Opieka</th><th>Przyjęty</th></tr></thead>
      <tbody id="patients"></tbody>
    </table>
    <div class="empty" id="empty" hidden>Brak rannych w kolejce.</div>
  </section>
  <div class="side">
    <section>
      <h2>Personel</h2>
      <table><tbody id="staff"></tbody></table>
    </section>
    <section>
      <h2>Magazyn</h2>
      <table><tbody id="inventory"></tbody></table>
    </section>
  </div>
</main>
<div id="modal" hidden>
  <div class="card">
    <div class="qr" id="qr"></div>
    <pre id="qrtext"></pre>
    <div class="actions"><button onclick="window.print()">Drukuj</button><button onclick="closeQr()">Zamknij</button></div>
  </div>
</div>
<script>
const REFRESH_MS = __REFRESH__ * 1000;
const COLOR_PL = { RED:"CZERWONY", YELLOW:"ŻÓŁTY", GREEN:"ZIELONY", BLACK:"CZARNY", NONE:"DO OCENY" };
let known = new Set();

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;   // textContent: bez wstrzykiwania HTML
  return e;
}

function renderCounts(c) {
  const box = document.getElementById("counts"); box.replaceChildren();
  for (const k of ["RED","YELLOW","GREEN","NONE","BLACK"]) {
    if (!c[k]) continue;
    box.append(el("span", "count " + k, `${COLOR_PL[k]} ${c[k]}`));
  }
}

function renderPatients(list) {
  const body = document.getElementById("patients"); body.replaceChildren();
  document.getElementById("empty").hidden = list.length > 0;
  const now = new Set();
  for (const p of list) {
    now.add(p.id + p.color);
    const tr = el("tr", "row-" + p.color + (known.size && !known.has(p.id + p.color) ? " new" : ""));
    const badge = el("td");
    badge.append(el("span", "badge " + p.color, COLOR_PL[p.color] || p.color));
    tr.append(badge);

    const who = el("td");
    who.append(el("div", "id", p.id), el("div", "muted", p.label));
    if (p.color === "GREEN" || p.color === "YELLOW") {
      const b = el("button", "qrbtn", "QR");
      b.onclick = () => openQr(p.id);
      who.append(b);
    }
    tr.append(who);

    const what = el("td");
    if (p.injuries) what.append(el("div", null, p.injuries));
    if (p.reason) what.append(el("div", "muted", p.reason));
    if (p.notes) what.append(el("div", "muted", p.notes));
    tr.append(what);

    tr.append(el("td", p.staff ? null : "muted", p.staff || "—"));

    const time = el("td");
    if (p.created_at) time.append(el("div", null, p.created_at));
    if (p.tourniquet_time) time.append(el("div", "muted", "staza: " + p.tourniquet_time));
    tr.append(time);
    body.append(tr);
  }
  known = now;
}

function renderStaff(list) {
  const body = document.getElementById("staff"); body.replaceChildren();
  for (const s of list) {
    const tr = el("tr", s.on_duty ? null : "off");
    const td = el("td");
    td.append(el("div", null, s.name), el("div", "muted", s.role + (s.on_duty ? "" : " — poza dyżurem")));
    const bar = el("div", "bar"), fill = el("div", s.current_load >= s.max_load ? "full" : null);
    fill.style.width = Math.min(100, 100 * s.current_load / Math.max(1, s.max_load)) + "%";
    bar.append(fill); td.append(bar);
    tr.append(td, el("td", "muted", `${s.current_load}/${s.max_load}`));
    body.append(tr);
  }
}

function renderInventory(list) {
  const body = document.getElementById("inventory"); body.replaceChildren();
  const sorted = [...list].sort((a, b) => (b.low - a.low));
  for (const it of sorted) {
    const tr = el("tr", it.low ? "low" : null);
    tr.append(el("td", null, (it.low ? "⚠ " : "") + it.name), el("td", null, `${it.quantity}/${it.min_quantity} ${it.unit}`));
    body.append(tr);
  }
}

async function openQr(id) {
  try {
    const r = await fetch("/api/qr/" + encodeURIComponent(id), { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const d = await r.json();
    document.getElementById("qr").innerHTML = d.svg;          // SVG generowany przez nasz serwer
    document.getElementById("qrtext").textContent = d.text;
    document.getElementById("modal").hidden = false;
  } catch (e) { alert("Nie udało się utworzyć kodu QR (" + e.message + ")"); }
}
function closeQr() { document.getElementById("modal").hidden = true; }
document.getElementById("modal").onclick = (e) => { if (e.target.id === "modal") closeQr(); };
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeQr(); });

async function refresh() {
  const t = document.getElementById("time");
  try {
    const r = await fetch("/api/board", { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const d = await r.json();
    renderCounts(d.counts);
    renderPatients(d.patients);
    renderStaff(d.staff);
    renderInventory(d.inventory);
    t.textContent = "odświeżono " + d.time; t.classList.remove("stale");
  } catch (e) {
    t.textContent = "brak połączenia z panelem"; t.classList.add("stale");
  }
}
refresh();
setInterval(refresh, REFRESH_MS);
</script>
</body>
</html>
""".replace("__REFRESH__", str(REFRESH_SECONDS))


# =============================================================================
# Serwer HTTP (biblioteka standardowa)
# =============================================================================


def make_handler(db_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/api/qr/"):
                pid = unquote(self.path[len("/api/qr/"):].split("?")[0])
                card = card_qr(db_path, pid)
                if card is None:
                    self._send(404, json.dumps({"error": "kod QR tylko dla zielonych i żółtych"}).encode(),
                               "application/json")
                else:
                    self._send(200, json.dumps(card, ensure_ascii=False).encode("utf-8"),
                               "application/json; charset=utf-8")
            elif self.path.startswith("/api/board"):
                try:
                    data = json.dumps(board(db_path), ensure_ascii=False, default=str)
                    self._send(200, data.encode("utf-8"), "application/json; charset=utf-8")
                except Exception as exc:
                    print(f"[dashboard] błąd odczytu bazy: {exc!r}", file=sys.stderr)
                    self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, *args):   # bez logu każdego zapytania co 3 s
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="FieldMedic — tablica rannych (tylko do odczytu)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = dostęp z sieci lokalnej")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", type=Path, default=db.DB_PATH, help="ścieżka do bazy (domyślnie data/medic.db)")
    args = ap.parse_args()

    if not args.db.exists():
        sys.exit(f"Brak bazy {args.db}. Uruchom najpierw: python -m medic.db")
    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.db))
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"FieldMedic panel: http://{shown}:{args.port}  (baza: {args.db}, Ctrl+C = koniec)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()