"""
Sprawdza, czy projekt jest gotowy do pracy BEZ INTERNETU (wymóg zadania).

    python scripts/check_offline.py

Najlepiej uruchomić przy wyłączonym Wi-Fi. Sprawdza:
  1. biblioteki Pythona (pydantic, qrcode),
  2. pliki danych w repo (słownik ICD-10, role, stany, komórki macierzy, personel),
  3. bazę: migracje, dane startowe, dziennik audytowy,
  4. pełny przepływ: rejestracja pacjenta → triaż SALT → przydział → kod QR (na kopii bazy w pamięci),
  5. lokalny serwer modelu językowego (Ollama na localhost) — tylko informacyjnie.
Nic nie łączy się z Internetem; jedyne połączenie to localhost:11434 (Ollama).
"""
import importlib
import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "  [OK]  ", "  [!!]  ", "  [XX]  "
failures = 0


def check(cond: bool, msg_ok: str, msg_fail: str, fatal: bool = True) -> bool:
    global failures
    if cond:
        print(OK + msg_ok)
    else:
        print((FAIL if fatal else WARN) + msg_fail)
        failures += fatal
    return cond


print("1. Biblioteki Pythona")
for mod, fatal in (("pydantic", True), ("segno", False)):
    try:
        importlib.import_module(mod)
        check(True, mod, "")
    except ImportError:
        check(False, "", f"brak {mod} — zainstaluj: pip install --no-index --find-links vendor/wheels -r requirements.txt",
              fatal)

print("\n2. Pliki danych (muszą być w repo — nie pobieramy ich w trakcie działania)")
DATA = ROOT / "data"
for name, min_size in (("icd10_pl.csv", 100_000), ("roles.json", 500), ("conditions.json", 1_000),
                       ("injury_cells.json", 1_000), ("injury_taxonomy.json", 1_000), ("seed.json", 500)):
    f = DATA / name
    check(f.exists() and f.stat().st_size >= min_size, f"data/{name}",
          f"brak data/{name}" + (" — uruchom raz (z Internetem): python scripts/import_icd10_pl.py"
                                  if name == "icd10_pl.csv" else ""))

if failures:
    sys.exit(f"\nNIEGOTOWE: {failures} problem(y) — popraw powyższe i uruchom ponownie.")

print("\n3. Baza danych (kopia w pamięci — nie zmienia data/medic.db)")
from medic.db import db as D  # noqa: E402

con = D.connect(path=":memory:")
v = con.execute("PRAGMA user_version").fetchone()[0]
check(v == len(D.MIGRATIONS), f"schemat v{v}", f"schemat v{v}, oczekiwano v{len(D.MIGRATIONS)}")
for table, minimum in (("staff", 1), ("inventory", 1), ("roles", 1), ("injury_cell", 50), ("icd10", 10_000)):
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    check(n >= minimum, f"{table}: {n}", f"{table}: {n} (za mało)")
n_inj = con.execute("SELECT COUNT(*) FROM icd10 WHERE region IS NOT NULL").fetchone()[0]
check(n_inj > 500, f"kody urazów powiązane z macierzą: {n_inj}", f"kody urazów w macierzy: {n_inj}")

print("\n4. Pełny przepływ offline")
from medic.db.models import RegisterPatientArgs  # noqa: E402
from medic.logic.assignment import plan_assignments  # noqa: E402
from medic.logic.card import build_card  # noqa: E402

args = RegisterPatientArgs(raw_report="test offline: noga urwana, tryska krew", can_walk=False, breathing=True,
                           severe_bleeding=True, injuries=[{"type": "amputation", "region": "lower_limb"}])
patient, _ = build_card(args, "P-TEST", con)
D.save_patient(con, patient)
check(patient.triage_color == "RED", f"triaż SALT: {patient.triage_color}, ICD-10: {patient.icd10}",
      f"triaż: {patient.triage_color}")
result = plan_assignments(con, ["P-TEST"], make_qr=False)
a = (result["assigned"] or [None])[0]
check(a is not None, f"przydział: {a['staff_name']} ({a['role']})" if a else "", "brak przydziału")
check(bool(a and a["qr_text"]), f"treść kodu QR: {len(a['qr_text'])} znaków" if a else "", "brak treści QR")
try:
    from medic.logic.qr_card import save_qr
    png = save_qr(a["qr_text"], "_test_offline")
    check(png is not None, f"PNG kodu QR: {png.relative_to(ROOT)}", "brak PNG (zainstaluj segno)", fatal=False)
    if png:
        png.unlink(missing_ok=True)
except Exception as e:   # noqa: BLE001
    check(False, "", f"kod QR: {e}", fatal=False)
check(D.verify_audit(con)[0], "dziennik audytowy (łańcuch hashy) spójny", "dziennik audytowy niespójny")

print("\n5. Lokalny model językowy (Ollama, localhost)")
try:
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
        models = [m["name"] for m in json.load(r).get("models", [])]
    check(bool(models), f"Ollama działa, modele: {', '.join(models)}",
          "Ollama działa, ale nie ma modeli — pobierz je PRZED odcięciem sieci (ollama pull ...)", fatal=False)
except OSError:
    check(False, "", "Ollama nie odpowiada na localhost:11434 — uruchom aplikację Ollama", fatal=False)

print("\n" + ("GOTOWE DO PRACY OFFLINE" if not failures else f"NIEGOTOWE: {failures} problem(y)"))
sys.exit(1 if failures else 0)
