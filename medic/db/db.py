"""
Lokalna baza SQLite agenta: pacjenci, personel, magazyn + dziennik audytowy.

Użycie (z katalogu głównego repo):
    python -m medic.db              # tworzy/migruje data/medic.db i wgrywa data/seed.json
    python -m medic.db --reset      # usuwa bazę i zakłada od nowa

W kodzie agenta:
    from medic.db.db import connect
    con = connect()              # migracje + seed wykonują się automatycznie
"""
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

# medic/db/db.py → katalog główny projektu (ścieżki niezależne od katalogu roboczego IDE)
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "medic.db"
SEED_PATH = DATA_DIR / "seed.json"
BACKUP_DIR = DATA_DIR / "backups"

# ---------------------------------------------------------------------------
# MIGRACJE — tylko dopisuj na końcu listy, nigdy nie zmieniaj istniejących.
# Numer wersji schematu = PRAGMA user_version.
# ---------------------------------------------------------------------------
MIGRATIONS = [
    # v1: personel
    """
    CREATE TABLE staff (
        id            TEXT PRIMARY KEY,
        name          TEXT NOT NULL,
        role          TEXT NOT NULL,
        competencies  TEXT NOT NULL DEFAULT '[]',          -- JSON: ["tccc","iv_access",...]
        current_load  INTEGER NOT NULL DEFAULT 0,          -- ilu pacjentów ma teraz
        max_load      INTEGER NOT NULL DEFAULT 3,
        fatigue       INTEGER NOT NULL DEFAULT 0 CHECK (fatigue BETWEEN 0 AND 10),
        on_duty       INTEGER NOT NULL DEFAULT 1 CHECK (on_duty IN (0,1)),
        updated_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
    );
    """,
    # v2: pacjenci (karta TCCC + triaż + status)
    """
    CREATE TABLE patients (
        id                 TEXT PRIMARY KEY,               -- np. P-0001 / numer z karty
        display_name       TEXT,                           -- nazwisko albo opis, gdy nieznany
        unit               TEXT,
        mechanism          TEXT,                           -- mechanizm urazu: wybuch, GSW, wypadek...
        injuries           TEXT NOT NULL DEFAULT '[]',     -- JSON: [{"region":"lewe udo","type":"laceration"}]
        vitals             TEXT NOT NULL DEFAULT '{}',     -- JSON: {"hr":120,"sbp":90,"spo2":94,"rr":24,"avpu":"V"}
        treatments         TEXT NOT NULL DEFAULT '[]',     -- JSON: [{"time":"...","action":"staza","detail":"..."}]
        tourniquet_time    TEXT,                           -- ISO czas założenia stazy (NULL = brak)
        triage             TEXT NOT NULL DEFAULT 'UNK'
                           CHECK (triage IN ('T1','T2','T3','T4','UNK')),
        status             TEXT NOT NULL DEFAULT 'waiting'
                           CHECK (status IN ('waiting','in_treatment','awaiting_evac',
                                             'evacuated','deceased')),
        assigned_staff_id  TEXT REFERENCES staff(id) ON DELETE SET NULL,
        location           TEXT,                           -- np. MGRS albo opis
        notes              TEXT,
        created_at         TEXT NOT NULL DEFAULT (datetime('now','localtime')),
        updated_at         TEXT NOT NULL DEFAULT (datetime('now','localtime'))
    );
    CREATE INDEX idx_patients_triage_status ON patients(triage, status);
    CREATE INDEX idx_patients_staff ON patients(assigned_staff_id);
    """,
    # v3: magazyn
    """
    CREATE TABLE inventory (
        id            TEXT PRIMARY KEY,
        name          TEXT NOT NULL,
        category      TEXT NOT NULL,
        quantity      INTEGER NOT NULL DEFAULT 0 CHECK (quantity >= 0),
        unit          TEXT NOT NULL DEFAULT 'szt',
        min_quantity  INTEGER NOT NULL DEFAULT 0,          -- poniżej = alarm o braku
        updated_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
    );
    """,
    # v4: dziennik audytowy z łańcuchem hashy ("czarna skrzynka")
    """
    CREATE TABLE audit_log (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        ts         TEXT NOT NULL DEFAULT (datetime('now','localtime')),
        actor      TEXT NOT NULL,                          -- 'agent' / 'operator' / id personelu
        action     TEXT NOT NULL,                          -- np. 'patient.update', 'inventory.use'
        payload    TEXT NOT NULL DEFAULT '{}',             -- JSON z parametrami
        prev_hash  TEXT NOT NULL,
        hash       TEXT NOT NULL
    );
    """,
    # v5: wiek pacjenta (potrzebny do START / JumpSTART)
    "ALTER TABLE patients ADD COLUMN age INTEGER;",
    # v6: słownik kodów urazów ICD-10-CM z macierzą CDC (okolica × rodzaj)
    #     wypełniany przez: python scripts/import_icd10_matrix.py
    """
    CREATE TABLE icd10_injury (
        code         TEXT PRIMARY KEY,          -- np. S72.001A
        category     TEXT NOT NULL,             -- 3 znaki, np. S72
        description  TEXT NOT NULL,             -- opis CDC (EN)
        body_l1      TEXT, body_l2 TEXT, body_l3 TEXT,   -- okolica wg CDC
        nature_l1    TEXT, nature_l2 TEXT,               -- rodzaj wg CDC
        region       TEXT,                      -- nasze id z injury_taxonomy.json
        nature       TEXT                       -- nasze id z injury_taxonomy.json
    );
    CREATE INDEX idx_icd10_category ON icd10_injury(category);
    CREATE INDEX idx_icd10_region_nature ON icd10_injury(region, nature);
    """,
    # v7: rozpoznane stany nagłe pacjenta (id z data/conditions.json)
    "ALTER TABLE patients ADD COLUMN conditions TEXT NOT NULL DEFAULT '[]';",
    # v8: karta pacjenta wg tabeli podziału odpowiedzialności zespołu
    #     + komórki macierzy urazów z objawami (injury_cell)
    """
    CREATE TABLE patients_new (
        id                 TEXT PRIMARY KEY,
        incident_id        TEXT,                      -- deduplikacja: wspólne zdarzenie
        -- register_patient (LLM z opisu)
        raw_report         TEXT,                      -- oryginalny meldunek, słowo w słowo
        description        TEXT,                      -- oczyszczony opis
        label              TEXT,                      -- krótka etykieta, np. "mężczyzna ~60, niebieska kurtka"
        mechanism          TEXT,
        age                INTEGER,
        injuries           TEXT NOT NULL DEFAULT '[]', -- JSON: [{type, region, severity, note, nature, cell_id, icd10}]
        injury_tags        TEXT NOT NULL DEFAULT '[]', -- JSON: wartości InjuryType (medic/constants.py)
        conditions         TEXT NOT NULL DEFAULT '[]', -- JSON: id stanów nagłych (data/conditions.json)
        treatment_given    TEXT NOT NULL DEFAULT '[]', -- JSON: [{time, action, item_id, by}]
        -- register_patient: pola START i krwawienia
        can_walk           INTEGER CHECK (can_walk IN (0,1)),
        breathing          INTEGER CHECK (breathing IN (0,1)),
        resp_rate          INTEGER,
        perfusion          TEXT CHECK (perfusion IN ('ok','poor')),          -- tętno promieniowe / nawrót kapilarny
        mental_status      TEXT CHECK (mental_status IN ('A','V','P','U')),  -- AVPU
        severe_bleeding    INTEGER CHECK (severe_bleeding IN (0,1)),
        bleeding_site      TEXT,                      -- id okolicy
        tourniquet_time    TEXT,
        -- register_patient: liczone przez kod (nie LLM)
        triage_color       TEXT CHECK (triage_color IN ('RED','YELLOW','GREEN','BLACK')),  -- NULL = nieoceniony
        triage_algorithm   TEXT,                      -- 'SALT' (medic/constants.py)
        triage_reason      TEXT,
        evac_priority      TEXT CHECK (evac_priority IN ('urgent','priority','routine','none')),
        required_role      TEXT,                      -- kompetencja z seed.json
        reassessed_at      TEXT,
        -- assign_specialists / allocate_supplies / warstwa ACP
        status             TEXT NOT NULL DEFAULT 'waiting'
                           CHECK (status IN ('waiting','assigned','evacuated','deceased')),
        proposal           TEXT,                      -- JSON: propozycja czekająca na zgodę operatora
        assigned_staff_id  TEXT REFERENCES staff(id) ON DELETE SET NULL,
        allocated_supplies TEXT NOT NULL DEFAULT '[]', -- JSON: [{item_id, qty}]
        location           TEXT,
        notes              TEXT,
        created_at         TEXT NOT NULL DEFAULT (datetime('now','localtime')),
        updated_at         TEXT NOT NULL DEFAULT (datetime('now','localtime'))
    );
    INSERT INTO patients_new (id, label, mechanism, age, conditions, treatment_given,
                              tourniquet_time, triage_color, status, assigned_staff_id,
                              location, notes, created_at, updated_at)
    SELECT id, display_name, mechanism, age, conditions, treatments, tourniquet_time,
           CASE triage WHEN 'T1' THEN 'RED' WHEN 'T2' THEN 'YELLOW' WHEN 'T3' THEN 'GREEN'
                       WHEN 'T4' THEN 'BLACK' END,
           CASE status WHEN 'in_treatment' THEN 'assigned' WHEN 'awaiting_evac' THEN 'assigned'
                       ELSE status END,
           assigned_staff_id, location, notes, created_at, updated_at
    FROM patients;
    DROP TABLE patients;
    ALTER TABLE patients_new RENAME TO patients;
    CREATE INDEX idx_patients_queue ON patients(status, triage_color, created_at);
    CREATE INDEX idx_patients_staff ON patients(assigned_staff_id);
    CREATE INDEX idx_patients_incident ON patients(incident_id);

    CREATE TABLE injury_cell (
        id                   TEXT PRIMARY KEY,        -- "head:open_wound"
        region               TEXT NOT NULL,
        nature               TEXT NOT NULL,
        name_pl              TEXT NOT NULL,
        signs                TEXT NOT NULL DEFAULT '[]',
        lay_phrases          TEXT NOT NULL DEFAULT '[]',
        icd10_categories     TEXT NOT NULL DEFAULT '[]',
        default_severity     TEXT,
        required_competency  TEXT,
        red_flags            TEXT NOT NULL DEFAULT '[]',
        related_conditions   TEXT NOT NULL DEFAULT '[]'
    );
    CREATE INDEX idx_cell_region_nature ON injury_cell(region, nature);
    """,
]


# ---------------------------------------------------------------------------
# Połączenie, migracje, backup
# ---------------------------------------------------------------------------
def _backup(con: sqlite3.Connection, version: int) -> Path:
    BACKUP_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = BACKUP_DIR / f"medic_v{version}_{stamp}.db"
    dst = sqlite3.connect(target)
    con.backup(dst)
    dst.close()
    return target


def migrate(con: sqlite3.Connection) -> int:
    version = con.execute("PRAGMA user_version").fetchone()[0]
    if version >= len(MIGRATIONS):
        return version
    if version > 0:  # nie ma sensu kopiować pustej bazy
        _backup(con, version)
    for i in range(version, len(MIGRATIONS)):
        # executescript robi własny COMMIT, więc transakcję otwieramy w skrypcie
        con.executescript(
            "BEGIN;\n" + MIGRATIONS[i] + f"\nPRAGMA user_version = {i + 1};\nCOMMIT;"
        )
    return len(MIGRATIONS)


def seed(con: sqlite3.Connection, path: Path = SEED_PATH) -> None:
    """Wgrywa dane startowe. Bezpieczne do wielokrotnego uruchomienia (INSERT OR IGNORE)."""
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    with con:
        for s in data.get("staff", []):
            con.execute(
                """INSERT OR IGNORE INTO staff
                   (id, name, role, competencies, current_load, max_load, fatigue, on_duty)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (s["id"], s["name"], s["role"],
                 json.dumps(s.get("competencies", []), ensure_ascii=False),
                 s.get("current_load", 0), s.get("max_load", 3),
                 s.get("fatigue", 0), s.get("on_duty", 1)),
            )
        for it in data.get("inventory", []):
            con.execute(
                """INSERT OR IGNORE INTO inventory
                   (id, name, category, quantity, unit, min_quantity)
                   VALUES (?,?,?,?,?,?)""",
                (it["id"], it["name"], it["category"], it["quantity"],
                 it.get("unit", "szt"), it.get("min_quantity", 0)),
            )


ICD10_CSV = DATA_DIR / "icd10_injury_matrix.csv"
ICD10_COLS = ["code", "category", "description", "body_l1", "body_l2", "body_l3",
              "nature_l1", "nature_l2", "region", "nature"]


def seed_icd10(con: sqlite3.Connection, path: Path = ICD10_CSV) -> int:
    """Wgrywa słownik kodów urazów z data/icd10_injury_matrix.csv (offline).
    Plik generuje raz: python scripts/import_icd10_matrix.py. Pomija, jeśli tabela jest pełna."""
    if not path.exists():
        return 0
    if con.execute("SELECT COUNT(*) FROM icd10_injury").fetchone()[0] > 0:
        return 0
    import csv
    with path.open(encoding="utf-8", newline="") as f:
        rows = [[r.get(c) or None for c in ICD10_COLS] for r in csv.DictReader(f)]
    with con:
        con.executemany(
            f"INSERT OR REPLACE INTO icd10_injury ({', '.join(ICD10_COLS)}) "
            f"VALUES ({', '.join('?' * len(ICD10_COLS))})", rows)
    return len(rows)


CELLS_JSON = DATA_DIR / "injury_cells.json"
CELL_JSON_COLS = ("signs", "lay_phrases", "icd10_categories", "red_flags", "related_conditions")


def seed_cells(con: sqlite3.Connection, path: Path = CELLS_JSON) -> int:
    """Wgrywa komórki macierzy z objawami (data/injury_cells.json). Zawsze odświeża —
    plik jest źródłem prawdy, zmiany w JSON od razu trafiają do bazy."""
    if not path.exists():
        return 0
    cells = json.loads(path.read_text(encoding="utf-8"))
    cols = ["id", "region", "nature", "name_pl", *CELL_JSON_COLS, "default_severity", "required_competency"]
    with con:
        con.execute("DELETE FROM injury_cell")
        con.executemany(
            f"INSERT INTO injury_cell ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            [[json.dumps(c[k], ensure_ascii=False) if k in CELL_JSON_COLS else c.get(k) for k in cols]
             for c in cells])
    return len(cells)


def connect(path: Path = DB_PATH, do_seed: bool = True) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")   # agent ACP + panel web równolegle
    con.execute("PRAGMA busy_timeout = 5000")
    migrate(con)
    if do_seed:
        seed(con)
        seed_icd10(con)
        seed_cells(con)
    return con


# ---------------------------------------------------------------------------
# Dziennik audytowy
# ---------------------------------------------------------------------------
def audit(con: sqlite3.Connection, actor: str, action: str, payload: dict) -> None:
    row = con.execute("SELECT hash FROM audit_log ORDER BY id DESC LIMIT 1").fetchone()
    prev = row["hash"] if row else "GENESIS"
    ts = datetime.now().isoformat(timespec="seconds")
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    h = hashlib.sha256(f"{prev}|{ts}|{actor}|{action}|{body}".encode()).hexdigest()
    con.execute(
        "INSERT INTO audit_log (ts, actor, action, payload, prev_hash, hash) VALUES (?,?,?,?,?,?)",
        (ts, actor, action, body, prev, h),
    )


def verify_audit(con: sqlite3.Connection) -> tuple[bool, int | None]:
    """Sprawdza łańcuch hashy. Zwraca (ok, id_pierwszego_złego_wpisu)."""
    prev = "GENESIS"
    for r in con.execute("SELECT * FROM audit_log ORDER BY id"):
        expected = hashlib.sha256(
            f"{prev}|{r['ts']}|{r['actor']}|{r['action']}|{r['payload']}".encode()
        ).hexdigest()
        if r["prev_hash"] != prev or r["hash"] != expected:
            return False, r["id"]
        prev = r["hash"]
    return True, None


# ---------------------------------------------------------------------------
# Zapytania pod narzędzia agenta
# ---------------------------------------------------------------------------
def low_stock(con):
    """Pozycje poniżej stanu minimalnego."""
    return [dict(r) for r in con.execute(
        "SELECT * FROM inventory WHERE quantity < min_quantity ORDER BY quantity * 1.0 / min_quantity"
    )]


def use_item(con, item_id: str, amount: int, actor: str = "agent") -> dict:
    with con:
        cur = con.execute(
            "UPDATE inventory SET quantity = quantity - ?, updated_at = datetime('now','localtime') "
            "WHERE id = ? AND quantity >= ?",
            (amount, item_id, amount),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Brak {item_id} w ilości {amount}")
        audit(con, actor, "inventory.use", {"item": item_id, "amount": amount})
    return dict(con.execute("SELECT * FROM inventory WHERE id = ?", (item_id,)).fetchone())


def available_staff(con, competency: str | None = None):
    """Personel na służbie z wolnym miejscem, najmniej zmęczeni i obciążeni najpierw."""
    sql = """SELECT * FROM staff
             WHERE on_duty = 1 AND current_load < max_load"""
    params = []
    if competency:
        sql += " AND EXISTS (SELECT 1 FROM json_each(staff.competencies) WHERE value = ?)"
        params.append(competency)
    sql += " ORDER BY fatigue + 2 * current_load ASC"
    rows = [dict(r) for r in con.execute(sql, params)]
    for r in rows:
        r["competencies"] = json.loads(r["competencies"])
    return rows


def add_patient(con, patient_id: str, actor: str = "agent", **fields) -> dict:
    json_fields = {"injuries", "injury_tags", "conditions", "treatment_given", "allocated_supplies", "proposal"}
    cols = ["id"] + list(fields)
    vals = [patient_id] + [
        json.dumps(v, ensure_ascii=False) if k in json_fields else v for k, v in fields.items()
    ]
    with con:
        con.execute(
            f"INSERT INTO patients ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals
        )
        audit(con, actor, "patient.add", {"id": patient_id, **fields})
    return dict(con.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone())


def assign_patient(con, patient_id: str, staff_id: str, actor: str = "agent") -> None:
    with con:
        old = con.execute(
            "SELECT assigned_staff_id FROM patients WHERE id = ?", (patient_id,)
        ).fetchone()
        if old is None:
            raise ValueError(f"Nie ma pacjenta {patient_id}")
        if old["assigned_staff_id"]:
            con.execute("UPDATE staff SET current_load = MAX(current_load - 1, 0) WHERE id = ?",
                        (old["assigned_staff_id"],))
        con.execute("UPDATE staff SET current_load = current_load + 1, "
                    "updated_at = datetime('now','localtime') WHERE id = ?", (staff_id,))
        con.execute("UPDATE patients SET assigned_staff_id = ?, status = 'assigned', "
                    "updated_at = datetime('now','localtime') WHERE id = ?", (staff_id, patient_id))
        audit(con, actor, "patient.assign", {"patient": patient_id, "staff": staff_id})


def triage_board(con):
    """Pacjenci w kolejce, od najpilniejszych."""
    return [dict(r) for r in con.execute(
        """SELECT p.*, s.name AS staff_name FROM patients p
           LEFT JOIN staff s ON s.id = p.assigned_staff_id
           WHERE p.status NOT IN ('evacuated','deceased')
           ORDER BY CASE p.triage_color WHEN 'RED' THEN 0 WHEN 'YELLOW' THEN 1 WHEN 'GREEN' THEN 2
                                        WHEN 'BLACK' THEN 3 ELSE 1 END,   -- nieocenieni zaraz po RED
                    p.created_at"""
    )]


# ---------------------------------------------------------------------------
# Odczyt jako modele Pydantic (import lokalny, żeby db.py działał też bez pydantic)
# ---------------------------------------------------------------------------
def get_patient(con, patient_id: str):
    from medic.db.models import Patient
    row = con.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
    return Patient.from_row(row) if row else None


def list_patients(con, active_only: bool = True):
    from medic.db.models import Patient
    sql = "SELECT * FROM patients"
    if active_only:
        sql += " WHERE status NOT IN ('evacuated','deceased')"
    return [Patient.from_row(r) for r in con.execute(sql)]


def save_patient(con, patient, actor: str = "agent") -> None:
    """INSERT albo UPDATE całej karty z modelu Patient."""
    d = patient.to_db()
    cols = list(d)
    with con:
        con.execute(
            f"INSERT INTO patients ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
            f"ON CONFLICT(id) DO UPDATE SET "
            + ", ".join(f"{c} = excluded.{c}" for c in cols if c != "id")
            + ", updated_at = datetime('now','localtime')",
            [d[c] for c in cols],
        )
        audit(con, actor, "patient.save",
              {"id": patient.id, "triage_color": d["triage_color"], "status": d["status"]})


def get_cell(con, region: str | None, nature: str) -> dict | None:
    """Komórka macierzy z objawami; brak okolicy → komórka 'multiple'."""
    row = (con.execute("SELECT * FROM injury_cell WHERE region = ? AND nature = ?", (region, nature)).fetchone()
           or con.execute("SELECT * FROM injury_cell WHERE region = 'multiple' AND nature = ?", (nature,)).fetchone())
    if not row:
        return None
    d = dict(row)
    for k in CELL_JSON_COLS:
        d[k] = json.loads(d[k])
    return d


def icd_codes(con, categories: list[str], limit: int = 5) -> list[dict]:
    """Przykładowe pełne kody ICD-10-CM z tabeli icd10_injury dla podanych kategorii (np. S01)."""
    out = []
    for cat in categories:
        out += [dict(r) for r in con.execute(
            "SELECT code, description FROM icd10_injury WHERE code LIKE ? ORDER BY code LIMIT ?",
            (cat + "%", limit))]
    return out


def next_patient_id(con) -> str:
    n = con.execute("SELECT COUNT(*) FROM patients").fetchone()[0] + 1
    return f"P-{n:04d}"


def list_staff(con):
    from medic.db.models import Staff
    return [Staff.from_row(r) for r in con.execute("SELECT * FROM staff ORDER BY id")]


def list_inventory(con):
    from medic.db.models import InventoryItem
    return [InventoryItem.from_row(r) for r in con.execute("SELECT * FROM inventory ORDER BY id")]


def cli() -> None:
    if "--reset" in sys.argv:
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(DB_PATH) + suffix)
            if p.exists():
                os.remove(p)
    con = connect()
    v = con.execute("PRAGMA user_version").fetchone()[0]
    n_staff = con.execute("SELECT COUNT(*) FROM staff").fetchone()[0]
    n_inv = con.execute("SELECT COUNT(*) FROM inventory").fetchone()[0]
    n_icd = con.execute("SELECT COUNT(*) FROM icd10_injury").fetchone()[0]
    print(f"Baza: {DB_PATH.name} | schemat v{v} | personel: {n_staff} | magazyn: {n_inv} "
          f"| kody ICD-10: {n_icd}")
    if n_icd == 0:
        print("  (brak słownika ICD-10 — uruchom raz: python scripts/import_icd10_matrix.py)")
    for it in low_stock(con):
        print(f"  BRAK: {it['name']} — {it['quantity']}/{it['min_quantity']} {it['unit']}")


if __name__ == "__main__":
    cli()
