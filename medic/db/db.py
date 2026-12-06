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
# v1 = schemat początkowy (personel, magazyn, pacjenci, audyt, macierz urazów, ICD-10 PL).
# ---------------------------------------------------------------------------
MIGRATIONS = [
    # v1: schemat początkowy
    """
    -- personel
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

    -- magazyn
    CREATE TABLE inventory (
        id            TEXT PRIMARY KEY,
        name          TEXT NOT NULL,
        category      TEXT NOT NULL,
        quantity      INTEGER NOT NULL DEFAULT 0 CHECK (quantity >= 0),
        unit          TEXT NOT NULL DEFAULT 'szt',
        min_quantity  INTEGER NOT NULL DEFAULT 0,          -- poniżej = alarm o braku
        updated_at    TEXT NOT NULL DEFAULT (datetime('now','localtime'))
    );

    -- karta pacjenta wg tabeli podziału odpowiedzialności zespołu
    CREATE TABLE patients (
        id                 TEXT PRIMARY KEY,
        incident_id        TEXT,                       -- deduplikacja: wspólne zdarzenie
        -- register_patient (LLM z opisu)
        raw_report         TEXT,                       -- oryginalny meldunek, słowo w słowo
        description        TEXT,                       -- oczyszczony opis
        label              TEXT,                       -- krótka etykieta, np. "mężczyzna ~60, niebieska kurtka"
        mechanism          TEXT,
        age                INTEGER,
        injuries           TEXT NOT NULL DEFAULT '[]', -- JSON: [{type, region, severity, note, nature, cell_id, icd10}]
        injury_tags        TEXT NOT NULL DEFAULT '[]', -- JSON: wartości InjuryType (medic/constants.py)
        conditions         TEXT NOT NULL DEFAULT '[]', -- JSON: id stanów nagłych (data/conditions.json)
        treatment_given    TEXT NOT NULL DEFAULT '[]', -- JSON: [{time, action, item_id, by}]
        -- register_patient: pola SALT i krwawienia
        can_walk           INTEGER CHECK (can_walk IN (0,1)),
        breathing          INTEGER CHECK (breathing IN (0,1)),
        resp_rate          INTEGER,
        perfusion          TEXT CHECK (perfusion IN ('ok','poor')),          -- tętno obwodowe
        mental_status      TEXT CHECK (mental_status IN ('A','V','P','U')),  -- AVPU
        severe_bleeding    INTEGER CHECK (severe_bleeding IN (0,1)),
        bleeding_site      TEXT,                       -- id okolicy
        tourniquet_time    TEXT,
        -- register_patient: liczone przez kod (nie LLM)
        triage_color       TEXT CHECK (triage_color IN ('RED','YELLOW','GREEN','BLACK')),  -- NULL = nieoceniony
        triage_algorithm   TEXT,                       -- 'SALT' (medic/constants.py)
        triage_reason      TEXT,
        evac_priority      TEXT CHECK (evac_priority IN ('urgent','priority','routine','none')),
        required_role      TEXT,                       -- kompetencja z seed.json
        reassessed_at      TEXT,
        -- assign_specialists / allocate_supplies / warstwa ACP
        status             TEXT NOT NULL DEFAULT 'waiting'
                           CHECK (status IN ('waiting','assigned','evacuated','deceased')),
        proposal           TEXT,                       -- JSON: propozycja czekająca na zgodę operatora
        assigned_staff_id  TEXT REFERENCES staff(id) ON DELETE SET NULL,
        allocated_supplies TEXT NOT NULL DEFAULT '[]', -- JSON: [{item_id, qty}]
        location           TEXT,
        notes              TEXT,
        created_at         TEXT NOT NULL DEFAULT (datetime('now','localtime')),
        updated_at         TEXT NOT NULL DEFAULT (datetime('now','localtime'))
    );
    CREATE INDEX idx_patients_queue ON patients(status, triage_color, created_at);
    CREATE INDEX idx_patients_staff ON patients(assigned_staff_id);
    CREATE INDEX idx_patients_incident ON patients(incident_id);

    -- dziennik audytowy z łańcuchem hashy ("czarna skrzynka")
    CREATE TABLE audit_log (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        ts         TEXT NOT NULL DEFAULT (datetime('now','localtime')),
        actor      TEXT NOT NULL,                      -- 'agent' / 'operator' / id personelu
        action     TEXT NOT NULL,                      -- np. 'patient.save', 'inventory.use'
        payload    TEXT NOT NULL DEFAULT '{}',
        prev_hash  TEXT NOT NULL,
        hash       TEXT NOT NULL
    );

    -- komórki macierzy urazów (okolica × rodzaj) z objawami — z data/injury_cells.json
    CREATE TABLE injury_cell (
        id                   TEXT PRIMARY KEY,         -- "head:open_wound"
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

    -- polski słownik ICD-10 (dane.gov.pl) — z data/icd10_pl.csv
    CREATE TABLE icd10 (
        code      TEXT PRIMARY KEY,                    -- np. S72 albo S72.0
        category  TEXT NOT NULL,                       -- 3 znaki, np. S72
        name_pl   TEXT NOT NULL,
        name_en   TEXT,
        region    TEXT,                                -- komórka macierzy (tylko urazy S/T)
        nature    TEXT
    );
    CREATE INDEX idx_icd10_category ON icd10(category);
    CREATE INDEX idx_icd10_region_nature ON icd10(region, nature);
    """,
    # v2: role personelu i ich możliwości (data/roles.json) + samopomoc i działania w komórkach macierzy
    """
    CREATE TABLE roles (
        id                    TEXT PRIMARY KEY,        -- np. chirurg, ratownik
        name_pl               TEXT NOT NULL,
        rank                  INTEGER NOT NULL,        -- poziom kwalifikacji (wyżej = bardziej wykwalifikowany)
        preferred_for         TEXT NOT NULL DEFAULT '[]',  -- JSON: rodzaje urazów, do których rola jest 1. wyborem
        default_competencies  TEXT NOT NULL DEFAULT '[]',
        note                  TEXT
    );
    CREATE TABLE role_capability (
        role_id       TEXT NOT NULL REFERENCES roles(id) ON DELETE CASCADE,
        kind          TEXT NOT NULL CHECK (kind IN ('nature','condition')),
        target        TEXT NOT NULL,                   -- id rodzaju urazu albo stanu nagłego
        max_severity  TEXT,                            -- dla rodzaju urazu: do jakiego stopnia
        PRIMARY KEY (role_id, kind, target)
    );
    ALTER TABLE staff ADD COLUMN role_id TEXT REFERENCES roles(id);

    -- kto co może: personel × możliwości jego roli
    CREATE VIEW staff_capability AS
        SELECT s.id AS staff_id, s.name, s.role_id, rc.kind, rc.target, rc.max_severity
        FROM staff s JOIN role_capability rc ON rc.role_id = s.role_id;

    ALTER TABLE injury_cell ADD COLUMN self_care_level TEXT;          -- self / bridge / none
    ALTER TABLE injury_cell ADD COLUMN self_care_max_severity TEXT;   -- do jakiego stopnia "self"
    ALTER TABLE injury_cell ADD COLUMN self_care_actions TEXT NOT NULL DEFAULT '[]';
    ALTER TABLE injury_cell ADD COLUMN specialist_actions TEXT NOT NULL DEFAULT '[]';
    """,
    # v3: imię i nazwisko pacjenta — personel wyszukuje pacjentów po nazwisku, nie po ID
    """
    ALTER TABLE patients ADD COLUMN name TEXT;
    CREATE INDEX idx_patients_name ON patients(name);
    """,
    # v4: koniec opieki - personel zwolniony od pacjenta (release_staff); pacjent zaopatrzony
    # nie wraca do kolejki przydziału, dopóki nie przyjdzie nowa ocena (reassessed_at późniejsze)
    """
    ALTER TABLE patients ADD COLUMN treated_at TEXT;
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
    if version > len(MIGRATIONS):
        raise RuntimeError(
            f"Baza ma schemat v{version}, a kod zna tylko v{len(MIGRATIONS)} — to stara baza sprzed "
            f"resetu migracji. Załóż ją od nowa:  python -m medic.db --reset")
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
                   (id, name, role, competencies, current_load, max_load, fatigue, on_duty, role_id)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (s["id"], s["name"], s["role"],
                 json.dumps(s.get("competencies", []), ensure_ascii=False),
                 s.get("current_load", 0), s.get("max_load", 3),
                 s.get("fatigue", 0), s.get("on_duty", 1), s.get("role_id")),
            )
            if s.get("role_id"):     # baza sprzed v2: dopisz rolę istniejącym osobom
                con.execute("UPDATE staff SET role_id = ? WHERE id = ? AND role_id IS NULL",
                            (s["role_id"], s["id"]))
        for it in data.get("inventory", []):
            con.execute(
                """INSERT OR IGNORE INTO inventory
                   (id, name, category, quantity, unit, min_quantity)
                   VALUES (?,?,?,?,?,?)""",
                (it["id"], it["name"], it["category"], it["quantity"],
                 it.get("unit", "szt"), it.get("min_quantity", 0)),
            )


ICD10_CSV = DATA_DIR / "icd10_pl.csv"


def seed_icd10(con: sqlite3.Connection, path: Path = ICD10_CSV) -> int:
    """Wgrywa polski słownik ICD-10 (data/icd10_pl.csv, generuje: scripts/import_icd10_pl.py).
    Kodom urazów (S/T) przypisuje okolicę i rodzaj z macierzy (injury_cells.classify_icd).
    Pomija, jeśli tabela jest już pełna."""
    if not path.exists():
        return 0
    if con.execute("SELECT COUNT(*) FROM icd10").fetchone()[0] > 0:
        return 0
    import csv
    from medic.logic.injury_cells import classify_icd
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            code = r["code"]
            region, nature = classify_icd(code) if code[:1] in "ST" else (None, None)
            rows.append((code, code[:3], r["name_pl"], r.get("name_en") or None, region, nature))
    with con:
        con.executemany(
            "INSERT OR REPLACE INTO icd10 (code, category, name_pl, name_en, region, nature) "
            "VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


CELLS_JSON = DATA_DIR / "injury_cells.json"
CELL_JSON_COLS = ("signs", "lay_phrases", "icd10_categories", "red_flags", "related_conditions",
                  "self_care_actions", "specialist_actions")


def seed_cells(con: sqlite3.Connection, path: Path = CELLS_JSON) -> int:
    """Wgrywa komórki macierzy z objawami (data/injury_cells.json). Zawsze odświeża —
    plik jest źródłem prawdy, zmiany w JSON od razu trafiają do bazy."""
    if not path.exists():
        return 0
    cells = json.loads(path.read_text(encoding="utf-8"))
    cols = ["id", "region", "nature", "name_pl", *CELL_JSON_COLS, "default_severity", "required_competency",
            "self_care_level", "self_care_max_severity"]
    with con:
        con.execute("DELETE FROM injury_cell")
        con.executemany(
            f"INSERT INTO injury_cell ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            [[json.dumps(c[k], ensure_ascii=False) if k in CELL_JSON_COLS else c.get(k) for k in cols]
             for c in cells])
    return len(cells)


ROLES_JSON = DATA_DIR / "roles.json"
CONDITIONS_JSON = DATA_DIR / "conditions.json"


def seed_roles(con: sqlite3.Connection, path: Path = ROLES_JSON) -> int:
    """Wgrywa role i ich możliwości z data/roles.json (zawsze odświeża — plik jest źródłem prawdy).
    "conditions": "*" = wszystkie stany z data/conditions.json."""
    if not path.exists():
        return 0
    roles = json.loads(path.read_text(encoding="utf-8"))["roles"]
    all_conditions = ([c["id"] for c in json.loads(CONDITIONS_JSON.read_text(encoding="utf-8"))["conditions"]]
                      if CONDITIONS_JSON.exists() else [])
    with con:
        con.execute("DELETE FROM role_capability")
        for r in roles:
            con.execute(
                "INSERT INTO roles (id, name_pl, rank, preferred_for, default_competencies, note) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET name_pl=excluded.name_pl, rank=excluded.rank, "
                "preferred_for=excluded.preferred_for, default_competencies=excluded.default_competencies, "
                "note=excluded.note",
                (r["id"], r["name_pl"], r["rank"], json.dumps(r.get("preferred_for", []), ensure_ascii=False),
                 json.dumps(r.get("default_competencies", []), ensure_ascii=False), r.get("note")))
            for nature, sev in r.get("natures", {}).items():
                con.execute("INSERT INTO role_capability VALUES (?, 'nature', ?, ?)", (r["id"], nature, sev))
            conds = all_conditions if r.get("conditions") == "*" else r.get("conditions", [])
            for cid in conds:
                con.execute("INSERT INTO role_capability VALUES (?, 'condition', ?, NULL)", (r["id"], cid))
    return len(roles)


def connect(path: Path = DB_PATH, do_seed: bool = True) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")   # agent ACP + panel web równolegle
    con.execute("PRAGMA busy_timeout = 5000")
    migrate(con)
    if do_seed:
        seed_roles(con)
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
    if amount <= 0:
        raise ValueError("Ilość do wydania musi być dodatnia")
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


def restock_item(con, item_id: str, amount: int, actor: str = "operator") -> dict:
    """Uzupełnia stan magazynowy pozycji o podaną liczbę sztuk (+amount)."""
    if amount <= 0:
        raise ValueError("Ilość uzupełnienia musi być dodatnia")
    with con:
        cur = con.execute(
            "UPDATE inventory SET quantity = quantity + ?, updated_at = datetime('now','localtime') WHERE id = ?",
            (amount, item_id),
        )
        if cur.rowcount == 0:
            raise ValueError(f"Nie ma pozycji magazynowej {item_id}")
        audit(con, actor, "inventory.restock", {"item": item_id, "amount": amount})
    return dict(con.execute("SELECT * FROM inventory WHERE id = ?", (item_id,)).fetchone())


def set_item_quantity(con, item_id: str, quantity: int, actor: str = "operator") -> dict:
    """Ustawia dokładny stan magazynowy pozycji (np. po inwentaryzacji)."""
    if quantity < 0:
        raise ValueError("Stan magazynowy nie może być ujemny")
    with con:
        old = con.execute("SELECT quantity FROM inventory WHERE id = ?", (item_id,)).fetchone()
        if old is None:
            raise ValueError(f"Nie ma pozycji magazynowej {item_id}")
        con.execute(
            "UPDATE inventory SET quantity = ?, updated_at = datetime('now','localtime') WHERE id = ?",
            (quantity, item_id),
        )
        audit(
            con,
            actor,
            "inventory.set",
            {"item": item_id, "old_quantity": old["quantity"], "quantity": quantity},
        )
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


def icd_name_pl(con, code: str) -> str | None:
    """Polska nazwa kodu ICD-10 (np. 'S72' albo 'S72.0'); dla dłuższych kodów — najbliższy rodzic."""
    for c in (code[:5], code[:3]):
        row = con.execute("SELECT name_pl FROM icd10 WHERE code = ?", (c,)).fetchone()
        if row:
            return row[0]
    return None


def icd_codes(con, categories: list[str]) -> list[dict]:
    """Kody ICD-10 z polskimi nazwami dla podanych kategorii (np. ['S01'] → S01, S01.0, S01.1 ...)."""
    out = []
    for cat in categories:
        out += [dict(r) for r in con.execute(
            "SELECT code, name_pl, region, nature FROM icd10 WHERE code = ? OR code LIKE ? ORDER BY code",
            (cat, cat + ".%"))]
    return out


def icd_for_cell(con, region: str, nature: str) -> list[dict]:
    """Wszystkie kody ICD-10 przypisane do komórki macierzy (okolica × rodzaj)."""
    return [dict(r) for r in con.execute(
        "SELECT code, name_pl FROM icd10 WHERE region = ? AND nature = ? ORDER BY code", (region, nature))]


def _norm(text: str | None) -> str:
    """Do porównań: małe litery, bez polskich znaków ('Łukasz Wójcik' → 'lukasz wojcik')."""
    import unicodedata
    t = (text or "").lower().replace("ł", "l")
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    return " ".join(t.replace(",", " ").split())


def find_patients(con, query: str, active_only: bool = False) -> list:
    """Wyszukuje pacjentów po imieniu i nazwisku (główny sposób), etykiecie albo ID.
    Bez względu na wielkość liter i polskie znaki; wystarczy nazwisko albo jego początek
    ("kowal" → Kowalski), kolejność słów dowolna. Zwraca listę Patient od najlepszego dopasowania."""
    import re
    from medic.db.models import Patient
    q = _norm(query)
    if not q:
        return []
    m = re.fullmatch(r"(?:p-?)?0*(\d+)", q)          # "P-0004", "p4", "4"
    if m:
        row = con.execute("SELECT * FROM patients WHERE id = ?", (f"P-{int(m.group(1)):04d}",)).fetchone()
        if row:
            return [Patient.from_row(row)]
    tokens = q.split()
    scored = []
    for row in con.execute("SELECT * FROM patients"):
        if active_only and row["status"] in ("evacuated", "deceased"):
            continue
        name, label = _norm(row["name"]), _norm(row["label"])
        name_words, label_words = name.split(), label.split()
        if name == q:
            score = 0                                              # dokładne imię i nazwisko
        elif all(any(w == t for w in name_words) for t in tokens):
            score = 1                                              # całe słowa z imienia/nazwiska
        elif all(any(w.startswith(t) for w in name_words) for t in tokens):
            score = 2                                              # początki słów ("kowal")
        elif all(t in label for t in tokens) or all(any(w.startswith(t) for w in label_words) for t in tokens):
            score = 3                                              # etykieta ("niebieska kurtka")
        else:
            continue
        active = 0 if row["status"] not in ("evacuated", "deceased") else 1
        scored.append((score, active, row["created_at"] or "", row))
    best = [Patient.from_row(r[3]) for r in sorted(scored, key=lambda x: x[:3])]
    if best:
        top = min(x[0] for x in scored)                            # tylko najlepsza klasa dopasowań
        best = [Patient.from_row(r[3]) for r in sorted(scored, key=lambda x: x[:3]) if r[0] == top]
    return best


def resolve_patient(con, query: str):
    """(pacjent, kandydaci): pacjent jest jednoznaczny albo None; przy wielu dopasowaniach — lista do wyboru."""
    found = find_patients(con, query)
    active = [p for p in found if p.status not in ("evacuated", "deceased")]
    pool = active or found
    return (pool[0] if len(pool) == 1 else None), pool


def patient_display(p) -> str:
    """Jak przedstawiać pacjenta ludziom: imię i nazwisko (albo etykieta), potem ID."""
    who = p.name or p.label or "nieznany"
    return f"{who} ({p.id})"


def next_patient_id(con) -> str:
    n = con.execute(
        "SELECT COALESCE(MAX(CAST(SUBSTR(id, 3) AS INTEGER)), 0) + 1 FROM patients WHERE id GLOB 'P-[0-9]*'"
    ).fetchone()[0]
    return f"P-{n:04d}"


def list_staff(con):
    from medic.db.models import Staff
    return [Staff.from_row(r) for r in con.execute("SELECT * FROM staff ORDER BY id")]


def list_inventory(con):
    from medic.db.models import InventoryItem
    return [InventoryItem.from_row(r) for r in con.execute("SELECT * FROM inventory ORDER BY id")]


INVENTORY_ALIASES = {
    "staza": "I01",
    "cat": "I01",
    "opaska uciskowa": "I01",
    "staza taktyczna": "I01",
    "izraelski": "I02",
    "opatrunek osobisty": "I02",
    "opatrunek izraelski": "I02",
    "bandaz uciskowy": "I02",
    "gaza hemostatyczna": "I03",
    "opatrunek hemostatyczny": "I03",
    "hemostatyk": "I03",
    "npa": "I04",
    "rurka nosowo gardlowa": "I04",
    "chest seal": "I05",
    "opatrunek wentylowy": "I05",
    "opatrunek okluzyjny": "I05",
    "igla 14g": "I06",
    "igla odbarczajaca": "I06",
    "odbarczenie odmy": "I06",
    "zestaw iv": "I07",
    "wenflon": "I07",
    "wklucie": "I07",
    "dostep dozylny": "I07",
    "nacl": "I08",
    "sol fizjologiczna": "I08",
    "kroplowka": "I08",
    "nrc": "I09",
    "koc termiczny": "I09",
    "folia nrc": "I09",
    "hydrozel": "I10",
    "opatrunek hydrozelowy": "I10",
    "szyna": "I11",
    "szyna sam": "I11",
    "nozyce": "I12",
    "nozyczki": "I12",
    "rekawiczki": "I13",
    "pulsoksymetr": "I14",
    "nosze": "I15",
    "karta tccc": "I16",
}


def find_inventory(con, query: str) -> list:
    """Wyszukuje pozycje magazynowe po ID ('I01', 'i1'), aliasie ('staza', 'nrc') lub fragmencie nazwy."""
    import re
    q = _norm(query).replace("-", " ").replace("\"", "").strip()
    q = " ".join(q.split())
    if not q:
        return []

    items = list_inventory(con)
    by_id = {it.id.upper(): it for it in items}

    m = re.fullmatch(r"i-?0*(\d+)", q)
    if m:
        exact = by_id.get(f"I{int(m.group(1)):02d}")
        if exact:
            return [exact]

    if q.upper() in by_id:
        return [by_id[q.upper()]]

    if q in INVENTORY_ALIASES and INVENTORY_ALIASES[q] in by_id:
        return [by_id[INVENTORY_ALIASES[q]]]

    tokens = q.split()
    scored = []
    for it in items:
        norm_name = _norm(it.name).replace("-", " ").replace("\"", "")
        name_words = norm_name.split()
        if norm_name == q:
            score = 0
        elif all(any(w == t for w in name_words) for t in tokens):
            score = 1
        elif all(any(w.startswith(t) for w in name_words) for t in tokens):
            score = 2
        elif all(t in norm_name for t in tokens):
            score = 3
        else:
            continue
        scored.append((score, it.id, it))

    if not scored:
        return []
    top = min(s[0] for s in scored)
    return [s[2] for s in sorted(scored, key=lambda x: x[:2]) if s[0] == top]


def resolve_inventory_item(con, query: str):
    """Zwraca (pozycja, kandydaci): jednoznaczna pozycja albo None i lista kandydatów do wyboru."""
    found = find_inventory(con, query)
    return (found[0] if len(found) == 1 else None), found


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
    n_icd = con.execute("SELECT COUNT(*) FROM icd10").fetchone()[0]
    n_inj = con.execute("SELECT COUNT(*) FROM icd10 WHERE region IS NOT NULL").fetchone()[0]
    n_cells = con.execute("SELECT COUNT(*) FROM injury_cell").fetchone()[0]
    n_roles = con.execute("SELECT COUNT(*) FROM roles").fetchone()[0]
    print(f"Baza: {DB_PATH.name} | schemat v{v} | personel: {n_staff} | magazyn: {n_inv} "
          f"| ICD-10: {n_icd} (urazy w macierzy: {n_inj}) | komórki macierzy: {n_cells} | role: {n_roles}")
    if n_icd == 0:
        print("  (brak słownika ICD-10 — uruchom raz: python scripts/import_icd10_pl.py)")
    for it in low_stock(con):
        print(f"  BRAK: {it['name']} — {it['quantity']}/{it['min_quantity']} {it['unit']}")


if __name__ == "__main__":
    cli()
