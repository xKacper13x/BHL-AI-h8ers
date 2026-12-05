"""
Pobiera macierz urazów ICD-10-CM z CDC i wgrywa ją do data/medic.db (tabela icd10_injury).

Źródło: CDC/NCHS, "Proposed ICD-10-CM Injury Diagnosis Matrix" (CSV, ~10,8 tys. kodów).
Każdy kod ma: opis, okolicę ciała (3 poziomy) i rodzaj urazu (2 poziomy).
Dokumentacja pliku:
  https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Program_Code/oae/About_ICD-10-CM_Injury_Matrix_CSV_File.pdf

Uruchom z katalogu głównego repo (potrzebny Internet tylko przy pierwszym razie):
    python scripts/import_icd10_matrix.py
    python scripts/import_icd10_matrix.py --file sciezka/do/pobranego.csv   # jeśli pobrałaś ręcznie

Wynik:
    data/raw/Proposed_ICD10CM_Injury_Diagnosis_Matrix.csv   (oryginał, do repo)
    data/icd10_injury_matrix.csv                            (oczyszczony + nasze id region/nature)
    tabela icd10_injury w data/medic.db
"""
import argparse
import csv
import io
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medic.db.db import connect  # noqa: E402

URL = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Program_Code/oae/"
       "Proposed_ICD10CM_Injury_Diagnosis_Matrix.csv")
RAW_DIR = ROOT / "data" / "raw"
RAW_PATH = RAW_DIR / "Proposed_ICD10CM_Injury_Diagnosis_Matrix.csv"
OUT_CSV = ROOT / "data" / "icd10_injury_matrix.csv"

# Kolejność kolumn wg dokumentacji CDC (10 zmiennych)
COLS = ["record_id", "code", "description", "body_l1", "body_l2", "body_l3",
        "nature_l1", "nature_l2", "diff_icd10", "diff_icd9"]


# ---------------------------------------------------------------------------
# Mapowanie kategorii CDC → id z data/injury_taxonomy.json
# (dopasowanie po fragmencie tekstu, od najbardziej szczegółowego)
# ---------------------------------------------------------------------------
NATURE_RULES = [
    ("amput", "amputation"),
    ("blood vessel", "blood_vessel"),
    ("crush", "crush"),
    ("burn", "burn"),
    ("fractur", "fracture"),
    ("disloc", "dislocation_sprain"),
    ("sprain", "dislocation_sprain"),
    ("strain", "dislocation_sprain"),
    ("internal organ", "internal_organ"),
    ("open wound", "open_wound"),
    ("contusion", "superficial"),
    ("superficial", "superficial"),
    ("nerve", "nerve"),
    ("spinal cord", "nerve"),
]

REGION_RULES = [
    ("spinal cord", "spine"),
    ("vertebral", "spine"),
    ("spine", "spine"),
    ("traumatic brain", "head"),
    ("tbi", "head"),
    ("head", "head"),
    ("face", "head"),
    ("eye", "head"),
    ("neck", "neck"),
    ("thorax", "chest"),
    ("chest", "chest"),
    ("abdomen", "abdomen_pelvis"),
    ("pelvi", "abdomen_pelvis"),
    ("lower back", "abdomen_pelvis"),
    ("trunk", "abdomen_pelvis"),
    ("upper extremit", "upper_limb"),
    ("shoulder", "upper_limb"),
    ("arm", "upper_limb"),
    ("elbow", "upper_limb"),
    ("wrist", "upper_limb"),
    ("hand", "upper_limb"),
    ("finger", "upper_limb"),
    ("lower extremit", "lower_limb"),
    ("hip", "lower_limb"),
    ("thigh", "lower_limb"),
    ("knee", "lower_limb"),
    ("leg", "lower_limb"),
    ("ankle", "lower_limb"),
    ("foot", "lower_limb"),
    ("toe", "lower_limb"),
    ("multiple", "multiple"),
    ("unclassifiable", "multiple"),
    ("system", "multiple"),
]

COLD_PREFIXES = ("T33", "T34", "T68", "T69")   # odmrożenia, hipotermia, inne skutki zimna
BURN_PREFIXES = tuple(f"T{n}" for n in range(20, 33))


def map_nature(code: str, n1: str, n2: str) -> str | None:
    if code.startswith(COLD_PREFIXES):
        return "cold_injury"
    if code.startswith(BURN_PREFIXES):
        return "burn"
    for level in (n2, n1):                 # najpierw poziom szczegółowy
        text = (level or "").lower()
        for needle, nid in NATURE_RULES:
            if needle in text:
                return nid
    return None


def map_region(b1: str, b2: str, b3: str) -> str | None:
    for level in (b3, b2, b1):             # najpierw najbardziej szczegółowy poziom
        text = (level or "").lower()
        for needle, rid in REGION_RULES:
            if needle in text:
                return rid
    return None


# ---------------------------------------------------------------------------
def download() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists():
        print(f"Plik już jest: {RAW_PATH.relative_to(ROOT)}")
        return RAW_PATH
    print(f"Pobieram {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            RAW_PATH.write_bytes(r.read())
    except OSError as e:
        sys.exit(f"Nie udało się pobrać ({e}).\nPobierz plik w przeglądarce:\n  {URL}\n"
                 f"zapisz jako {RAW_PATH.relative_to(ROOT)} i uruchom skrypt ponownie.")
    print(f"Zapisano {RAW_PATH.relative_to(ROOT)} ({RAW_PATH.stat().st_size // 1024} KB)")
    return RAW_PATH


def read_rows(path: Path) -> list[dict]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    print(f"Nagłówek CSV: {header}")
    rows = []
    for rec in reader:
        if not rec or len(rec) < 8:
            continue
        d = dict(zip(COLS, (c.strip() for c in rec)))
        code = d["code"].replace(".", "").upper()
        if not code or not code[0] in "ST":
            continue
        d["code"] = code[:3] + ("." + code[3:] if len(code) > 3 else "")
        d["category"] = code[:3]
        d["nature"] = map_nature(code, d.get("nature_l1", ""), d.get("nature_l2", ""))
        d["region"] = map_region(d.get("body_l1", ""), d.get("body_l2", ""), d.get("body_l3", ""))
        rows.append(d)
    return rows


def save(rows: list[dict]) -> None:
    keep = ["code", "category", "description", "body_l1", "body_l2", "body_l3",
            "nature_l1", "nature_l2", "region", "nature"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Zapisano {OUT_CSV.relative_to(ROOT)}")

    con = connect()
    with con:
        con.execute("DELETE FROM icd10_injury")
        con.executemany(
            f"INSERT OR REPLACE INTO icd10_injury ({', '.join(keep)}) "
            f"VALUES ({', '.join('?' * len(keep))})",
            [[r.get(k) for k in keep] for r in rows],
        )
    n = con.execute("SELECT COUNT(*) FROM icd10_injury").fetchone()[0]
    print(f"Wgrano {n} kodów do tabeli icd10_injury")
    con.close()


def report(rows: list[dict]) -> None:
    print("\nRodzaj urazu (nasze id):")
    for k, v in Counter(r["nature"] for r in rows).most_common():
        print(f"  {str(k):20} {v}")
    print("\nOkolica (nasze id):")
    for k, v in Counter(r["region"] for r in rows).most_common():
        print(f"  {str(k):20} {v}")
    unmapped = Counter((r["nature_l1"], r["nature_l2"]) for r in rows if r["nature"] is None)
    if unmapped:
        print("\nNiezmapowane kategorie rodzaju CDC (dopisz regułę w NATURE_RULES, jeśli potrzebne):")
        for (n1, n2), v in unmapped.most_common(15):
            print(f"  {v:5}  {n1} / {n2}")
    unmapped_r = Counter((r["body_l1"], r["body_l2"], r["body_l3"]) for r in rows if r["region"] is None)
    if unmapped_r:
        print("\nNiezmapowane okolice CDC:")
        for k, v in unmapped_r.most_common(15):
            print(f"  {v:5}  {' / '.join(k)}")
    print("\nPrzykłady:")
    for r in rows[:: max(1, len(rows) // 8)][:8]:
        print(f"  {r['code']:10} {r['region']!s:15} {r['nature']!s:20} {r['description'][:60]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, help="Lokalny plik CSV zamiast pobierania")
    args = ap.parse_args()
    path = args.file or download()
    rows = read_rows(path)
    if not rows:
        sys.exit("Nie wczytano żadnych wierszy — sprawdź nagłówek CSV wypisany wyżej.")
    report(rows)
    save(rows)


if __name__ == "__main__":
    main()
