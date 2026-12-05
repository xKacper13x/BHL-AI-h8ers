"""
Pobiera oficjalny polski słownik ICD-10 i zapisuje go jako data/icd10_pl.csv.

Źródło: portal dane.gov.pl, zbiór "Międzynarodowa Statystyczna Klasyfikacja Chorób
i Problemów Zdrowotnych - ICD-10" (Centrum e-Zdrowia), plik XML z nazwami PL i EN.
  https://api.dane.gov.pl/media/resources/20240319/ICD10_PL_en_covid_2021_03_31_2.xml

Uruchom z katalogu głównego repo (Internet potrzebny tylko raz):
    python scripts/import_icd10_pl.py
    python scripts/import_icd10_pl.py --file sciezka/do/pobranego.xml   # jeśli pobrałaś ręcznie
    python -m medic.db          # baza wgra słownik do tabeli icd10

Przy wgrywaniu baza przypisuje każdemu kodowi urazu (S00–T98) komórkę macierzy
okolica × rodzaj (medic/logic/injury_cells.py → classify_icd), np. S72.0 → lower_limb / fracture.
"""
import argparse
import csv
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://api.dane.gov.pl/media/resources/20240319/ICD10_PL_en_covid_2021_03_31_2.xml"
RAW_PATH = ROOT / "data" / "raw" / "ICD10_PL.xml"
OUT_CSV = ROOT / "data" / "icd10_pl.csv"
CODE_RE = re.compile(r"^[A-Z]\d{2}(\.\d+)?$")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("†", "").replace("*", "")).strip()


def download() -> Path:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists():
        print(f"Plik już jest: {RAW_PATH.relative_to(ROOT)}")
        return RAW_PATH
    print(f"Pobieram {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            RAW_PATH.write_bytes(r.read())
    except OSError as e:
        sys.exit(f"Nie udało się pobrać ({e}).\nPobierz plik w przeglądarce:\n  {URL}\n"
                 f"zapisz jako {RAW_PATH.relative_to(ROOT)} i uruchom skrypt ponownie.")
    print(f"Zapisano {RAW_PATH.relative_to(ROOT)} ({RAW_PATH.stat().st_size // 1024} KB)")
    return RAW_PATH


def parse(path: Path) -> list[dict]:
    root = ET.parse(path).getroot()
    rows, seen = [], set()
    for node in root.iter():
        if _local(node.tag) != "node":
            continue
        code = (node.get("code") or "").strip()
        if not CODE_RE.match(code) or code in seen:
            continue                      # rozdziały (zakresy A00–B99), węzły grupujące
        name_pl, name_en = "", ""
        for child in node:                # tylko bezpośrednie dzieci tego węzła
            t = _local(child.tag)
            if t == "name":
                name_pl = _clean(child.text)
            elif t == "attributes":
                for a in child:
                    if _local(a.tag) == "attribute" and (a.get("name") or "").upper() == "EN":
                        name_en = _clean(a.text)
        if name_pl:
            seen.add(code)
            rows.append({"code": code, "name_pl": name_pl, "name_en": name_en})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, help="Lokalny plik XML zamiast pobierania")
    args = ap.parse_args()
    rows = parse(args.file or download())
    if not rows:
        sys.exit("Nie znaleziono żadnych kodów — sprawdź, czy to właściwy plik XML.")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["code", "name_pl", "name_en"])
        w.writeheader()
        w.writerows(rows)
    injuries = [r for r in rows if r["code"][0] in "ST"]
    print(f"Zapisano {OUT_CSV.relative_to(ROOT)}: {len(rows)} kodów, w tym {len(injuries)} urazów (S/T)")
    for r in injuries[:: max(1, len(injuries) // 6)][:6]:
        print(f"  {r['code']:7} {r['name_pl'][:70]}")
    print("Teraz uruchom: python -m medic.db --reset")


if __name__ == "__main__":
    main()
