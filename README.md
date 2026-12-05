# BHL-AI-h8ters

## Baza danych — uruchomienie lokalne

Agent korzysta z lokalnej bazy **SQLite** (plik `data/medic.db`). Nie trzeba instalować żadnego serwera bazy — SQLite jest wbudowany w Pythona. Baza zakłada się sama przy pierwszym uruchomieniu, a migracje wykonują się automatycznie.

### Wymagania

- Python **3.10+**
- biblioteka `pydantic` (modele danych)

### 1. Środowisko (jednorazowo)

Z katalogu głównego repozytorium:

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install pydantic
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pydantic
```

> Jeśli PowerShell blokuje aktywację skryptu: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 2. Polski słownik ICD-10 (jednorazowo, wymaga Internetu)

```bash
python scripts/import_icd10_pl.py
```

Skrypt pobiera **oficjalny polski słownik ICD-10** (Centrum e-Zdrowia, portal dane.gov.pl) i zapisuje go w `data/icd10_pl.csv`.
Przy wgrywaniu do bazy każdy kod urazu (S00–T98) dostaje komórkę macierzy okolica × rodzaj — np. `S72.0 Złamanie szyjki kości udowej` → `lower_limb` / `fracture`.

**Plik CSV commitujemy** — dzięki temu pozostali członkowie zespołu i sam agent działają już bez Internetu.

Jeśli pobieranie się nie uda, skrypt wypisze link. Pobierz plik w przeglądarce, zapisz jako `data/raw/ICD10_PL.xml`
i uruchom skrypt ponownie (albo wskaż plik: `python scripts/import_icd10_pl.py --file ścieżka/do/pliku.xml`).

### 3. Utworzenie bazy i migracje

```bash
python -m medic.db
```

Polecenie:
1. tworzy `data/medic.db`, jeśli nie istnieje,
2. wykonuje wszystkie brakujące migracje (przed każdą zmianą schematu robi kopię w `data/backups/`),
3. wgrywa dane startowe: personel i sprzęt (`data/seed.json`), polski słownik ICD-10 (`data/icd10_pl.csv`), komórki macierzy urazów z objawami (`data/injury_cells.json`).

Przykładowy wynik:
```
Baza: medic.db | schemat v1 | personel: 6 | magazyn: 16 | ICD-10: … (urazy w macierzy: …) | komórki macierzy: 61
  BRAK: Opatrunek hydrożelowy na oparzenia — 7/8 szt
```

**Reset bazy** (usuwa dane i zakłada od nowa — np. przed każdą prezentacją albo po zmianie migracji):
```bash
python -m medic.db --reset
```

> Nie trzeba uruchamiać tego ręcznie przed startem agenta — każde `connect()` w kodzie samo wykonuje migracje i wgrywa dane startowe.

### 4. Użycie w kodzie

```python
from medic.db import connect, get_patient, save_patient, triage_board, available_staff

con = connect()                      # migracje + dane startowe wykonują się automatycznie
for p in triage_board(con):          # kolejka: RED → YELLOW → GREEN, potem wg czasu
    print(p["id"], p["triage_color"], p["label"])
```

Rejestracja pacjenta (rdzeń narzędzia `register_patient`):
```python
from medic.db import connect, next_patient_id, save_patient
from medic.db.models import RegisterPatientArgs
from medic.logic.card import build_card

con = connect()
args = RegisterPatientArgs(raw_report="leży, noga urwana, tryska krew", can_walk=False, breathing=True,
                           severe_bleeding=True, injuries=[{"type": "amputation", "region": "lower_limb"}])
patient, missing = build_card(args, next_patient_id(con), con)   # SALT, komórka macierzy, kody ICD-10
save_patient(con, patient)
# missing = lista pól, o które agent powinien dopytać (np. ["mental_status", "perfusion"])
```

### Jak działają migracje

- Schemat jest wersjonowany przez `PRAGMA user_version` (numer = liczba wykonanych migracji).
- Migracje to lista `MIGRATIONS` w `medic/db/db.py`. Przy starcie baza wykonuje wszystkie, których jeszcze nie ma.
- Każda migracja wykonuje się w transakcji — albo cała, albo wcale.
- Przed zmianą schematu istniejącej bazy powstaje kopia `data/backups/medic_v<N>_<data>.db`.

**Dodanie zmiany w schemacie:**
1. Dopisz nowy element **na końcu** listy `MIGRATIONS` (np. `"ALTER TABLE patients ADD COLUMN x TEXT;"`).
2. Nie zmieniaj istniejących migracji — u innych osób już się wykonały i zmiana nie zostanie zastosowana.
3. Uruchom `python -m medic.db` — zobaczysz nowy numer schematu.
4. Jeśli zmieniasz pola karty pacjenta, zaktualizuj też model `Patient` w `medic/db/models.py`.

| Wersja | Zawartość |
|---|---|
| v1 | schemat początkowy: personel, magazyn, karta pacjenta (wg podziału odpowiedzialności zespołu), dziennik audytowy (łańcuch hashy — „czarna skrzynka”), komórki macierzy urazów (`injury_cell`), polski słownik ICD-10 (`icd10`) |

Słowniki w kodzie:
```python
from medic.db import connect, icd_name_pl, icd_codes, icd_for_cell, get_cell
con = connect()
icd_name_pl(con, "S06.0")                 # 'Wstrząśnienie mózgu'
icd_codes(con, ["S72"])                   # S72 + podkategorie, z polskimi nazwami
icd_for_cell(con, "head", "open_wound")   # wszystkie kody ICD-10 komórki macierzy
get_cell(con, "head", "open_wound")       # komórka: objawy, frazy, czerwone flagi, kompetencja
```

### Pliki danych

| Plik | Co zawiera | Edycja |
|---|---|---|
| `data/seed.json` | personel (kompetencje, obciążenie) i sprzęt | ręcznie, potem `--reset` |
| `data/injury_taxonomy.json` | okolice ciała, rodzaje urazów, stopnie ciężkości | ręcznie |
| `data/conditions.json` | stany nagłe (wstrząs, hipotermia, anafilaksja…) z objawami | ręcznie |
| `data/injury_cells.json` | komórki macierzy okolica × rodzaj: objawy, kody ICD-10, kompetencja | generowany: `python -m medic.logic.injury_cells` |
| `data/icd10_pl.csv` | oficjalne polskie nazwy ICD-10 (dane.gov.pl) | generowany: `scripts/import_icd10_pl.py` |
| `medic/constants.py` | wspólne stałe zespołu: kolory SALT, typy obrażeń, statusy | ręcznie |
| `data/medic.db`, `data/backups/`, `data/raw/` | baza, kopie, pobrane pliki źródłowe | **nie commitujemy** (są w `.gitignore`) |

### Rozwiązywanie problemów

| Problem | Rozwiązanie |
|---|---|
| `ModuleNotFoundError: No module named 'medic'` | Uruchamiaj polecenia z katalogu głównego repo, przez `python -m ...` |
| `ModuleNotFoundError: No module named 'pydantic'` | Aktywuj `.venv` i `pip install pydantic` |
| `ICD-10: 0` | Nie uruchomiono jeszcze `scripts/import_icd10_pl.py` albo brak pliku `data/icd10_pl.csv` |
| `database is locked` | Inny proces (agent, panel) trzyma bazę — zamknij go albo poczekaj; baza działa w trybie WAL |
| Błąd `CHECK constraint failed` | Wartość spoza słownika (np. kolor triażu małymi literami) — używaj enumów z `medic/constants.py` |
| Po `git pull` coś nie pasuje do schematu | `python -m medic.db --reset` |
