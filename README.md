# BHL-AI-h8ters

## Baza danych — uruchomienie lokalne

Agent korzysta z lokalnej bazy **SQLite** (plik `data/medic.db`). Nie trzeba instalować żadnego serwera bazy — SQLite jest wbudowany w Pythona. Baza zakłada się sama przy pierwszym uruchomieniu, a migracje wykonują się automatycznie.

### Wymagania

- Python **3.10+**
- biblioteka `pydantic` (modele danych)
- opcjonalnie `segno` (kody QR z instrukcjami — bez niej treść QR działa, nie powstaje tylko PNG)

### 1. Środowisko (jednorazowo)

Z katalogu głównego repozytorium:

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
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
Baza: medic.db | schemat v3 | personel: 8 | magazyn: 16 | ICD-10: 10586 (urazy w macierzy: 838) | komórki macierzy: 62 | role: 6
  BRAK: Opatrunek hydrożelowy na oparzenia — 7/8 szt
```

**Reset bazy** (usuwa dane i zakłada od nowa — np. przed każdą prezentacją albo po zmianie migracji):
```bash
python -m medic.db --reset
```

> Nie trzeba uruchamiać tego ręcznie przed startem agenta — każde `connect()` w kodzie samo wykonuje migracje i wgrywa dane startowe.

### Praca bez Internetu (wymóg zadania)

W trakcie działania **nic nie łączy się z Internetem**: baza to lokalny plik SQLite, słowniki (ICD-10, role, stany, macierz urazów) leżą w repo w `data/`, triaż, przydziały i kody QR liczą się lokalnie. Jedyne połączenie sieciowe to `localhost` (lokalny model w Ollamie).
Internet jest potrzebny tylko **raz, przy przygotowaniu** — do instalacji paczek i pobrania modeli.

**Przygotowanie (z Internetem, przed odcięciem):**
```bash
pip install -r requirements.txt                       # biblioteki
pip download -r requirements.txt -d vendor/wheels     # paczki instalacyjne na zapas (np. na pendrive / inny laptop)
ollama pull <model>                                   # modele językowe — muszą być pobrane wcześniej
```

**Instalacja na komputerze bez Internetu** (z wcześniej pobranych paczek):
```bash
pip install --no-index --find-links vendor/wheels -r requirements.txt
```
> Paczki są pobierane dla systemu, na którym uruchomiono `pip download` — przygotuj je na tym samym systemie (Windows/Linux) i wersji Pythona, co komputer docelowy.

**Sprawdzenie gotowości** — najlepiej przy wyłączonym Wi-Fi:
```bash
python scripts/check_offline.py
```
Skrypt sprawdza biblioteki, pliki danych, bazę i cały przepływ (rejestracja → triaż SALT → przydział → kod QR) na kopii bazy w pamięci, a na końcu, czy działa lokalny serwer Ollama. Wynik `GOTOWE DO PRACY OFFLINE` = można prezentować bez sieci.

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

### Narzędzia agenta (`medic/tools/`)

| Narzędzie | Kiedy agent je wywołuje | Co robi |
|---|---|---|
| `register_patient` | nowy meldunek o poszkodowanym | karta pacjenta → triaż SALT, komórki macierzy, ICD-10 → zapis → **od razu kod QR z instrukcją dla pacjenta**; zwraca pytania o brakujące dane |
| `assign_specialists` | "przydziel personel", nowi pacjenci w kolejce | propozycje przydziałów (do akceptacji operatora) + kody QR dla specjalistów i czekających |
| `patient_guidance` | "co zrobić z Kowalskim", "instrukcje dla Anny Nowak", "daj QR dla tego w niebieskiej kurtce" | instrukcje z aktualnej karty (dla personelu albo samopomoc) + świeży kod QR + źródła |

**Pacjentów wskazuje się po nazwisku, nie po ID.** Karta ma pole `name` (imię i nazwisko), a wyszukiwanie (`find_patients` / `resolve_patient` w `medic/db/db.py`) działa bez względu na wielkość liter i polskie znaki: wystarczy samo nazwisko albo jego początek (`wojcik` → Łukasz Wójcik, `kowal` → Kowalski / Kowalczyk), opis z etykiety (`niebieska kurtka`) albo ID (`P-0004`, `4`). Przy kilku pasujących osobach narzędzie zwraca listę do wyboru zamiast zgadywać, a przy rejestracji ostrzega, jeśli pacjent o tym nazwisku już jest w kolejce. Pliki QR mają imię w nazwie, np. `data/qr/P-0002_Lukasz_Wojcik_pacjent.png`.

W pętli agenta:
```python
from medic.tools import tool_schemas, call
response = ollama.chat(model=MODEL, messages=messages, tools=tool_schemas())
for tc in response.message.tool_calls or []:
    result = call(tc.function.name, tc.function.arguments, con)   # result["text"] → wiadomość "tool" dla LLM
```

### Przydział personelu (`assign_specialists`) i kody QR

```python
from medic.db import connect
from medic.logic.assignment import plan_assignments, apply_proposal

con = connect()
result = plan_assignments(con)        # propozycje przydziałów + kody QR w data/qr/
print(result["summary"])
apply_proposal(con, "P-0002")         # po akceptacji operatora: status 'assigned', obciążenie +1
```

- Kolejność: RED → nieocenieni → YELLOW → GREEN, w tym samym kolorze — kto dłużej czeka.
- Każdy pacjent trafia do osoby, której **rola** (`data/roles.json`) pokrywa wszystkie jego obrażenia (rodzaj + stopień) i stany nagłe, która ma wymaganą kompetencję i wolne miejsce. Spośród pasujących wygrywa najmniej obciążona i zmęczona, bez marnowania wyżej wykwalifikowanych (chirurg zostaje dla ciężkich przypadków).
- Kto się nie zmieści — zostaje `waiting` z **planem samopomocy** (`medic/logic/self_care.py`): `self` (poradzi sobie sam), `bridge` (pierwsze kroki do czasu pomocy) albo `none` (tylko czekać pod obserwacją).
- Kody QR: `data/qr/<pacjent>_dla_<personel>.png` z profilem pacjenta i działaniami dla specjalisty oraz `data/qr/<pacjent>_pacjent.png` z instrukcją dla czekającego.

**Jak działa skanowanie:** cała treść jest zapisana w samym kodzie (zwykły tekst, nie link do strony). Telefon dekoduje go aparatem lokalnie — bez Internetu, bez serwera i bez instalowania aplikacji. Operator pokazuje kod na ekranie albo drukuje i przykleja do karty pacjenta, specjalista skanuje i czyta instrukcje. Kod ma znacznik UTF-8 (ECI), więc polskie znaki odczytują się poprawnie. Ograniczenia: treść to stan z chwili wygenerowania (po zmianie stanu pacjenta trzeba wygenerować kod ponownie) i maks. ok. 1200 znaków.

Kod dla konkretnego pacjenta z linii poleceń (zawsze z aktualnego stanu karty):
```bash
python -m medic.logic.qr_card Kowalski                  # auto: ma przydział → dla specjalisty, czeka → dla pacjenta
python -m medic.logic.qr_card "Jan Kowalski" --dla patient   # wymuś wersję dla pacjenta (albo: --dla specialist)
python -m medic.logic.qr_card wojcik --terminal         # dodatkowo kod narysowany w terminalu (działa też ID: P-0002)
```

**Skanowanie bez Internetu na iPhonie.** Zwykły aparat iPhone'a otwiera tekst z kodu w Safari (wymaga sieci). Rozwiązanie — skrót w aplikacji **Shortcuts** (wbudowana, działa offline):
1. Shortcuts → **+** → **Add Action** → **Scan QR or Barcode**
2. dodaj **Get Text from Input** (zamienia kod na tekst)
3. dodaj **Quick Look** (pełny tekst na ekranie, z przewijaniem)
4. nazwij skrót (np. „Patient Scanner”) → **Add to Home Screen**

Na Androidzie: aplikacja-skaner działająca offline (np. Binary Eye) albo wbudowany skaner Samsunga (nie Google Lens — ten wymaga sieci). Przetestujcie w trybie samolotowym.

Kto co może — w SQL:
```sql
SELECT name, max_severity FROM staff_capability WHERE kind = 'nature' AND target = 'internal_organ';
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
| v2 | role personelu i ich możliwości (`roles`, `role_capability`, widok `staff_capability`, `staff.role_id`), samopomoc i działania specjalisty w komórkach macierzy |
| v3 | imię i nazwisko pacjenta (`patients.name`) — wyszukiwanie po nazwisku |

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
| `data/seed.json` | personel (rola, kompetencje, obciążenie) i sprzęt | ręcznie, potem `--reset` |
| `data/roles.json` | role i ich możliwości: rodzaje urazów do jakiego stopnia, stany nagłe | ręcznie (odświeża się przy starcie) |
| `data/injury_taxonomy.json` | okolice ciała, rodzaje urazów, stopnie ciężkości | ręcznie |
| `data/conditions.json` | stany nagłe (wstrząs, hipotermia, anafilaksja…) z objawami i samopomocą | ręcznie |
| `data/injury_cells.json` | komórki macierzy okolica × rodzaj: objawy, kody ICD-10, samopomoc, działania specjalisty | generowany: `python -m medic.logic.injury_cells` |
| `data/icd10_pl.csv` | oficjalne polskie nazwy ICD-10 (dane.gov.pl) | generowany: `scripts/import_icd10_pl.py` |
| `medic/constants.py` | wspólne stałe zespołu: kolory SALT, typy obrażeń, statusy | ręcznie |
| `data/medic.db`, `data/backups/`, `data/raw/`, `data/qr/` | baza, kopie, pobrane pliki źródłowe, wygenerowane kody QR | **nie commitujemy** (są w `.gitignore`) |

### Rozwiązywanie problemów

| Problem | Rozwiązanie |
|---|---|
| `ModuleNotFoundError: No module named 'medic'` | Uruchamiaj polecenia z katalogu głównego repo, przez `python -m ...` |
| `ModuleNotFoundError: No module named 'pydantic'` | Aktywuj `.venv` i `pip install -r requirements.txt` (bez sieci: `--no-index --find-links vendor/wheels`) |
| `ICD-10: 0` | Nie uruchomiono jeszcze `scripts/import_icd10_pl.py` albo brak pliku `data/icd10_pl.csv` |
| `database is locked` | Inny proces (agent, panel) trzyma bazę — zamknij go albo poczekaj; baza działa w trybie WAL |
| Błąd `CHECK constraint failed` | Wartość spoza słownika (np. kolor triażu małymi literami) — używaj enumów z `medic/constants.py` |
| Po `git pull` coś nie pasuje do schematu | `python -m medic.db --reset` |
