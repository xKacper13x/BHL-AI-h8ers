# FieldMedic — Dokumentacja Techniczna i Architektura

Dokumentacja opisuje architekturę systemu **FieldMedic** (`BHL-AI-h8ers`), mechanizmy niezawodności i ograniczania halucynacji lokalnych modeli LLM, logikę kliniczną SALT, zatwierdzanie decyzji przez operatora (Human-in-the-loop), klasyfikację zdjęć offline oraz schemat bazy danych SQLite.

---

## 1. Architektura systemu i przepływ danych

System rozdziela **ekstrakcję intencji i parametrów z chaotycznego języka polskiego** (zadanie LLM) od **decyzji klinicznych, orkiestracji zasobów, zatwierdzania zmian i formatowania odpowiedzi** (deterministyczny kod Pythona).

```mermaid
flowchart TD
    U["Operator (JetBrains Air / Terminal CLI)"] -->|ACP stdio / CLI| S["MedicAcpAgent / scripts/chat.py"]
    S --> V{"Wykryto ścieżkę zdjęcia?<br/>(extract_image_paths + dedup Air)"}
    V -->|Tak, 1 zdjęcie| Y["YOLO11 ONNX offline<br/>(wound_cls_yolo11s_v2)"]
    V -->|>1 zdjęć| B["Blokada: poproś o 1 zdjęcie / ranny"]
    V -->|Nie| A["Agent.run()"]
    Y -->|Notatka YOLO| A

    A -->|"Historia (<=4500 znaków) + 8 lekkich narzędzi"| L["LLM (Ollama qwen2.5:7b / OpenAI)<br/>tylko ekstrakcja JSON"]
    L -->|register_patient| R["register.handle()<br/>_drop_unconfirmed + _infer_from_report<br/>+ SALT + consistency + differential"]

    R -->|status = needs_info| Q["render_needs_info()<br/>(Natychmiastowy zwrot pytań — bez pętli LLM)"]
    R -->|status = registered/updated| P1["ACP request_permission / CLI [T/n]<br/>Zatwierdź kartę pacjenta"]
    P1 -->|Odrzucono| REJ["Usunięcie szkicu + audit patient.reject"]
    P1 -->|Zatwierdzono| PIPE{"Deterministyczny pipeline<br/>wg koloru SALT"}

    PIPE -->|RED / YELLOW| SP["assign_specialists + zgoda operatora<br/>+ auto-odświeżenie QR (personel/pacjent/wywłaszczeni)"]
    SP --> SUP1["allocate_supplies + zgoda operatora"]
    PIPE -->|GREEN| GD["patient_guidance (samopomoc + QR)"]
    GD --> SUP2["allocate_supplies + zgoda operatora"]
    PIPE -->|BLACK| BLK["Bez rezerwacji personelu i sprzętu"]

    SP --> MD["medic/render.py<br/>Deterministyczna karta Markdown"]
    SUP1 --> MD
    SUP2 --> MD
    BLK --> MD
    MD --> DB[("SQLite WAL (data/medic.db)<br/>+ kopie zapasowe + audit SHA-256")]
```

---

## 2. Mechanizmy anty-halucynacyjne i praca w limicie 4096 tokenów

Lokalne modele 3B–7B pod presją czasu mają tendencję do zmyślania parametrów życiowych, zapętlania wywołań narzędzi, mieszania języków (np. wtrąceń cyrylicy) i przepełniania domyślnego okna kontekstu **4096 tokenów**. W kodzie wprowadzono 6 warstw ochrony:

1. **Deterministyczna pre-analiza zdjęć przed LLM (`medic/tools/__init__.py`)**:
   - `extract_image_paths()` wykrywa ścieżki obrazów z wiadomości (w tym deduplikuje podwójne załączniki JetBrains Air: `@plik.jpg` + `![plik.jpg](<.../air/prompt-attachments/AIR_Screenshot_...jpg>)` po nazwie `alt`, ścieżce cache Air i sumie SHA-256).
   - Klasyfikator `classify_wound_photo` nie jest wystawiany jako narzędzie LLM — uruchamia się raz deterministycznie w `Agent.run()`. Przy `low_confidence=True` notatka zakazuje LLM-owi wpisywania niepewnego typu rany do `injuries`, dzięki czemu `find_image_discrepancies()` zawsze pyta operatora o weryfikację.
2. **Blokada zmyślonych parametrów (`_drop_unconfirmed` + `_infer_from_report`)**:
   - `_drop_unconfirmed()` usuwa z argumentów LLM parametry SALT (`breathing`, `resp_rate`, `perfusion`, `mental_status`, `can_walk`, `severe_bleeding`), jeśli w meldunku operatora (lub pytaniu, na które odpowiada) nie pojawiły się potwierdzające je słowa kluczowe.
   - `_infer_from_report()` w `medic/tools/register.py` deterministycznie wnioskuje wyłącznie jednoznaczne fakty kliniczne (np. niezaprzeczone *„mówi / rozmawia / krzyczy”* -> `breathing=True`, `mental_status="A"`; *„chodzi”* -> `can_walk=True`; *„leży / nie chodzi”* -> `can_walk=False`) oraz normalizuje polskie i angielskie synonimy urazów i okolic (`oparzenie` -> `burn`, `dłoń` -> `upper_limb`).
3. **Natychmiastowe zatrzymanie na `needs_info` + automatyczne dopięcie `patient_id`**:
   - Po zwrocie `status="needs_info"` z `register_patient`, `Agent.run()` **nie wywołuje modelu ponownie** w tej samej turze — zwraca deterministyczną listę pytań z `medic/render.py`. Uniemożliwia to samo-odpowiadanie LLM-a na własne pytania.
   - W kolejnej turze `_last_pending_draft_id()` automatycznie podstawia `patient_id` otwartego szkicu, nawet jeśli LLM pominie to pole.
4. **Deterministyczny post-triage pipeline i renderowanie kart w Pythonie (`medic/agent.py`, `medic/render.py`)**:
   - Po zatwierdzeniu karty `register_patient` Python sam uruchamia `assign_specialists`, `allocate_supplies` i `patient_guidance` zgodnie z kolorem SALT i buduje kompletną kartę Markdown (`🔴/🟡/🟢/⚫`, powód SALT, personel, sprzęt, instrukcje samopomocy, czerwone flagi i link/podgląd kodu QR).
   - Usunięcie wymuszanego pola wolnotekstowego `reason` z definicji narzędzi eliminuje wtrącenia obcojęzyczne (np. cyrylicę) w komunikatach postępu.
5. **Budżet kontekstu `< 4096` tokenów (`medic/tools/get_status.py`, `medic/llm_client.py`, `medic/agent.py`)**:
   - Narzędzia odczytowe (`get_triage_status`, `get_resource_status`, odczyt `manage_inventory`) zostały scalone w jedno lekkie narzędzie `get_status` (statyczny prompt + 8 narzędzi zajmuje ~8,4 tys. znaków ≈ ~2370 tokenów).
   - `to_input()` w `medic/llm_client.py` przycina stare tury rozmowy (domyślnie `MEDIC_MAX_HISTORY_CHARS=4500`, `MAX_OLD_TOOL_CHARS=900`) zawsze całymi turami, nigdy nie osierocając par `function_call` / `function_call_output`.
   - `tool_result_message()` w `medic/agent.py` ogranicza JSON trafiający do okna LLM do `2600` znaków (preferując czytelne pole `text`), zachowując pełny słownik w `AgentResult.tool_results`.
6. **Routing klienta LLM (`medic/llm_client.py`)**:
   - Domyślnie łączy się z lokalną Ollamą (`http://localhost:11434/v1`, `qwen2.5:7b`, `temperature=0.0`).
   - Gdy w `.env` podany jest klucz OpenAI (`sk-...`) lub model `gpt-*`/`o1`/`o3`/`o4` bez `OPENAI_BASE_URL`, automatycznie kieruje zapytania do oficjalnego API OpenAI i pomija nieobsługiwany parametr `temperature` dla modeli rozumujących.

---

## 3. Logika kliniczna (`medic/logic/`)

| Moduł | Odpowiedzialność |
|---|---|
| `salt_triage.py` | Implementacja protokołu **SALT** (Sort → Assess → Lifesaving Interventions → Treatment/Transport): kolejność `SORT` (1–3), oddech i udrożnienie dróg oddechowych (`BLACK`), 4 pytania o zagrożenie życia (`RED`), poważne vs drobne obrażenia (`YELLOW` vs `GREEN`), lista brakujących pól `missing` i pytań `QUESTIONS`. |
| `card.py` | Budowa/aktualizacja obiektu `Patient`: łączy istniejący szkic z nowymi danymi, mapuje urazy na komórki macierzy (`injury_cells.json`), przypisuje kody **ICD-10 PL**, wyznacza wymaganą rolę i kompetencję. |
| `consistency.py` | Kontrola rozbieżności między surowym meldunkiem (`raw_report`) lub wynikiem zdjęcia YOLO a argumentami LLM (np. wzmianka o masywnym krwotoku, amputacji, stanie krytycznym lub niezgodności ze zdjęciem). |
| `differential.py` | Weryfikacja stanów nagłych o podobnych objawach (np. hipoglikemia vs hipotermia / udar cieplny) — niepewny stan wymaga potwierdzenia operatora. |
| `injury_cells.py` & `taxonomy.py` | Macierz 62 komórek `okolica × rodzaj urazu` z objawami, kodami ICD-10, działaniami specjalisty, instrukcjami samopomocy i czerwonymi flagami. |
| `self_care.py` | Wyznacza najostrożniejszy poziom samopomocy (`self` / `bridge` / `none`), kroki pierwszej pomocy (bez leków i dawek) oraz obowiązkowe czerwone flagi dla czekających. |
| `qr_card.py` | Generuje treść kart dla specjalisty (`specialist_text`) i pacjenta (`patient_text`) do `MAX_CHARS = 1200` znaków oraz zapisuje kody QR PNG z kodowaniem **UTF-8 ECI** (`segno`, korekcja błędów `M`). |
| `assignment.py` & `capabilities.py` | Logika dopasowania ról i kompetencji (`data/roles.json`) do urazów oraz obciążenia/zmęczenia personelu. |

---

## 4. Human-in-the-loop, odświeżanie QR i dziennik audytowy

### Zatwierdzanie zmian (`medic/tools/approvals.py`, `medic/acp_server.py`)
Wszystkie operacje zapisujące stan w bazie działają w trybie **propozycji (`dry_run` / `pending_approval`)**:
- `register_patient` — utworzenie lub aktualizacja zfinalizowanej karty pacjenta,
- `assign_specialists` — przydział personelu (w tym wywłaszczenia `RED > YELLOW`),
- `allocate_supplies` — wydanie sprzętu z magazynu,
- `manage_inventory` — ręczne wydanie, dostawa lub korekta magazynu.

Przepływ w `MedicAcpAgent` (`medic/acp_server.py`):
1. `Agent.run()` działa w wątku roboczym (`asyncio.to_thread`), a komunikaty postępu (`on_event`) oraz prośby o zgodę (`confirm_proposal`) są bezpiecznie przekazywane do pętli `asyncio` przez `asyncio.run_coroutine_threadsafe`.
2. Przed pytaniem o zgodę agent przesyła podgląd propozycji (`📋 ...`), a następnie wywołuje ACP `session/request_permission` z opcjami `Zatwierdź` / `Odrzuć`.
3. Przy **Zatwierdź**: wykonywana jest kopia zapasowa SQLite (`data/backups/medic_v<N>_<timestamp>.db`), transakcyjny zapis w bazie oraz wpis w `audit_log` z aktorem `"operator"`.
4. Przy **Odrzuć**: propozycja jest czyszczona (w tym roboczy szkic `needs_info` przy odrzuceniu nowej karty), a odmowa trafia do `audit_log`.

### Automatyczne odświeżanie kodów QR (`patient_guidance.py` + `approvals.py`)
Po zatwierdzeniu `assign_specialists` (`commit_proposal`):
- dla każdego **przypisanego** pacjenta odświeżane są oba pliki QR: karta dla personelu (`_dla_SXX.png`) oraz karta dla pacjenta (`_pacjent.png`) z nadpisanym statusem `"przypisano: <lekarz> – zostań na miejscu, personel jest w drodze"` (z zachowaniem UTF-8 ECI i limitu 1200 znaków);
- dla każdego **wywłaszczonego** pacjenta (`unassigned_preempted`) nadpisywany jest jego kod QR z powrotem na status `"czekasz na personel"`.

### Integralność dziennika audytowego
Tabela `audit_log` przechowuje łańcuch kryptograficzny **SHA-256** (`prev_hash` -> `entry_hash`). Weryfikacja spójności (`medic.db.db.verify_audit(con)`) jest widoczna w raportach `get_status` i wykrywa każdą ręczną modyfikację logów.

---

## 5. Moduł wizyjny offline (`medic/vision/`)

- **Klasyfikator ran**: `data/vision/wound_cls_yolo11s_v2.onnx` (YOLO11s-cls, 8 klas: `otarcie`, `siniak`, `skaleczenie`, `rana_szarpana`, `rana_kluta`, `oparzenie_1`, `oparzenie_2`, `oparzenie_3`). Próg pewności: `LOW_CONFIDENCE = 0.55`.
- **Klasyfikator okolicy ciała**: `data/vision/body_region_yolo11n.onnx` (pomocniczy, z wyraźnym zastrzeżeniem o wiarygodności wyłącznie dla ujęć całej sylwetki).
- **Uruchamianie na CPU**: `onnxruntime` + `numpy` + `Pillow` (bez konieczności instalacji PyTorcha i `ultralytics`). Metryki treningu i macierze pomyłek znajdują się w `docs/wound_model/`.

---

## 6. Baza danych SQLite, migracje i słowniki (`medic/db/`, `data/`)

Baza działa lokalnie w pliku `data/medic.db` w trybie **WAL** (Write-Ahead Logging), co pozwala na równoczesny odczyt z panelu `medic/dashboard.py` bez blokowania zapisów agenta.

### Migracje schematu (`PRAGMA user_version`)
Migracje znajdują się na liście `MIGRATIONS` w `medic/db/db.py` i wykonują się automatycznie w transakcji przy każdym `connect()` (z kopią zapasową w `data/backups/` przed aktualizacją):

| Wersja | Zakres zmian |
|---|---|
| `v1` | Tabele `staff`, `inventory`, `patients`, `audit_log` (łańcuch SHA-256), `injury_cell`, `icd10`. |
| `v2` | Role i kompetencje (`roles`, `role_capability`, widok `staff_capability`, `staff.role_id`), działania specjalisty i samopomoc w komórkach macierzy. |
| `v3` | Pole `patients.name` (wyszukiwanie bez polskich znaków i wielkości liter po imieniu, nazwisku, etykiecie lub ID). |
| `v4+` | Kolejne rozszerzenia dopisywane wyłącznie na końcu `MIGRATIONS` (nigdy nie edytuj starszych wpisów). |

### Pliki danych i słowniki

| Plik | Zawartość | Uwagi |
|---|---|---|
| `data/seed.json` | Personel startowy (role, kompetencje, limity obciążenia, zmęczenie) i stan magazynu | Edycja ręczna, potem `python -m medic.db --reset` |
| `data/roles.json` | Macierz uprawnień ról (`chirurg`, `lekarz`, `ratownik`, `pielęgniarka`, `tccc`, `pierwsza_pomoc`) | Odświeżane automatycznie przy starcie |
| `data/injury_taxonomy.json` | Słownik okolic ciała, rodzajów urazów i stopni ciężkości | Źródło dla modeli Pydantic i macierzy |
| `data/conditions.json` | Stany nagłe (wstrząs, hipotermia, anafilaksja, hipoglikemia…) z objawami i samopomocą | Używane przez `differential.py` i `self_care.py` |
| `data/injury_cells.json` | 62 komórki macierzy urazów + mapowania ICD-10 + czerwone flagi | Regeneracja: `python -m medic.logic.injury_cells` |
| `data/icd10_pl.csv` | Oficjalny polski słownik ICD-10 (dane.gov.pl / CeZ) | Regeneracja: `python scripts/import_icd10_pl.py` |
| `data/medic.db`, `data/backups/`, `data/qr/`, `data/reports/` | Pliki robocze generowane w trakcie pracy | Ignorowane przez Git (`.gitignore`) |

---

## 7. Raportowanie (MIST, Markdown, CSV pod Excela)

Narzędzie `get_status` (`medic/tools/get_status.py`) udostępnia wszystkie widoki operacyjne i eksport plików do `data/reports/`:
- **`view="overview"`**: aktualna kolejka SALT (`RED` → `YELLOW` → `GREEN` → `BLACK`), alerty i oczekujące propozycje.
- **`view="patient"`, `query="<nazwisko lub ID>"`**: szczegółowa karta pacjenta + ustandaryzowany raport przekazania **MIST** (Mechanism, Injuries, Signs, Treatment).
- **`view="staff"`, `query="wolni" | "zajęci" | "<rola>"`**: obłożenie lekarzy i personelu (`current_load / max_load`), zmęczenie i dyżur.
- **`view="inventory"`, `query="braki" | "<sprzęt>"`**: stany magazynowe i alarmy niskiego stanu (`LOW STOCK` / `BRAK`).
- **`export="markdown"` / `export="csv"`**: zapisuje gotowy raport zasobów (personel + magazyn + status integralności audytu) w `data/reports/raport_zasobow_<timestamp>.md` lub `.csv` (UTF-8 z BOM dla bezproblemowego otwierania w polskim Excelu).
