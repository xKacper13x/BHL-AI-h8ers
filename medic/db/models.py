"""
Modele danych (Pydantic v2).

Dwie grupy:
  1. Encje z bazy: Patient, Staff, InventoryItem (+ Injury, Treatment w karcie).
  2. Argumenty narzędzi: RegisterPatientArgs itd. — z nich generujemy schemat JSON
     dla modelu językowego (tool_schema()). Opisy pól SĄ instrukcją dla LLM, piszcie je starannie.

Karta pacjenta odpowiada tabeli "Podział odpowiedzialności":
  - register_patient (LLM): raw_report, description, label, mechanism, injuries, conditions,
    treatment_given, age, can_walk, breathing, resp_rate, perfusion, mental_status,
    severe_bleeding, bleeding_site, tourniquet_time
  - register_patient (KOD, nie LLM): injury_tags (z typów obrażeń), triage_color (SALT),
    triage_reason, evac_priority, required_role, reassessed_at
    oraz nature / cell_id / icd10 w każdym obrażeniu  → medic/logic/card.py
  - deduplikacja: incident_id
  - assign_specialists / allocate_supplies: status, proposal
  - warstwa ACP po zgodzie: assigned_staff_id, allocated_supplies

TriageColor, PatientStatus, InjuryType pochodzą z medic/constants.py (wspólne stałe zespołu).
Enumy okolic, rodzajów w macierzy i stanów są generowane z data/injury_taxonomy.json
i data/conditions.json. InjuryType → komórka macierzy: medic/logic/injury_cells.py.

Zasada anty-halucynacyjna: każde pole, którego może nie być w opisie sytuacji,
jest Optional z domyślnym None. Model ma zostawić null, a nie zgadywać.
"""
from __future__ import annotations

import json
import sqlite3
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from medic.constants import TRIAGE_ALGORITHM, InjuryType, PatientStatus, TriageColor
from medic.logic import taxonomy as _tax

# ---------------------------------------------------------------------------
# Słowniki (generowane z plików JSON)
# ---------------------------------------------------------------------------
Region = Enum("Region", {i: i for i in _tax.region_ids()}, type=str)
Nature = Enum("Nature", {i: i for i in _tax.nature_ids()}, type=str)
Severity = Enum("Severity", {i: i for i in _tax.severity_ids()}, type=str)
ConditionId = Enum("ConditionId", {i: i for i in _tax.condition_ids()}, type=str)

# TriageColor, PatientStatus, InjuryType — z medic/constants.py (wspólne stałe zespołu)
TRIAGE_PL = {"RED": "czerwony", "YELLOW": "żółty", "GREEN": "zielony", "BLACK": "czarny", None: "nieoceniony"}


class EvacPriority(str, Enum):
    urgent = "urgent"
    priority = "priority"
    routine = "routine"
    none = "none"


class Perfusion(str, Enum):
    ok = "ok"        # tętno na nadgarstku wyczuwalne / nawrót kapilarny ≤ 2 s
    poor = "poor"    # brak tętna na nadgarstku / nawrót kapilarny > 2 s


class MentalStatus(str, Enum):
    A = "A"   # przytomny
    V = "V"   # reaguje na głos / wykonuje polecenia
    P = "P"   # reaguje tylko na ból
    U = "U"   # nie reaguje


# ---------------------------------------------------------------------------
# Elementy karty (kolumny JSON w tabeli patients)
# ---------------------------------------------------------------------------
class InjuryInput(BaseModel):
    """Jedno obrażenie: typ ze słownika zespołu + okolica. To wypełnia LLM."""
    model_config = ConfigDict(use_enum_values=True)

    type: InjuryType = Field(..., description="Typ obrażenia ze słownika")
    region: Optional[Region] = Field(None, description="Okolica ciała (lista OKOLICE CIAŁA); null jeśli nie podano")
    severity: Optional[Severity] = Field(None, description="Stopień, tylko jeśli wynika z opisu")
    note: Optional[str] = Field(None, description="Szczegóły słowami z opisu, np. 'rana szarpana nad lewym okiem'")


class Injury(InjuryInput):
    """Obrażenie w karcie: to, co podał LLM + pola uzupełnione przez KOD (card.py)."""
    nature: Optional[Nature] = None          # rodzaj w macierzy (kolumna)
    cell_id: Optional[str] = None            # np. "head:open_wound"
    icd10: list[str] = []                    # kategorie ICD-10, np. ["S01"]


class Treatment(BaseModel):
    time: str                       # ISO
    action: str                     # np. "staza", "opatrunek", "koc termiczny"
    item_id: Optional[str] = None   # ID z inventory, jeśli zużyto sprzęt
    by: Optional[str] = None        # ID personelu


class SupplyAllocation(BaseModel):
    item_id: str
    qty: int = Field(1, ge=1)


JSON_FIELDS = ("injuries", "injury_tags", "conditions", "treatment_given", "allocated_supplies", "proposal")
BOOL_FIELDS = ("can_walk", "breathing", "severe_bleeding")


# ---------------------------------------------------------------------------
# Encje
# ---------------------------------------------------------------------------
class Patient(BaseModel):
    model_config = ConfigDict(validate_assignment=True, use_enum_values=True)

    id: str
    name: Optional[str] = None                 # imię i nazwisko — główny sposób wyszukiwania pacjenta
    incident_id: Optional[str] = None
    # register_patient (LLM)
    raw_report: Optional[str] = None
    description: Optional[str] = None
    label: Optional[str] = None
    mechanism: Optional[str] = None
    age: Optional[int] = None
    injuries: list[Injury] = []
    injury_tags: list[InjuryType] = []
    conditions: list[ConditionId] = []
    treatment_given: list[Treatment] = []
    can_walk: Optional[bool] = None
    breathing: Optional[bool] = None
    resp_rate: Optional[int] = Field(None, ge=0, le=80)
    perfusion: Optional[Perfusion] = None
    mental_status: Optional[MentalStatus] = None
    severe_bleeding: Optional[bool] = None
    bleeding_site: Optional[Region] = None
    tourniquet_time: Optional[str] = None
    # register_patient (KOD)
    triage_color: Optional[TriageColor] = None      # None = jeszcze nieoceniony
    triage_algorithm: Optional[str] = None
    triage_reason: Optional[str] = None
    evac_priority: Optional[EvacPriority] = None
    required_role: Optional[str] = None
    reassessed_at: Optional[str] = None
    treated_at: Optional[str] = None           # koniec opieki (release_staff); nowa ocena go unieważnia
    # assign_specialists / allocate_supplies / ACP
    status: PatientStatus = PatientStatus.WAITING
    proposal: Optional[dict] = None
    assigned_staff_id: Optional[str] = None
    allocated_supplies: list[SupplyAllocation] = []
    location: Optional[str] = None
    notes: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    @property
    def color_pl(self) -> str:
        return TRIAGE_PL[self.triage_color]

    @property
    def icd10(self) -> list[str]:
        """Wszystkie kategorie ICD-10 pacjenta: z obrażeń (macierz) i ze stanów (conditions.json)."""
        codes = [c for inj in self.injuries for c in inj.icd10]
        for cid in self.conditions:
            cond = _tax.get_condition(cid)
            if cond:
                codes += cond.get("icd10", [])
        return list(dict.fromkeys(codes))

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Patient":
        d = dict(row)
        for k in JSON_FIELDS:
            if isinstance(d.get(k), str):
                d[k] = json.loads(d[k])
        return cls.model_validate(d)

    def to_db(self) -> dict:
        """Słownik gotowy do INSERT/UPDATE (JSON zserializowany, bool → 0/1)."""
        d = self.model_dump(mode="json", exclude={"created_at", "updated_at"})
        for k in JSON_FIELDS:
            d[k] = None if d[k] is None else json.dumps(d[k], ensure_ascii=False)
        for k in BOOL_FIELDS:
            d[k] = None if d[k] is None else int(d[k])
        return d


class Staff(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    id: str
    name: str
    role: str                          # opis roli (tekst z seed.json)
    role_id: Optional[str] = None      # id roli z data/roles.json → możliwości
    competencies: list[str] = []
    current_load: int = 0
    max_load: int = 3
    fatigue: int = Field(0, ge=0, le=10)
    on_duty: bool = True

    @property
    def has_capacity(self) -> bool:
        return self.on_duty and self.current_load < self.max_load

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Staff":
        d = dict(row)
        if isinstance(d.get("competencies"), str):
            d["competencies"] = json.loads(d["competencies"])
        return cls.model_validate(d)


class InventoryItem(BaseModel):
    id: str
    name: str
    category: str
    quantity: int = Field(ge=0)
    unit: str = "szt"
    min_quantity: int = 0

    @property
    def is_low(self) -> bool:
        return self.quantity < self.min_quantity

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "InventoryItem":
        return cls.model_validate(dict(row))


# ---------------------------------------------------------------------------
# Argumenty narzędzi (schemat = formularz dla LLM)
# ---------------------------------------------------------------------------
class RegisterPatientArgs(BaseModel):
    """Zarejestruj poszkodowanego na podstawie meldunku. Wypełnij TYLKO pola, które wynikają
    z opisu; wszystko inne zostaw jako null — system dopyta. Triaż, priorytet ewakuacji,
    kody ICD-10 i wymaganą kompetencję liczy system, nie wpisuj ich."""
    model_config = ConfigDict(use_enum_values=True)

    raw_report: str = Field(..., description="Oryginalny meldunek, słowo w słowo")
    name: Optional[str] = Field(None, description="Imię i nazwisko poszkodowanego, jeśli padło w meldunku (np. 'Jan Kowalski', 'szer. Nowak'); null jeśli nieznane")
    description: Optional[str] = Field(None, description="Ten sam meldunek uporządkowany w 1–2 zdaniach")
    label: Optional[str] = Field(None, description="Krótka etykieta do rozpoznania osoby, np. 'mężczyzna ~60, niebieska kurtka'")
    age: Optional[int] = Field(None, description="Wiek w latach; przybliżony, jeśli podano np. 'około 60'")
    mechanism: Optional[str] = Field(None, description="Mechanizm urazu: wybuch, upadek, wypadek pojazdu, postrzał...")
    injuries: list[InjuryInput] = Field(default_factory=list, description="Obrażenia z opisu: typ + okolica, po jednym wpisie na każde obrażenie")
    conditions: list[ConditionId] = Field(default_factory=list, description="Rozpoznane stany nagłe z listy STANY NAGŁE (np. hypothermia, hemorrhagic_shock), tylko jeśli objawy na to wskazują")
    minor_injuries_only: Optional[bool] = Field(None, description="true tylko gdy wszystkie obrażenia są drobne (otarcia, małe skaleczenia, skręcenia, małe oparzenie); null jeśli nie wiadomo")
    treatment_given: list[str] = Field(default_factory=list, description="Pomoc już udzielona, np. 'założona staza', 'opatrunek'")
    can_walk: Optional[bool] = Field(None, description="Czy porusza się o własnych siłach")
    breathing: Optional[bool] = Field(None, description="Czy oddycha samodzielnie")
    breathing_after_airway: Optional[bool] = Field(None, description="Tylko gdy nie oddychał: czy zaczął po udrożnieniu dróg oddechowych")
    resp_rate: Optional[int] = Field(None, description="Liczba oddechów na minutę, tylko jeśli podano liczbę")
    perfusion: Optional[Perfusion] = Field(None, description="ok = tętno na nadgarstku wyczuwalne lub nawrót kapilarny ≤ 2 s; poor = brak tętna na nadgarstku lub nawrót > 2 s")
    mental_status: Optional[MentalStatus] = Field(None, description="AVPU: A przytomny, V reaguje na głos i wykonuje polecenia, P tylko na ból, U nie reaguje")
    severe_bleeding: Optional[bool] = Field(None, description="Czy jest krwotok zagrażający życiu (tryska, kałuża, przesiąka)")
    bleeding_controlled: Optional[bool] = Field(None, description="Czy krwotok został opanowany (staza, opatrunek uciskowy)")
    bleeding_site: Optional[Region] = Field(None, description="Okolica krwotoku")
    tourniquet_time: Optional[str] = Field(None, description="Godzina założenia stazy, jeśli podano")
    location: Optional[str] = Field(None, description="Gdzie jest poszkodowany")


class AllocateSuppliesArgs(BaseModel):
    """Przydziel sprzęt z magazynu pacjentom według priorytetu triażu."""
    patient_ids: Optional[list[str]] = Field(None, description="Konkretni pacjenci; null = wszyscy aktywni")
    dry_run: bool = Field(True, description="true = tylko plan przydziału, bez zmiany stanów magazynu")


class AssignSpecialistsArgs(BaseModel):
    """Przypisz pacjentów do personelu: najpierw RED, każdy do najmniej obciążonej osoby z kompetencją."""
    patients: Optional[list[str]] = Field(None, description="Konkretni pacjenci — imię i nazwisko (albo samo nazwisko), opis lub ID; null = wszyscy bez opieki")
    patient_ids: Optional[list[str]] = Field(None, description="ID pacjentów (P-0001...), jeśli są znane; zwykle wystarczy patients")


class SelfCareProcedureArgs(BaseModel):
    """Instrukcja pierwszej pomocy dla czekającego pacjenta (bez leków i dawek), z cytatem źródła."""
    patient: str = Field(..., description="Pacjent — imię i nazwisko (albo samo nazwisko), opis lub ID")
    question: Optional[str] = Field(None, description="Konkretne pytanie, jeśli pacjent o coś pyta")


class PatientGuidanceArgs(BaseModel):
    """Co zrobić z pacjentem: aktualne instrukcje z karty (działania dla personelu albo samopomoc dla
    czekającego), czerwone flagi i świeży kod QR do zeskanowania telefonem. Użyj, gdy operator pyta
    o konkretnego pacjenta, np. "co zrobić z Kowalskim", "instrukcje dla Anny Nowak", "daj QR dla tego z niebieską kurtką"."""
    patient: str = Field(..., description="Pacjent — imię i nazwisko albo samo nazwisko (tak jak powiedział operator), "
                                          "ewentualnie opis z etykiety lub ID typu P-0004")
    audience: Literal["auto", "specialist", "patient"] = Field(
        "auto", description="specialist = instrukcje dla personelu; patient = samopomoc dla czekającego; "
                            "auto = wg stanu pacjenta (ma przydział → personel, czeka → pacjent)")


class ClassifyWoundPhotoArgs(BaseModel):
    """Rozpoznaje rodzaj rany ze zdjęcia lokalnym modelem (offline): otarcie, siniak, skaleczenie, rana szarpana,
    rana kłuta, oparzenie I/II/III stopnia. Zwraca pewność i propozycję obrażenia do register_patient.
    Użyj, gdy operator poda ścieżkę do zdjęcia rany, np. "co to za rana: zdjecia/rana1.jpg"."""
    model_config = ConfigDict(use_enum_values=True)

    image_path: str = Field(..., description="Ścieżka do pliku ze zdjęciem rany (jpg/png), tak jak podał operator")
    region: Optional[Region] = Field(None, description="Okolica ciała, jeśli operator ją podał; inaczej null")
    patient: Optional[str] = Field(None, description="Imię i nazwisko pacjenta, jeśli zdjęcie dotyczy konkretnej osoby")


class ManageInventoryArgs(BaseModel):
    """Obsługa magazynu medycznego (apteczki): odczyt pełnego stanu zapasów i rezerwacji, sprawdzenie braków,
    ręczne wydanie/zużycie sprzętu, uzupełnienie dostawy lub korekta inwentaryzacyjna.
    Zmiany stanów (use/restock/set) tworzą propozycję czekającą na akceptację operatora."""

    action: Literal["status", "low_stock", "use", "restock", "set"] = Field(
        "status",
        description="status = pokaż stan magazynu; low_stock = tylko braki poniżej minimum; "
                    "use = wydaj/zużyj sprzęt (-quantity); restock = dodaj dostawę (+quantity); "
                    "set = ustaw dokładny stan (=quantity)",
    )
    item: Optional[str] = Field(
        None,
        description="Nazwa pozycji, skrót lub ID z magazynu (np. 'staza', 'gaza hemostatyczna', 'hydrożel', 'I10'); "
                    "wymagane dla use/restock/set, opcjonalny filtr dla status",
    )
    quantity: Optional[int] = Field(
        None,
        ge=0,
        description="Liczba sztuk (wymagane >= 1 dla use i restock; >= 0 dla set)",
    )
    category: Optional[str] = Field(
        None,
        description="Opcjonalny filtr kategorii dla status (np. 'krwotok', 'oddychanie', 'krążenie', 'oparzenia')",
    )


class GetTriageStatusArgs(BaseModel):
    """Pobiera aktualny stan triażu, kolejkę priorytetów (SALT), oczekujące propozycje, obciążenie personelu
    i braki w magazynie, albo szczegółową kartę i wojskowy raport MIST dla konkretnego pacjenta.
    Użyj przy pytaniach o kolejkę rannych, tabelę priorytetów, status konkretnej osoby, raport MIST lub zasoby."""
    model_config = ConfigDict(use_enum_values=True)

    patient: Optional[str] = Field(
        None,
        description="Konkretny pacjent — imię i nazwisko, nazwisko, opis z etykiety lub ID (np. 'Kowalski', 'P-0002') "
                    "— zwraca szczegółową kartę i raport MIST; null = cała kolejka triażowa",
    )
    triage_color: Optional[TriageColor] = Field(
        None,
        description="Filtr koloru triażu SALT (RED, YELLOW, GREEN, BLACK); null = wszystkie kolory",
    )
    status: Optional[PatientStatus] = Field(
        None,
        description="Filtr statusu pacjenta (waiting, assigned, evacuated, deceased); null = wszyscy aktywni",
    )
    include_inactive: bool = Field(
        False,
        description="true = uwzględnij też ewakuowanych (evacuated) i zmarłych (deceased)",
    )
    include_resources: bool = Field(
        True,
        description="true = dołącz podsumowanie obciążenia personelu i braków w magazynie (low stock)",
    )


class GetResourceStatusArgs(BaseModel):
    """Sprawdza aktualne obłożenie lekarzy i personelu (kto jest wolny, zajęty, zmęczony lub poza dyżurem,
    kogo ma pod opieką) oraz bieżący stan magazynu (wraz z rezerwacjami w propozycjach i brakami).
    Opcjonalnie eksportuje gotowy raport do pliku Markdown (.md) lub arkuszy CSV pod Excela.
    Użyj przy pytaniach: 'którzy lekarze są wolni', 'obłożenie personelu', 'raport zasobów / magazynu'."""

    role: Optional[str] = Field(
        None,
        description="Opcjonalny filtr roli personelu, np. 'lekarz', 'chirurg', 'pielęgniarka', 'ratownik'; null = cały personel",
    )
    availability: Literal["all", "free", "busy", "off_duty"] = Field(
        "all",
        description="Filtr dostępności personelu: all = wszyscy, free = tylko wolni na dyżurze, "
                    "busy = zajęci/pełni na dyżurze, off_duty = odpoczywający poza dyżurem",
    )
    include_inventory: bool = Field(
        True,
        description="true = dołącz pełną tabelę stanu magazynowego i braków",
    )
    export_format: Literal["none", "markdown", "csv", "both"] = Field(
        "none",
        description="Zapis raportu na dysk (data/reports/): none = bez zapisu, markdown = raport .md, "
                    "csv = arkusze .csv gotowe do otwarcia w Excelu, both = .md i .csv",
    )


def tool_schema(name: str, args_model: type[BaseModel]) -> dict:
    """Schemat narzędzia w formacie Ollama / OpenAI tools."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": (args_model.__doc__ or "").strip(),
            "parameters": args_model.model_json_schema(),
        },
    }


TOOL_ARGS = {
    "register_patient": RegisterPatientArgs,
    "allocate_supplies": AllocateSuppliesArgs,
    "assign_specialists": AssignSpecialistsArgs,
    "self_care_procedure": SelfCareProcedureArgs,
    "patient_guidance": PatientGuidanceArgs,
    "classify_wound_photo": ClassifyWoundPhotoArgs,
    "manage_inventory": ManageInventoryArgs,
    "get_triage_status": GetTriageStatusArgs,
    "get_resource_status": GetResourceStatusArgs,
}


def all_tool_schemas() -> list[dict]:
    return [tool_schema(n, m) for n, m in TOOL_ARGS.items()]
