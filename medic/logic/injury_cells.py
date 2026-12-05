"""
Komórki macierzy urazów: okolica × rodzaj → opis, objawy, kody ICD-10, stopień, kompetencja.

To jest "wiersz macierzy z objawami": np. head:open_wound = "Rana głowy (krwawiąca głowa)",
kody S01, objawy, potoczne frazy ("krew z głowy", "rozcięta głowa"), czerwone flagi.

Generowanie:  python -m medic.logic.injury_cells      → zapisuje data/injury_cells.json
Ogólne objawy rodzaju urazu biorą się z injury_taxonomy.json, a dla najważniejszych komórek
są nadpisane opisami specyficznymi dla okolicy (OVERRIDES niżej).
Kody ICD-10 liczone ze struktury rozdziału XIX (blok okolicy + 4. znak rodzaju).
Odwrotnie: classify_icd("S72.0") → ("lower_limb", "fracture") — tak baza przypisuje
okolicę i rodzaj każdemu kodowi z polskiego słownika ICD-10 (tabela icd10).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CELLS_PATH = DATA_DIR / "injury_cells.json"

# --- ICD-10: bloki okolic (dziesiątki S) i 4. znak rodzaju -----------------
REGION_BLOCKS = {
    "head": ["S0"], "neck": ["S1"], "chest": ["S2"], "abdomen_pelvis": ["S3"],
    "upper_limb": ["S4", "S5", "S6"], "lower_limb": ["S7", "S8", "S9"],
    "junctional": ["S3", "S4", "S1"],   # pachwina (S3x), pacha (S4x), podstawa szyi (S1x)
}
NATURE_DIGIT = {"superficial": "0", "open_wound": "1", "fracture": "2",
                "dislocation_sprain": "3", "nerve": "4", "blood_vessel": "5",
                "crush": "7", "amputation": "8"}
SPECIAL_ICD = {   # wyjątki od schematu
    ("head", "fracture"): ["S02"], ("head", "internal_organ"): ["S06"],
    ("head", "superficial"): ["S00"], ("head", "open_wound"): ["S01"], ("head", "crush"): ["S07"],
    ("head", "amputation"): ["S08"], ("head", "blood_vessel"): ["S09"], ("head", "nerve"): ["S04"],
    ("neck", "fracture"): ["S12"], ("neck", "internal_organ"): ["S11.0", "S11.1"],
    ("chest", "internal_organ"): ["S26", "S27"], ("chest", "fracture"): ["S22"],
    ("abdomen_pelvis", "internal_organ"): ["S36", "S37"], ("abdomen_pelvis", "fracture"): ["S32"],
    ("spine", "fracture"): ["S12", "S22", "S32"], ("spine", "nerve"): ["S14", "S24", "S34"],
    ("spine", "dislocation_sprain"): ["S13", "S23", "S33"],
    ("junctional", "blood_vessel"): ["S15", "S35", "S45", "S75"],
    ("junctional", "open_wound"): ["S11", "S31", "S41", "S71"],
    ("head", "burn"): ["T20"], ("neck", "burn"): ["T20"], ("chest", "burn"): ["T21"],
    ("abdomen_pelvis", "burn"): ["T21"], ("upper_limb", "burn"): ["T22", "T23"],
    ("lower_limb", "burn"): ["T24", "T25"], ("multiple", "burn"): ["T29", "T31"],
    ("head", "cold_injury"): ["T33.0", "T34.0"],
    ("upper_limb", "cold_injury"): ["T33.4", "T33.5", "T34.4", "T34.5"],
    ("lower_limb", "cold_injury"): ["T33.6", "T33.7", "T33.8", "T34.6", "T34.7", "T34.8"],
    ("multiple", "cold_injury"): ["T68", "T69", "T35"],
    ("multiple", "superficial"): ["T00"], ("multiple", "open_wound"): ["T01"], ("multiple", "fracture"): ["T02"],
    ("multiple", "crush"): ["T04"], ("multiple", "amputation"): ["T05"],
}

# Które rodzaje mają sens w której okolicy
ALLOWED = {
    "head": ["superficial", "open_wound", "fracture", "dislocation_sprain", "internal_organ", "blood_vessel", "nerve", "crush", "burn", "cold_injury"],
    "neck": ["superficial", "open_wound", "fracture", "internal_organ", "blood_vessel", "crush", "burn"],
    "chest": ["superficial", "open_wound", "fracture", "internal_organ", "blood_vessel", "crush", "burn"],
    "abdomen_pelvis": ["superficial", "open_wound", "fracture", "internal_organ", "blood_vessel", "crush", "burn"],
    "spine": ["fracture", "dislocation_sprain", "nerve"],
    "junctional": ["open_wound", "blood_vessel"],
    "upper_limb": ["superficial", "open_wound", "fracture", "dislocation_sprain", "nerve", "blood_vessel", "crush", "amputation", "burn", "cold_injury"],
    "lower_limb": ["superficial", "open_wound", "fracture", "dislocation_sprain", "nerve", "blood_vessel", "crush", "amputation", "burn", "cold_injury"],
    "multiple": ["superficial", "open_wound", "fracture", "crush", "burn", "cold_injury"],
}

REGION_NAME = {"head": "głowy", "neck": "szyi", "chest": "klatki piersiowej", "abdomen_pelvis": "brzucha/miednicy",
               "spine": "kręgosłupa", "junctional": "okolicy węzłowej (pachwina/pacha)",
               "upper_limb": "kończyny górnej", "lower_limb": "kończyny dolnej", "multiple": "wielu okolic"}
NATURE_NAME = {"superficial": "Uraz powierzchowny", "open_wound": "Rana", "fracture": "Złamanie",
               "dislocation_sprain": "Zwichnięcie/skręcenie", "nerve": "Uraz nerwu", "blood_vessel": "Krwotok",
               "internal_organ": "Uraz narządów wewnętrznych", "crush": "Zmiażdżenie", "amputation": "Amputacja",
               "burn": "Oparzenie", "cold_injury": "Odmrożenie/wychłodzenie"}

# Domyślny stopień i kompetencja (id z seed.json) — kod może je podnieść na podstawie objawów
DEFAULTS = {
    "superficial": ("lekki", "tccc"), "open_wound": ("umiarkowany", "tccc"), "fracture": ("umiarkowany", "tccc"),
    "dislocation_sprain": ("lekki", "tccc"), "nerve": ("ciężki", "tccc"), "blood_vessel": ("krytyczny", "tccc"),
    "internal_organ": ("ciężki", "triage"), "crush": ("ciężki", "tccc"), "amputation": ("krytyczny", "tccc"),
    "burn": ("umiarkowany", "burn_care"), "cold_injury": ("umiarkowany", "tccc"),
}


# --- Samopomoc (co pacjent zrobi sam w kolejce) i działania specjalisty -------
# self_care_level:  "self"   — pacjent poradzi sobie sam (do self_care_max_severity włącznie),
#                   "bridge" — pacjent / osoba obok robi pierwsze kroki do czasu przejęcia przez personel,
#                   "none"   — tylko nie ruszać się, obserwować, wołać personel.
# Bez leków i dawek — wyłącznie pierwsza pomoc. Do weryfikacji przez osobę z wykształceniem medycznym.
SELF_CARE = {
    "superficial": ("self", "umiarkowany", [
        "Przemyj ranę czystą wodą.", "Załóż czysty opatrunek lub plaster.",
        "Na stłuczenie przyłóż coś zimnego przez materiał, na 10–15 minut."]),
    "open_wound": ("self", "lekki", [
        "Uciskaj ranę czystym opatrunkiem lub materiałem, aż przestanie krwawić.",
        "Nie usuwaj ciał obcych wbitych w ranę.", "Gdy krwawienie ustanie — załóż opatrunek i nie zdejmuj go."]),
    "fracture": ("bridge", None, [
        "Nie ruszaj uszkodzoną częścią ciała i nie próbuj jej prostować.",
        "Ułóż ją w wygodnej pozycji, podeprzyj zwiniętym ubraniem.",
        "Jeśli widać kość — przykryj czystym materiałem, nie dotykaj."]),
    "dislocation_sprain": ("self", "lekki", [
        "Odciąż staw — nie chodź na skręconej nodze.", "Przykładaj coś zimnego przez materiał, 10–15 minut co godzinę.",
        "Trzymaj kończynę uniesioną.", "Nie nastawiaj zwichniętego stawu samodzielnie."]),
    "nerve": ("none", None, [
        "Nie ruszaj się, szczególnie przy bólu pleców lub karku.",
        "Mów personelowi o każdej zmianie czucia lub ruchu."]),
    "blood_vessel": ("bridge", None, [
        "Mocno uciskaj ranę obiema rękami lub kolanem — bez przerwy, aż przejmie personel.",
        "Jeśli masz stazę i umiesz jej użyć — załóż wysoko na kończynie i zapamiętaj godzinę.",
        "Połóż się i wołaj personel."]),
    "internal_organ": ("none", None, [
        "Połóż się w pozycji, w której najłatwiej oddychać, i nie wstawaj.",
        "Nie jedz i nie pij.", "Natychmiast mów o duszności, wymiotach, senności lub narastającym bólu."]),
    "crush": ("none", None, [
        "Nie ruszaj przygniecionej kończyny i nie próbuj jej sam uwolnić.",
        "Wołaj personel — pogorszenie po uwolnieniu wymaga obserwacji."]),
    "amputation": ("bridge", None, [
        "Uciskaj kikut lub załóż stazę wysoko i mocno, zapamiętaj godzinę.",
        "Połóż się i wołaj personel.", "Odciętą część zawiń w czysty, wilgotny materiał."]),
    "burn": ("self", "lekki", [
        "Chłodź oparzenie chłodną (nie lodowatą) bieżącą wodą — nie dłużej, niż potrzeba, uważaj na wychłodzenie.",
        "Zdejmij pierścionki, zegarek, obcisłe ubranie z okolicy oparzenia, jeśli nie są przyklejone.",
        "Nie przekłuwaj pęcherzy, nie smaruj niczym. Przykryj czystym, suchym materiałem."]),
    "cold_injury": ("self", "lekki", [
        "Przejdź do ciepłego, osłoniętego miejsca, zdejmij mokre ubranie.",
        "Ogrzewaj odmrożone miejsce ciepłem ciała (np. dłonie pod pachami).",
        "Nie pocieraj, nie ogrzewaj przy ogniu ani gorącą wodą."]),
}

SPECIALIST_ACTIONS = {
    "superficial": ["Oczyść i opatrz ranę.", "Wyklucz uraz głębszy (czucie, ruchomość, krążenie)."],
    "open_wound": ["Opanuj krwawienie: ucisk bezpośredni, opatrunek uciskowy.",
                   "Oceń głębokość, ciała obce, uszkodzenie struktur pod spodem.", "Zabezpiecz ranę opatrunkiem."],
    "fracture": ["Sprawdź tętno, czucie i ruch poniżej złamania — przed i po unieruchomieniu.",
                 "Unieruchom w pozycji zastanej (szyna), obejmując sąsiednie stawy.",
                 "Złamanie otwarte: opatrunek na ranę, nie wprowadzaj kości."],
    "dislocation_sprain": ["Unieruchom staw, oceń krążenie obwodowe.", "Nie nastawiaj w terenie bez wskazań."],
    "nerve": ["Stabilizacja kręgosłupa przy podejrzeniu urazu rdzenia.",
              "Oceń i zapisz poziom zaburzeń czucia i ruchu.", "Monitoruj oddech (uraz szyjny)."],
    "blood_vessel": ["Staza wysoko i mocno na kończynie, zapisz godzinę; przy krwawieniu mimo stazy — druga powyżej.",
                     "Okolica węzłowa / szyja: tamponada gazą hemostatyczną i ucisk bezpośredni.",
                     "Oceń wstrząs, zapobiegaj hipotermii."],
    "internal_organ": ["Drożność dróg oddechowych i natlenienie, monitoruj AVPU i SpO₂.",
                       "Klatka: opatrunek wentylowy na ranę, obserwuj odmę prężną (odbarczenie — kompetencja chest_decompression).",
                       "Głowa: unieś głowę, unikaj spadku ciśnienia i niedotlenienia, obserwuj źrenice.",
                       "Brzuch: nie odprowadzaj wytrzewionych narządów, wilgotny opatrunek. Priorytet ewakuacji."],
    "crush": ["Przed uwolnieniem rozważ stazę przy długotrwałym ucisku.",
              "Po uwolnieniu monitoruj tętno i stan — ryzyko zespołu zmiażdżenia."],
    "amputation": ["Natychmiast staza wysoko i mocno, zapisz godzinę.",
                   "Opatrunek na kikut, zabezpiecz odciętą część (wilgotno, chłodno, nie zamrażać).",
                   "Oceń wstrząs, zapobiegaj hipotermii, priorytet ewakuacji."],
    "burn": ["Przerwij oparzenie, zdejmij biżuterię i odzież nieprzyklejoną.",
             "Oszacuj powierzchnię oparzenia (reguła dziewiątek), sprawdź drogi oddechowe (osmalenia, chrypka).",
             "Suchy jałowy opatrunek, zapobiegaj hipotermii."],
    "cold_injury": ["Hipotermia: izolacja od podłoża, usuń mokrą odzież, ogrzewanie bierne i czynne tułowia.",
                    "Odmrożenie: nie ogrzewaj, jeśli możliwe ponowne zamarznięcie; nie pocieraj.",
                    "Postępuj delikatnie z wychłodzonym pacjentem."],
}

# --- Opisy specyficzne dla okolicy (najważniejsze komórki) ------------------
OVERRIDES = {
    "head:open_wound": {
        "name_pl": "Rana głowy (krwawiąca głowa)",
        "signs": ["krwawiąca rana skóry głowy — skóra głowy krwawi obficie nawet przy małej ranie", "rozcięcie, rana szarpana czoła, łuku brwiowego, owłosionej skóry"],
        "lay_phrases": ["krwawiąca głowa", "krew z głowy", "krew na twarzy", "rozcięta głowa", "rozbita głowa", "rozcięte czoło", "rana na głowie"],
        "red_flags": ["utrata przytomności, wymioty, splątanie → podejrzewaj uraz mózgu (head:internal_organ)", "wgłobienie kości, widoczna tkanka mózgowa", "wyciek płynu z nosa lub uszu"],
        "related_conditions": ["traumatic_brain_injury"],
        "self_care_actions": ["Uciskaj ranę czystym opatrunkiem — rany głowy krwawią obficie, ale zwykle ustępują po ucisku.",
                              "Siedź, nie kładź się płasko, nie zasypiaj sam bez obserwacji.",
                              "Natychmiast zgłoś wymioty, senność, zaburzenia widzenia lub silny ból głowy."]},
    "head:internal_organ": {
        "name_pl": "Uraz mózgu (wewnątrzczaszkowy)",
        "signs": ["utrata przytomności", "splątanie, powtarzanie pytań", "wymioty", "nierówne źrenice", "senność", "drgawki"],
        "lay_phrases": ["stracił przytomność", "nie pamięta co się stało", "wymiotuje po uderzeniu", "zamroczony", "walnął głową"],
        "red_flags": ["ponowna utrata przytomności", "nierówne źrenice", "drgawki", "narastająca senność"],
        "related_conditions": ["traumatic_brain_injury", "blast_injury"]},
    "head:fracture": {
        "name_pl": "Złamanie kości czaszki / twarzy",
        "signs": ["wgłobienie lub nierówność kości czaszki", "krwiaki wokół oczu (oczy szopa) lub za uchem", "wyciek płynu z nosa lub ucha", "zniekształcenie twarzy, szczęki"],
        "lay_phrases": ["wgnieciona głowa", "krzywa szczęka", "złamany nos", "siniaki wokół oczu"],
        "red_flags": ["wyciek płynu z nosa/uszu", "zaburzenia przytomności", "krwawienie do dróg oddechowych"],
        "related_conditions": ["traumatic_brain_injury"]},
    "neck:blood_vessel": {
        "name_pl": "Krwotok z szyi",
        "signs": ["obfite krwawienie z rany szyi", "szybko narastający krwiak szyi"],
        "lay_phrases": ["krew z szyi", "rana na szyi tryska", "podcięta szyja"],
        "red_flags": ["staza niemożliwa — bezpośredni ucisk i tamponada", "narastający obrzęk utrudniający oddychanie"],
        "related_conditions": ["hemorrhagic_shock"]},
    "chest:open_wound": {
        "self_care_level": "bridge",
        "self_care_actions": ["Zakryj ranę dłonią lub czymś szczelnym (folia, opakowanie).",
                              "Usiądź pochylony w stronę zranienia, jeśli łatwiej Ci oddychać.",
                              "Natychmiast wołaj personel przy narastającej duszności."],
        "name_pl": "Rana penetrująca klatki piersiowej",
        "signs": ["rana klatki piersiowej, czasem z zasysaniem powietrza lub pienistą krwią", "duszność"],
        "lay_phrases": ["rana w klatce", "dziura w klatce", "przestrzelona klatka", "świszczy z rany"],
        "red_flags": ["narastająca duszność → odma prężna", "spadek SpO₂", "objawy wstrząsu"],
        "related_conditions": ["tension_pneumothorax", "hemorrhagic_shock"]},
    "chest:internal_organ": {
        "name_pl": "Uraz narządów klatki piersiowej (odma, krwiak opłucnej)",
        "signs": ["narastająca duszność", "asymetryczne ruchy klatki", "ból przy oddychaniu", "spadek SpO₂", "kaszel z krwią"],
        "lay_phrases": ["nie może złapać powietrza", "jedna strona klatki się nie rusza", "dusi się po uderzeniu w klatkę"],
        "red_flags": ["narastająca duszność", "sinica", "objawy wstrząsu"],
        "related_conditions": ["tension_pneumothorax", "blast_injury"]},
    "chest:fracture": {
        "name_pl": "Złamanie żeber / mostka",
        "signs": ["ból klatki nasilający się przy wdechu i kaszlu", "płytki oddech", "trzeszczenie przy dotyku", "paradoksalny ruch fragmentu klatki (cepowata klatka)"],
        "lay_phrases": ["połamane żebra", "boli przy oddychaniu", "uderzył klatką o kierownicę"],
        "red_flags": ["cepowata klatka", "narastająca duszność", "spadek SpO₂"],
        "related_conditions": ["tension_pneumothorax"]},
    "abdomen_pelvis:internal_organ": {
        "name_pl": "Uraz narządów jamy brzusznej (krwawienie wewnętrzne)",
        "signs": ["twardy, bolesny brzuch", "narastający obwód brzucha", "objawy wstrząsu bez widocznego krwawienia", "otarcia od pasa bezpieczeństwa"],
        "lay_phrases": ["twardy brzuch", "boli brzuch po uderzeniu", "blady bez krwi", "ślad od pasa"],
        "red_flags": ["objawy wstrząsu", "wytrzewienie (narządy na zewnątrz)"],
        "related_conditions": ["hemorrhagic_shock", "blast_injury"]},
    "abdomen_pelvis:fracture": {
        "name_pl": "Złamanie miednicy",
        "signs": ["ból miednicy, bioder, krocza", "niestabilność miednicy", "skrócenie lub rotacja kończyny dolnej", "krwiak krocza"],
        "lay_phrases": ["miednica", "nie może ruszyć nogami po upadku", "boli w kroczu", "przejechany"],
        "red_flags": ["objawy wstrząsu — miednica może ukryć duże krwawienie"],
        "related_conditions": ["hemorrhagic_shock"]},
    "spine:nerve": {
        "name_pl": "Uraz rdzenia kręgowego",
        "signs": ["brak czucia lub ruchu poniżej poziomu urazu", "mrowienie kończyn", "niedowład obu nóg lub czterech kończyn"],
        "lay_phrases": ["nie czuje nóg", "nie rusza nogami", "sparaliżowany", "spadł na plecy"],
        "red_flags": ["zaburzenia oddychania przy urazie szyjnym", "niskie ciśnienie z wolnym tętnem"],
        "related_conditions": []},
    "spine:fracture": {
        "name_pl": "Złamanie kręgosłupa",
        "signs": ["ból karku lub pleców po urazie", "bolesność przy ucisku na kręgosłup", "mechanizm: upadek z wysokości, wypadek pojazdu"],
        "lay_phrases": ["boli kręgosłup", "spadł z wysokości", "boli kark", "uderzył plecami"],
        "red_flags": ["zaburzenia czucia lub ruchu"],
        "related_conditions": []},
    "junctional:blood_vessel": {
        "name_pl": "Krwotok z okolicy węzłowej (pachwina, pacha)",
        "signs": ["masywne krwawienie z pachwiny lub pachy", "kałuża krwi", "nie da się założyć stazy na kończynę"],
        "lay_phrases": ["krew z pachwiny", "tryska z pachy", "rana w pachwinie"],
        "red_flags": ["tamponada gazą hemostatyczną + ucisk", "objawy wstrząsu"],
        "related_conditions": ["hemorrhagic_shock"]},
    "lower_limb:blood_vessel": {
        "name_pl": "Krwotok z kończyny dolnej",
        "signs": ["krew tryska lub wypływa strumieniem z rany uda/podudzia", "kałuża krwi", "opatrunek przesiąka w sekundy"],
        "lay_phrases": ["tryska krew z nogi", "noga krwawi bardzo", "kałuża krwi pod nogą", "przestrzelone udo"],
        "red_flags": ["staza wysoko na kończynie, zapisz godzinę", "krwawienie mimo stazy → druga staza", "objawy wstrząsu"],
        "related_conditions": ["hemorrhagic_shock"]},
    "upper_limb:blood_vessel": {
        "name_pl": "Krwotok z kończyny górnej",
        "signs": ["krew tryska z rany ramienia/przedramienia", "opatrunek szybko przesiąka"],
        "lay_phrases": ["tryska krew z ręki", "ręka bardzo krwawi", "przecięta tętnica w ręce"],
        "red_flags": ["staza wysoko na kończynie, zapisz godzinę", "objawy wstrząsu"],
        "related_conditions": ["hemorrhagic_shock"]},
    "lower_limb:amputation": {
        "name_pl": "Amputacja urazowa kończyny dolnej",
        "signs": ["brak stopy, podudzia lub uda", "kończyna trzyma się na tkankach", "zwykle masywny krwotok"],
        "lay_phrases": ["urwana noga", "nie ma stopy", "mina", "urwało nogę"],
        "red_flags": ["natychmiastowa staza", "objawy wstrząsu"],
        "related_conditions": ["hemorrhagic_shock", "blast_injury"]},
    "upper_limb:amputation": {
        "name_pl": "Amputacja urazowa kończyny górnej",
        "signs": ["brak dłoni, palców, części ręki", "zwykle masywny krwotok"],
        "lay_phrases": ["urwana ręka", "nie ma dłoni", "odcięte palce"],
        "red_flags": ["natychmiastowa staza", "objawy wstrząsu"],
        "related_conditions": ["hemorrhagic_shock"]},
    "lower_limb:fracture": {
        "name_pl": "Złamanie kończyny dolnej",
        "signs": ["zniekształcenie uda, podudzia lub kostki", "nie może stanąć", "obrzęk", "skrócenie kończyny (udo)"],
        "lay_phrases": ["złamana noga", "noga wygięta", "kość wystaje z nogi", "nie może stanąć"],
        "red_flags": ["brak tętna poniżej złamania", "złamanie otwarte", "złamanie uda — duża utrata krwi"],
        "related_conditions": ["hemorrhagic_shock"]},
    "upper_limb:fracture": {
        "name_pl": "Złamanie kończyny górnej",
        "signs": ["zniekształcenie ramienia, przedramienia lub nadgarstka", "trzyma rękę drugą ręką", "obrzęk"],
        "lay_phrases": ["złamana ręka", "ręka krzywo", "kość wystaje z ręki"],
        "red_flags": ["brak tętna lub czucia w dłoni", "złamanie otwarte"],
        "related_conditions": []},
}


@lru_cache
def _tax() -> dict:
    return json.loads((DATA_DIR / "injury_taxonomy.json").read_text(encoding="utf-8"))


def icd_categories(region: str, nature: str) -> list[str]:
    if (region, nature) in SPECIAL_ICD:
        return SPECIAL_ICD[(region, nature)]
    digit = NATURE_DIGIT.get(nature)
    if digit is None:
        return []
    return [b + digit for b in REGION_BLOCKS.get(region, [])]


def build_cells() -> list[dict]:
    tax = _tax()
    natures = {n["id"]: n for n in tax["natures"]}
    cells = []
    for region, nature_ids in ALLOWED.items():
        for nature in nature_ids:
            n = natures[nature]
            key = f"{region}:{nature}"
            sev, comp = DEFAULTS[nature]
            o = OVERRIDES.get(key, {})
            cells.append({
                "id": key,
                "region": region,
                "nature": nature,
                "name_pl": o.get("name_pl", f"{NATURE_NAME[nature]} {REGION_NAME[region]}"),
                "signs": o.get("signs", []) + [s for s in n["recognize_by"] if s not in o.get("signs", [])],
                "lay_phrases": o.get("lay_phrases", []),
                "icd10_categories": icd_categories(region, nature),
                "default_severity": sev,
                "required_competency": comp,
                "red_flags": o.get("red_flags", []),
                "related_conditions": o.get("related_conditions", []),
                "self_care_level": o.get("self_care_level", SELF_CARE[nature][0]),
                "self_care_max_severity": o.get("self_care_max_severity", SELF_CARE[nature][1]),
                "self_care_actions": o.get("self_care_actions", SELF_CARE[nature][2]),
                "specialist_actions": o.get("specialist_actions", SPECIALIST_ACTIONS[nature]),
                "specific": bool(o),
            })
    return cells


@lru_cache
def load_cells() -> dict[str, dict]:
    data = json.loads(CELLS_PATH.read_text(encoding="utf-8")) if CELLS_PATH.exists() else build_cells()
    return {c["id"]: c for c in data}


# InjuryType (medic/constants.py — słownik zespołu) → rodzaj w macierzy + domyślna okolica.
# Dzięki temu LLM wybiera prosty typ ze słownika zespołu, a kod przypina go do komórki macierzy i ICD-10.
INJURY_TYPE_TO_CELL: dict[str, tuple[str | None, str | None]] = {
    "amputation":        ("amputation", None),
    "gunshot_wound":     ("open_wound", None),
    "penetrating_wound": ("open_wound", None),
    "bleeding_wound":    ("open_wound", None),      # przy severe_bleeding → blood_vessel (card.py)
    "open_fracture":     ("fracture", None),
    "closed_fracture":   ("fracture", None),
    "burn":              ("burn", None),
    "head_injury":       ("internal_organ", "head"),
    "chest_injury":      ("internal_organ", "chest"),
    "abdominal_injury":  ("internal_organ", "abdomen_pelvis"),
    "minor_wound":       ("superficial", None),
    "sprain":            ("dislocation_sprain", None),
    "other":             (None, None),
}


def nature_for_type(injury_type: str, region: str | None = None,
                    severe_bleeding: bool = False) -> tuple[str | None, str | None]:
    """InjuryType (+ okolica) → (nature, region) w macierzy."""
    nature, default_region = INJURY_TYPE_TO_CELL.get(injury_type, (None, None))
    region = region or default_region
    if severe_bleeding and injury_type in ("bleeding_wound", "gunshot_wound", "penetrating_wound"):
        nature = "blood_vessel"
    if region == "head" and injury_type in ("head_injury",):
        nature = "internal_organ"
    return nature, region


SEVERITY_RANK = {"lekki": 1, "umiarkowany": 2, "ciężki": 3, "krytyczny": 4}


def self_care_for(cell: dict, severity: str | None) -> str:
    """Poziom samopomocy dla obrażenia o danym stopniu: 'self' / 'bridge' / 'none'."""
    level, max_sev = cell.get("self_care_level"), cell.get("self_care_max_severity")
    if level == "self":
        sev = severity or cell.get("default_severity")
        if max_sev and SEVERITY_RANK.get(sev, 4) > SEVERITY_RANK[max_sev]:
            return "bridge"
    return level or "none"


def get_cell(region: str | None, nature: str | None) -> dict | None:
    """Komórka macierzy dla pary okolica/rodzaj. Brak okolicy → komórka 'multiple'."""
    if not nature:
        return None
    cells = load_cells()
    return cells.get(f"{region}:{nature}") or cells.get(f"multiple:{nature}")


# Kategorie, które pasują do kilku komórek — rozstrzygnięcie ręczne
ICD_PREFERENCE = {
    "S12": ("spine", "fracture"), "S13": ("spine", "dislocation_sprain"), "S14": ("spine", "nerve"),
    "S22": ("chest", "fracture"), "S23": ("spine", "dislocation_sprain"), "S24": ("spine", "nerve"),
    "S32": ("abdomen_pelvis", "fracture"), "S33": ("spine", "dislocation_sprain"), "S34": ("spine", "nerve"),
    "S11": ("neck", "open_wound"), "S31": ("abdomen_pelvis", "open_wound"),
    "S41": ("upper_limb", "open_wound"), "S71": ("lower_limb", "open_wound"),
    "S15": ("neck", "blood_vessel"), "S35": ("abdomen_pelvis", "blood_vessel"),
    "S45": ("upper_limb", "blood_vessel"), "S75": ("lower_limb", "blood_vessel"),
    "T20": ("head", "burn"),
    # urazy mięśni i ścięgien kończyn (4. znak 6) — w praktyce jak naderwanie/skręcenie
    "S46": ("upper_limb", "dislocation_sprain"), "S56": ("upper_limb", "dislocation_sprain"),
    "S66": ("upper_limb", "dislocation_sprain"), "S76": ("lower_limb", "dislocation_sprain"),
    "S86": ("lower_limb", "dislocation_sprain"), "S96": ("lower_limb", "dislocation_sprain"),
    # oko i oczodół — najbliżej rany głowy (czerwone flagi w komórce)
    "S05": ("head", "open_wound"),
}


@lru_cache
def _icd_index() -> dict[str, tuple[str, str]]:
    idx: dict[str, tuple[str, str]] = {}
    for c in build_cells():
        if c["region"] in ("junctional", "multiple"):
            continue
        for code in c["icd10_categories"]:
            idx.setdefault(code, (c["region"], c["nature"]))
    for c in build_cells():                      # multiple — tylko jeśli kod nigdzie indziej
        if c["region"] == "multiple":
            for code in c["icd10_categories"]:
                idx.setdefault(code, (c["region"], c["nature"]))
    idx.update(ICD_PREFERENCE)
    return idx


def classify_icd(code: str) -> tuple[str | None, str | None]:
    """Kod ICD-10 (np. 'S72', 'S72.0', 'T33.5') → (region, nature) komórki macierzy."""
    idx = _icd_index()
    for key in (code[:5], code[:3]):
        if key in idx:
            return idx[key]
    if code[:1] == "T" and code[1:3].isdigit() and 20 <= int(code[1:3]) <= 32:
        return ("multiple", "burn")
    if code[:3] in ("T33", "T34", "T35", "T68", "T69"):
        return ("multiple", "cold_injury")
    return (None, None)


if __name__ == "__main__":
    cells = build_cells()
    CELLS_PATH.write_text(json.dumps(cells, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Zapisano {CELLS_PATH.name}: {len(cells)} komórek "
          f"({sum(c['specific'] for c in cells)} z opisem specyficznym dla okolicy)")
    for c in cells[:: max(1, len(cells) // 6)]:
        print(f"  {c['id']:28} {c['icd10_categories']}  {c['name_pl']}")
