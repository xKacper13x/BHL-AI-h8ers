"""Wspólne stałe
"""


from enum import Enum


class TriageColor(str, Enum):
    """Kategorie triażu SALT"""

    RED = "RED"        # natychmiastowy (immediate)
    YELLOW = "YELLOW"  # opóźniony (delayed)
    GREEN = "GREEN"    # minimalny (minimal)
    BLACK = "BLACK"    # zmarły (dead)


# Kolejność przy sortowaniu kolejki (mniejsza liczba = obsłużyć wcześniej).
TRIAGE_ORDER: dict[TriageColor, int] = {
    TriageColor.RED: 0,
    TriageColor.YELLOW: 1,
    TriageColor.GREEN: 2,
    TriageColor.BLACK: 3,
}


class InjuryType(str, Enum):
    """Słownik typów obrażeń"""

    AMPUTATION = "amputation"                # amputacja urazowa
    GUNSHOT_WOUND = "gunshot_wound"          # rana postrzałowa
    PENETRATING_WOUND = "penetrating_wound"  # rana kłuta / odłamkowa
    BLEEDING_WOUND = "bleeding_wound"        # rana krwawiąca (bez penetracji)
    OPEN_FRACTURE = "open_fracture"          # złamanie otwarte
    CLOSED_FRACTURE = "closed_fracture"      # złamanie zamknięte
    BURN = "burn"                            # oparzenie
    HEAD_INJURY = "head_injury"              # uraz głowy
    CHEST_INJURY = "chest_injury"            # uraz klatki piersiowej
    ABDOMINAL_INJURY = "abdominal_injury"    # uraz brzucha
    MINOR_WOUND = "minor_wound"              # otarcie, małe skaleczenie
    SPRAIN = "sprain"                        # skręcenie, stłuczenie
    OTHER = "other"


# Polskie nazwy typów obrażeń do tekstu dla operatora (wartości enuma zostają jako identyfikatory w kodzie i bazie)
INJURY_TYPE_PL = {
    "amputation": "amputacja urazowa",
    "gunshot_wound": "rana postrzałowa",
    "penetrating_wound": "rana kłuta / odłamkowa",
    "bleeding_wound": "rana krwawiąca",
    "open_fracture": "złamanie otwarte",
    "closed_fracture": "złamanie zamknięte",
    "burn": "oparzenie",
    "head_injury": "uraz głowy",
    "chest_injury": "uraz klatki piersiowej",
    "abdominal_injury": "uraz brzucha",
    "minor_wound": "drobna rana (otarcie, skaleczenie)",
    "sprain": "stłuczenie / skręcenie",
    "other": "inne",
}


# Obrażenia, które NIGDY nie są małe - ranny z takim urazem nie może dostać
# zielonego, nawet jeśli LLM uzna inaczej. Siatka bezpieczeństwa w kodzie.
# Oparzenia celowo pominięte: małe oparzenie bywa drobne, ocenia minor_injuries_only.
SERIOUS_INJURIES: frozenset[InjuryType] = frozenset(
    {
        InjuryType.AMPUTATION,
        InjuryType.GUNSHOT_WOUND,
        InjuryType.PENETRATING_WOUND,
        InjuryType.OPEN_FRACTURE,
        InjuryType.CLOSED_FRACTURE,
        InjuryType.HEAD_INJURY,
        InjuryType.CHEST_INJURY,
        InjuryType.ABDOMINAL_INJURY,
    }
)


class PatientStatus(str, Enum):
    WAITING = "waiting"        # oczekuje
    ASSIGNED = "assigned"      # przypisany do personelu
    EVACUATED = "evacuated"    # ewakuowany
    DECEASED = "deceased"      # zmarły


TRIAGE_ALGORITHM = "SALT"
