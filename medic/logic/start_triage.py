"""Przestarzałe: zespół używa SALT (medic/constants.py: TRIAGE_ALGORITHM = "SALT").
Logika jest w medic/logic/salt_triage.py — ten plik zostaje tylko po to, żeby stare importy
nie wybuchały. Można go usunąć."""
from medic.logic.salt_triage import salt_triage as start_triage  # noqa: F401
