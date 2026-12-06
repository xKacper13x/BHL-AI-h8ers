"""
Narzędzie release_staff - zwolnienie personelu od pacjenta ("lek. Anna Kwiatkowska skończyła z P-0009").

Agent wywołuje je, gdy operator zgłasza koniec opieki nad pacjentem. Jak inne zmiany w bazie
to najpierw PROPOZYCJA (pending_approval) - zapis robi apply_release() po zgodzie operatora
(medic/tools/approvals.py, ACP session/request_permission).

Wynik opieki (outcome):
  treated   - pacjent zaopatrzony, zostaje w szpitalu bez stałego opiekuna (nie wraca do kolejki
              przydziału, dopóki nie przyjdzie nowa ocena przez register_patient),
  evacuated - przekazany do ewakuacji / transportu,
  deceased  - zgon.
Po zwolnieniu agent dostaje propozycję, komu przydzielić zwolnioną osobę z kolejki oczekujących.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from medic.db import db as _db

NAME = "release_staff"
OUTCOME_STATUS = {"treated": "waiting", "evacuated": "evacuated", "deceased": "deceased"}
OUTCOME_PL = {"treated": "zaopatrzony, zostaje bez stałego opiekuna", "evacuated": "przekazany do ewakuacji",
              "deceased": "zgon"}


class ReleaseStaffArgs(BaseModel):
    """Zwolnij osobę z personelu od pacjenta, gdy skończyła się nim zajmować (np. "lekarz Anna
    Kwiatkowska skończyła z pacjentem P-0009", "Nowak ewakuowany, ratownik wolny"). Zwalnia miejsce
    w obciążeniu i proponuje kolejnego pacjenta z kolejki. Wymaga zatwierdzenia przez operatora."""
    patient: str = Field(..., description="Pacjent: imię i nazwisko, samo nazwisko albo ID (np. P-0009)")
    staff: Optional[str] = Field(None, description="Kto skończył: imię, nazwisko albo ID (S01); null = obecny opiekun pacjenta")
    outcome: Literal["treated", "evacuated", "deceased"] = Field(
        "treated", description="treated = zaopatrzony, zostaje; evacuated = ewakuowany; deceased = zgon")


ARGS = ReleaseStaffArgs


def _find_staff(con, query: str):
    q = query.strip().lower()
    staff = _db.list_staff(con)
    exact = [s for s in staff if s.id.lower() == q]
    if exact:
        return exact[0], []
    words = [w for w in q.replace(".", " ").split() if len(w) > 2 and w not in {"lek", "lekarz", "lekarka", "dr", "ratownik"}]
    hits = [s for s in staff if words and all(w[: max(4, len(w) - 2)] in s.name.lower() for w in words)]
    return (hits[0], []) if len(hits) == 1 else (None, hits)


def run(args: ReleaseStaffArgs, con) -> dict:
    p, cands = _db.resolve_patient(con, args.patient)
    if p is None:
        if cands:
            return {"ok": False, "error": "Pasuje kilku pacjentów: "
                    + ", ".join(_db.patient_display(c) for c in cands) + ". O którego chodzi?"}
        return {"ok": False, "error": f"Nie ma w rejestrze pacjenta pasującego do '{args.patient}'."}

    proposed = ((p.proposal or {}).get("specialist") or {})
    holder_id = p.assigned_staff_id or (proposed.get("staff_id") if proposed.get("action") == "assign" else None)

    if args.staff:
        s, many = _find_staff(con, args.staff)
        if s is None:
            if many:
                return {"ok": False, "error": "Pasuje kilka osób z personelu: "
                        + ", ".join(f"{x.name} ({x.id})" for x in many) + ". O kogo chodzi?"}
            return {"ok": False, "error": f"Nie ma w personelu osoby pasującej do '{args.staff}'."}
    else:
        if not holder_id:
            return {"ok": False, "error": f"{_db.patient_display(p)} nie ma przypisanego opiekuna. Kogo zwolnić?"}
        s = next(x for x in _db.list_staff(con) if x.id == holder_id)

    if holder_id and holder_id != s.id:
        cur = next((x.name for x in _db.list_staff(con) if x.id == holder_id), holder_id)
        return {"ok": False, "error": f"{_db.patient_display(p)} ma opiekuna {cur}, a nie {s.name}. Sprawdź, kogo zwolnić."}
    if not holder_id:
        return {"ok": False, "error": f"{s.name} nie zajmuje się pacjentem {_db.patient_display(p)} (brak przydziału)."}

    plan = {"patient_id": p.id, "patient": _db.patient_display(p), "staff_id": s.id, "staff": s.name,
            "outcome": args.outcome, "new_status": OUTCOME_STATUS[args.outcome],
            "was_assigned": bool(p.assigned_staff_id)}
    return {"ok": True, "pending_approval": True, "release": plan,
            "text": (f"Propozycja: zwolnić {s.name} od pacjenta {plan['patient']} "
                     f"({OUTCOME_PL[args.outcome]}). Wymaga zatwierdzenia przez operatora.")}


def apply_release(plan: dict, con, actor: str = "operator") -> dict:
    """Zapis po zgodzie operatora: zwalnia obciążenie personelu, zamyka opiekę i proponuje kolejnego pacjenta."""
    now = datetime.now().isoformat(timespec="seconds")
    from medic.logic import care_time
    start = care_time.assignment_start(con, plan["patient_id"], plan["staff_id"])
    patient = _db.get_patient(con, plan["patient_id"])
    expected = care_time.estimate(patient, con)["minutes"] if patient else None
    with con:
        if plan.get("was_assigned"):
            con.execute("UPDATE staff SET current_load = MAX(current_load - 1, 0), "
                        "updated_at = datetime('now','localtime') WHERE id = ?", (plan["staff_id"],))
        row = con.execute("SELECT proposal FROM patients WHERE id = ?", (plan["patient_id"],)).fetchone()
        import json
        prop = json.loads(row["proposal"]) if row and row["proposal"] else {}
        prop.pop("specialist", None)
        con.execute("UPDATE patients SET assigned_staff_id = NULL, status = ?, treated_at = ?, proposal = ?, "
                    "updated_at = datetime('now','localtime') WHERE id = ?",
                    (plan["new_status"], now, json.dumps(prop, ensure_ascii=False) if prop else None,
                     plan["patient_id"]))
        _db.audit(con, actor, "patient.release", {"patient": plan["patient_id"], "staff": plan["staff_id"],
                                                  "outcome": plan["outcome"]})
    # zwolnione miejsce -> propozycja dla kolejnego oczekującego (tylko propozycja)
    from medic.tools import specialists
    nxt = specialists.handle({}, con=con)
    mine = [a for a in nxt.get("assignments", []) if a.get("staff_id") == plan["staff_id"]]
    text = f"Zwolniono {plan['staff']} od pacjenta {plan['patient']} ({OUTCOME_PL[plan['outcome']]})."
    if start:
        took = int((datetime.now() - start).total_seconds() / 60)
        text += f" Opieka trwała {took} min" + (f" (przewidywano ~{expected} min)." if expected else ".")
    if mine:
        a = mine[0]
        text += f" Następny w kolejce dla tej osoby: {a.get('label') or a['patient_id']} ({a['triage_color']}) — propozycja do zatwierdzenia."
    elif nxt.get("waiting"):
        text += " W kolejce czekają pacjenci, ale wymagają innych kompetencji."
    else:
        text += " Kolejka pusta: osoba jest wolna."
    return {"ok": True, "dry_run": False, "applied": True, "release": plan, "text": text,
            "next_assignment": mine[0] if mine else None}
