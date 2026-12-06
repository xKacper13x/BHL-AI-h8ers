"""
Kody QR z profilem pacjenta:
  - dla SPECJALISTY (po przydziale): profil + działania dla tej roli + czerwone flagi,
  - dla PACJENTA w kolejce: co robić samemu + kiedy natychmiast wołać personel.

Jak to działa: cała treść jest zapisana W SAMYM KODZIE (zwykły tekst, nie link). Telefon dekoduje
go aparatem lokalnie — bez Internetu, bez serwera, bez aplikacji. Operator pokazuje kod na ekranie
albo drukuje i przykleja do karty pacjenta; specjalista skanuje i czyta instrukcje.
Tekst jest skracany do ~1200 znaków, żeby kod dało się zeskanować z ekranu.
Kod zawiera znacznik ECI UTF-8, więc polskie znaki odczytują się poprawnie także w starszych czytnikach.

Z linii poleceń (pacjent po nazwisku albo ID):
    python -m medic.logic.qr_card Kowalski            # PNG w data/qr/ + treść na ekranie
    python -m medic.logic.qr_card "Jan Kowalski" --terminal

W kodzie:
    from medic.logic.qr_card import specialist_text, patient_text, save_qr
    path = save_qr(specialist_text(patient, staff, con), f"{patient.id}_dla_{staff.id}")

PNG wymaga biblioteki:  pip install segno   (czysty Python; bez niej save_qr zwraca None, tekst nadal działa)
"""
from __future__ import annotations

from pathlib import Path

from medic.logic import taxonomy
from medic.logic.injury_cells import SEVERITY_RANK, get_cell
from medic.logic.self_care import self_care_plan

QR_DIR = Path(__file__).resolve().parents[2] / "data" / "qr"
MAX_CHARS = 1200
AVPU_PL = {"A": "przytomny", "V": "reaguje na głos", "P": "reaguje na ból", "U": "nie reaguje"}


def _icd_label(con, codes: list[str]) -> str:
    if not codes:
        return ""
    if con is None:
        return " [" + ", ".join(codes[:3]) + "]"
    from medic.db.db import icd_name_pl
    parts = [f"{c} {icd_name_pl(con, c) or ''}".strip() for c in codes[:2]]
    return " [" + "; ".join(parts) + "]"


def _profile(patient, con) -> list[str]:
    p = patient
    lines = [f"{(p.name or 'PACJENT NN').upper()} ({p.id}) | {p.triage_color or 'NIEOCENIONY'} | ewak.: {p.evac_priority or '-'}"]
    who = ", ".join(x for x in [p.label, f"wiek ~{p.age}" if p.age else None] if x)
    if who:
        lines.append(who)
    if p.mechanism:
        lines.append(f"Mechanizm: {p.mechanism}")
    if p.location:
        lines.append(f"Miejsce: {p.location}")
    for inj in p.injuries:
        cell = get_cell(inj.region, inj.nature)
        name = cell["name_pl"] if cell else inj.type
        lines.append(f"- {name} ({inj.severity or '?'}){_icd_label(con, inj.icd10)}")
    for cid in p.conditions:
        c = taxonomy.get_condition(cid)
        lines.append(f"- STAN: {c['name_pl'] if c else cid}")
    vit = []
    if p.mental_status:
        vit.append(f"AVPU {p.mental_status} ({AVPU_PL[p.mental_status]})")
    if p.resp_rate is not None:
        vit.append(f"oddech {p.resp_rate}/min")
    if p.perfusion:
        vit.append("tętno obw. " + ("jest" if p.perfusion == "ok" else "BRAK"))
    if vit:
        lines.append("Parametry: " + ", ".join(vit))
    if p.tourniquet_time:
        lines.append(f"STAZA założona: {p.tourniquet_time}")
    if p.treatment_given:
        lines.append("Udzielono: " + "; ".join(t.action for t in p.treatment_given))
    return lines


def _fit(lines: list[str]) -> str:
    text = "\n".join(lines)
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS - 1] + "…"


def specialist_text(patient, staff=None, con=None, role_name: str | None = None) -> str:
    """Profil pacjenta + działania + czerwone flagi dla personelu (staff=None → bez przydziału)."""
    lines = _profile(patient, con)
    if staff is not None:
        lines.append(f"PRZYDZIAŁ: {staff.name}" + (f" ({role_name})" if role_name else ""))
    else:
        lines.append("PRZYDZIAŁ: jeszcze brak" + (f" — potrzebna kompetencja: {patient.required_role}"
                                                  if patient.required_role else ""))
    if patient.triage_reason:
        lines.append(f"Triaż: {patient.triage_reason[:160]}")
    # działania z najcięższych obrażeń
    cells = [(get_cell(i.region, i.nature), i.severity) for i in patient.injuries]
    cells = sorted([c for c in cells if c[0]], key=lambda c: -SEVERITY_RANK.get(c[1] or "", 0))
    actions, flags = [], []
    for cell, _ in cells:
        actions += cell.get("specialist_actions", [])
        flags += cell.get("red_flags", [])
    for cid in patient.conditions:
        c = taxonomy.get_condition(cid)
        if c:
            flags += c.get("red_flags", [])
    if actions:
        lines.append("DZIAŁANIA:")
        lines += [f"{n}. {a}" for n, a in enumerate(dict.fromkeys(actions), 1)][:5]
    if flags:
        lines.append("CZERWONE FLAGI:")
        lines += [f"! {f}" for f in list(dict.fromkeys(flags))[:4]]
    return _fit(lines)


def patient_text(patient, plan: dict | None = None) -> str:
    """Instrukcja dla pacjenta czekającego w kolejce."""
    plan = plan or self_care_plan(patient)
    lines = [f"{patient.name or 'Pacjent'} ({patient.id}) | {patient.triage_color or 'NIEOCENIONY'} | czekasz na personel",
             f"Teraz: {plan['level_pl']}."]
    if plan["actions"] and plan["level"] != "none":
        lines.append("CO ROBIĆ:")
        lines += [f"{n}. {a}" for n, a in enumerate(plan["actions"], 1)][:6]
    elif plan["actions"]:
        lines += [f"- {a}" for a in plan["actions"][:4]]
    lines.append("NATYCHMIAST WOŁAJ PERSONEL, JEŚLI:")
    lines += [f"! {f}" for f in plan["red_flags"][:5]]
    lines.append("Instrukcje pierwszej pomocy — nie zastępują oceny personelu.")
    return _fit(lines)


def _make(text: str):
    import segno
    # ECI = znacznik "UTF-8" w kodzie; poziom korekcji M (kod czytelny mimo zagięć/odblasków)
    return segno.make(text, encoding="utf-8", eci=True, error="m", micro=False)


def file_stem(patient) -> str:
    """Nazwa pliku z imieniem: 'P-0003_Jan_Kowalski' (bez polskich znaków i spacji)."""
    import re
    import unicodedata
    n = (patient.name or "").replace("ł", "l").replace("Ł", "L")
    n = "".join(c for c in unicodedata.normalize("NFKD", n) if not unicodedata.combining(c))
    n = re.sub(r"[^A-Za-z0-9]+", "_", n).strip("_")
    return f"{patient.id}_{n}" if n else patient.id


def save_qr(text: str, name: str) -> Path | None:
    """Zapisuje kod QR jako PNG w data/qr/<name>.png. Zwraca ścieżkę albo None (brak biblioteki segno)."""
    try:
        qr = _make(text)
    except ImportError:
        return None
    QR_DIR.mkdir(parents=True, exist_ok=True)
    path = QR_DIR / f"{name}.png"
    qr.save(path, scale=6, border=3)
    return path


def print_qr(text: str) -> None:
    """Kod QR narysowany w terminalu — szybki podgląd bez plików."""
    _make(text).terminal(compact=True)


def qr_for_patient(con, patient_id: str, audience: str = "auto") -> tuple[str, Path | None]:
    """Kod dla pacjenta z bazy, zawsze z aktualnego stanu karty.
    audience: "specialist" — dla personelu, "patient" — instrukcja dla czekającego,
              "auto" — dla specjalisty, jeśli pacjent ma przydział lub propozycję przydziału,
                       w przeciwnym razie dla pacjenta."""
    from medic.db.db import get_patient, list_staff
    p = get_patient(con, patient_id)
    if p is None:
        raise ValueError(f"Nie ma pacjenta {patient_id}")
    prop = p.proposal if isinstance(p.proposal, dict) else {}
    staff_id = p.assigned_staff_id or prop.get("staff_id") or (prop.get("specialist") or {}).get("staff_id")
    if audience == "auto":
        audience = "specialist" if staff_id else "patient"
    if audience == "specialist":
        staff = next((s for s in list_staff(con) if s.id == staff_id), None) if staff_id else None
        role = (con.execute("SELECT name_pl FROM roles WHERE id = ?", (staff.role_id,)).fetchone()
                if staff else None)
        text = specialist_text(p, staff, con, role[0] if role else None)
        name = f"{file_stem(p)}_dla_{staff.id}" if staff else f"{file_stem(p)}_personel"
    else:
        text = patient_text(p)
        name = f"{file_stem(p)}_pacjent"
    return text, save_qr(text, name)


if __name__ == "__main__":
    import argparse
    from medic.db.db import connect
    ap = argparse.ArgumentParser(description="Kod QR z profilem pacjenta i instrukcjami")
    ap.add_argument("pacjent", help="imię i nazwisko, samo nazwisko albo ID")
    ap.add_argument("--dla", choices=["auto", "specialist", "patient"], default="auto",
                    help="dla kogo: specjalista / pacjent / auto (domyślnie)")
    ap.add_argument("--terminal", action="store_true", help="narysuj kod w terminalu")
    a = ap.parse_args()
    from medic.db.db import patient_display, resolve_patient
    con = connect()
    p, cands = resolve_patient(con, a.pacjent)
    if p is None:
        raise SystemExit("Nie znaleziono pacjenta." if not cands else
                         "Kilku pasujących — doprecyzuj:\n" + "\n".join(f"  {patient_display(c)}" for c in cands))
    text, png = qr_for_patient(con, p.id, a.dla)
    print(text)
    print(f"\n{len(text)} znaków | PNG: {png or 'brak (pip install segno)'}")
    if a.terminal:
        print_qr(text)
