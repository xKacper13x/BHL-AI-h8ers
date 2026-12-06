"""
Testy działania KAŻDEGO narzędzia agenta MEDIC (bez LLM i bez sieci).

    pip install pytest
    python -m pytest tests -v

Każdy test dostaje świeżą bazę w pamięci (seed: 2 lekarzy + 3 pielęgniarki, magazyn 16 pozycji),
więc Twoja data/medic.db zostaje nietknięta. Narzędzia wołamy tak jak agent: dispatch_tool(),
a zmiany zatwierdzamy tak jak operator: resolve_tool_approval().
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medic.db import db  # noqa: E402
from medic.logic import capacity  # noqa: E402
from medic.tools import (  # noqa: E402
    analyze_photo_for_turn,
    dispatch_tool,
    get_tool_definitions,
    resolve_tool_approval,
)
from medic.tools import specialists  # noqa: E402


def approve(*_):
    return True


def reject(*_):
    return False


@pytest.fixture
def con():
    c = db.connect(":memory:")
    yield c
    c.close()


def register(con, report: str, **fields) -> dict:
    """Rejestracja jak w agencie: propozycja (dry run) + zgoda operatora."""
    r = dispatch_tool("register_patient", {"reason": "test", **fields}, con=con, raw_report=report,
                      dry_run_register=True)
    if r.get("pending_approval"):
        r = resolve_tool_approval("register_patient", r, approve, con=con)
    return r


def amputation(con, name="Jan Kowalski"):
    return register(
        con, f"{name}, urwana noga, opaska założona, nie chodzi, oddycha 24 na minutę, "
             "tętno na nadgarstku słabe, reaguje na głos",
        name=name, injuries=[{"type": "amputation", "region": "lower_limb"}], can_walk=False, breathing=True,
        resp_rate=24, perfusion="poor", mental_status="V", severe_bleeding=True, bleeding_controlled=True)


def stroke(con, name="Halina Wiśniewska"):
    return register(
        con, f"{name}, opadł jej kącik ust, nie rusza prawą ręką, nie chodzi, oddycha 18 na minutę, "
             "tętno na nadgarstku słabe, reaguje tylko na ból",
        name=name, conditions=["stroke"], can_walk=False, breathing=True, resp_rate=18,
        perfusion="poor", mental_status="P")


def burn(con, name="Ewa Lis"):
    return register(con, f"{name}, oparzenie ręki, chodzi, mówi, oddycha normalnie",
                    name=name, injuries=[{"type": "burn", "region": "upper_limb"}], can_walk=True,
                    breathing=True, mental_status="A")


def assign_all(con) -> dict:
    r = dispatch_tool("assign_specialists", {"reason": "test"}, con=con)
    return resolve_tool_approval("assign_specialists", r, approve, con=con)


def patient(con, name):
    return next(p for p in db.list_patients(con) if p.name == name)


# ---------------------------------------------------------------------------
# 0. Zestaw narzędzi dla LLM
# ---------------------------------------------------------------------------
def test_tool_definitions_list_all_tools():
    names = {d["function"]["name"] for d in get_tool_definitions()}
    assert names == {"register_patient", "get_status", "assign_specialists", "allocate_supplies",
                     "patient_guidance", "manage_inventory", "relieve_staff", "release_patient"}


def test_seed_has_low_staff_scenario(con):
    staff = db.list_staff(con)
    assert len(staff) == 5 and all(s.on_duty for s in staff)


# ---------------------------------------------------------------------------
# 1. register_patient
# ---------------------------------------------------------------------------
def test_register_red_amputation(con):
    r = amputation(con)
    assert r["ok"] and r["triage_color"] == "RED"
    p = patient(con, "Jan Kowalski")
    assert p.triage_color == "RED"
    assert any(i.type == "amputation" for i in p.injuries)
    assert p.icd10_codes() if hasattr(p, "icd10_codes") else True


def test_register_walking_burn_is_not_red(con):
    r = burn(con)
    assert r["ok"] and r["triage_color"] in ("YELLOW", "GREEN")


def test_register_dry_run_needs_approval_and_reject_saves_nothing(con):
    r = dispatch_tool("register_patient", {"name": "Ewa Lis", "injuries": [{"type": "burn", "region": "upper_limb"}],
                                           "can_walk": True, "breathing": True, "mental_status": "A"},
                      con=con, raw_report="Ewa Lis, oparzenie ręki, chodzi, mówi", dry_run_register=True)
    assert r.get("pending_approval")
    resolve_tool_approval("register_patient", r, reject, con=con)
    assert all(p.triage_color is None for p in db.list_patients(con) if p.name == "Ewa Lis")


def test_register_missing_data_asks_question(con):
    r = dispatch_tool("register_patient", {"name": "Adam X"}, con=con, raw_report="Adam X, ranny")
    assert r["status"] == "needs_info"
    assert r["question"].endswith("?")


def test_register_drops_fields_not_in_report(con):
    # LLM "dopisał" oddech, którego operator nie podał -> pole usunięte, system pyta
    r = dispatch_tool("register_patient", {"name": "Adam X", "injuries": [{"type": "closed_fracture"}],
                                           "breathing": True, "resp_rate": 20},
                      con=con, raw_report="Adam X, złamana ręka")
    assert "resp_rate" in (r.get("dropped_unconfirmed") or []) or r["status"] == "needs_info"


def test_register_hypothermia_not_hypoglycemia(con):
    r = register(con, "Marek, trzęsie się z zimna, nie czuje palców, chodzi, mówi",
                 name="Marek", conditions=["hypoglycemia"], can_walk=True, breathing=True, mental_status="A")
    # cukrzycy nikt nie zgłosił -> hipoglikemia nie może trafić do karty bez potwierdzenia
    p = patient(con, "Marek")
    assert "hypoglycemia" not in [str(getattr(c, "value", c)) for c in p.conditions] or r["status"] == "needs_info"


# ---------------------------------------------------------------------------
# 2. assign_specialists
# ---------------------------------------------------------------------------
def test_assign_red_trauma_to_surgeon_and_stroke_to_internist(con):
    amputation(con)
    stroke(con)
    assign_all(con)
    assert patient(con, "Jan Kowalski").assigned_staff_id == "S01"       # chirurg
    assert patient(con, "Halina Wiśniewska").assigned_staff_id == "S02"  # internista


def test_assign_third_red_waits_when_doctors_busy(con):
    amputation(con)
    stroke(con)
    amputation(con, "Adam Nowak")
    r = assign_all(con)
    nowak = patient(con, "Adam Nowak")
    assert nowak.assigned_staff_id is None and nowak.status == "waiting"
    assert any(w["patient_id"] == nowak.id for w in r["waiting"])


def test_assign_light_patient_goes_to_nurse_not_doctor(con):
    burn(con)
    assign_all(con)
    sid = patient(con, "Ewa Lis").assigned_staff_id
    assert sid in {"S03", "S04", "S05"}


def test_assign_never_over_capacity(con):
    for i in range(12):
        burn(con, f"Pacjent {i}")
    assign_all(con)
    for s in db.list_staff(con):
        held = [p for p in db.list_patients(con) if p.assigned_staff_id == s.id and p.status not in ("evacuated", "deceased")]
        used = sum(capacity.patient_weight(p) for p in held)
        assert used <= capacity.staff_capacity(s) or len(held) == 1, s.id
        assert specialists.capacity_violation(con, s.id) is None


def test_assign_everyone_who_can_be_taken_is_taken(con):
    for i in range(4):
        burn(con, f"Pacjent {i}")
    assign_all(con)
    waiting = [p for p in db.list_patients(con) if p.status == "waiting" and p.triage_color]
    for p in waiting:
        for s in db.list_staff(con):
            if s.on_duty and specialists.staff_can_handle(s, p):
                assert specialists.staff_units_db(con, s.id) + capacity.patient_weight(p) > capacity.staff_capacity(s)


def test_capacity_weights_from_config():
    class P:  # minimalny pacjent
        triage_color, injuries, conditions, perfusion, mental_status = "YELLOW", [1, 2], [], "poor", "A"
    w = capacity.config()["weights"]["YELLOW"] + capacity.config()["modifiers"]["per_extra_injury"] \
        + capacity.config()["modifiers"]["poor_perfusion"]
    assert capacity.patient_weight(P()) == min(w, capacity.config()["modifiers"]["max_weight"])
    assert capacity.fits(0, 999, 100)          # pusta osoba bierze jednego
    assert not capacity.fits(100, 1, 100)      # pełna nie bierze nikogo


# ---------------------------------------------------------------------------
# 3. allocate_supplies
# ---------------------------------------------------------------------------
def test_supplies_burn_gets_hydrogel_and_stock_drops(con):
    burn(con)
    before = {i.id: i.quantity for i in db.list_inventory(con)}["I10"]
    r = dispatch_tool("allocate_supplies", {"reason": "test"}, con=con)
    granted = [g["item_id"] for a in r["allocations"] for g in a["granted"]]
    assert "I10" in granted
    assert not any("I10" == m["item_id"] for a in r["allocations"] for m in a["missing"])
    resolve_tool_approval("allocate_supplies", r, approve, con=con)
    after = {i.id: i.quantity for i in db.list_inventory(con)}["I10"]
    assert after == before - 1


def test_supplies_amputation_with_tourniquet_on_gets_dressings_not_second_tourniquet(con):
    amputation(con)   # meldunek: "opaska założona"
    r = dispatch_tool("allocate_supplies", {}, con=con)
    granted = [g["item_id"] for a in r["allocations"] for g in a["granted"]]
    assert "I01" not in granted                     # staza już jest na nodze
    assert {"I02", "I03"} & set(granted)            # opatrunek / gaza hemostatyczna


# ---------------------------------------------------------------------------
# 4. manage_inventory
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("action,qty,expected", [("use", 2, 22), ("restock", 6, 30), ("set", 5, 5)])
def test_inventory_actions(con, action, qty, expected):
    r = dispatch_tool("manage_inventory", {"action": action, "item": "staza", "quantity": qty}, con=con)
    assert r.get("pending_approval")
    assert {i.id: i.quantity for i in db.list_inventory(con)}["I01"] == 24   # przed zgodą bez zmian
    resolve_tool_approval("manage_inventory", r, approve, con=con)
    assert {i.id: i.quantity for i in db.list_inventory(con)}["I01"] == expected


def test_inventory_unknown_item(con):
    r = dispatch_tool("manage_inventory", {"action": "use", "item": "laser kwantowy", "quantity": 1}, con=con)
    assert not r.get("pending_approval")


# ---------------------------------------------------------------------------
# 5. patient_guidance
# ---------------------------------------------------------------------------
def test_guidance_for_patient_by_name_has_qr(con):
    burn(con)
    r = dispatch_tool("patient_guidance", {"patient": "Ewa Lis", "audience": "patient"}, con=con)
    assert "Ewa Lis" in r["text"]
    assert r.get("qr_text")
    assert r.get("sources")


def test_guidance_for_specialist(con):
    amputation(con)
    r = dispatch_tool("patient_guidance", {"patient": "Kowalski", "audience": "specialist"}, con=con)
    assert r.get("text") and "Kowalski" in r["text"]


# ---------------------------------------------------------------------------
# 6. get_status
# ---------------------------------------------------------------------------
def test_status_board_counts(con):
    amputation(con)
    burn(con)
    r = dispatch_tool("get_status", {}, con=con)
    assert r["ok"]
    assert "RED: 1" in r["text"]
    assert "Kowalski" in r["text"]


# ---------------------------------------------------------------------------
# 7. relieve_staff
# ---------------------------------------------------------------------------
def test_relieve_moves_light_patient_from_doctor_to_nurse(con):
    burn(con)
    p = patient(con, "Ewa Lis")
    db.assign_patient(con, p.id, "S01")          # lekarz z lekkim pacjentem = do odciążenia
    r = dispatch_tool("relieve_staff", {}, con=con)
    assert any(h["patient_id"] == p.id and h["from_staff_id"] == "S01" and h["to_staff_id"] in {"S03", "S04", "S05"}
               for h in r["handovers"])


def test_relieve_doctor_with_one_red_is_not_overloaded(con):
    amputation(con)
    assign_all(con)
    r = dispatch_tool("relieve_staff", {}, con=con)
    assert r["handovers"] == [] and not r["overloaded"]


# ---------------------------------------------------------------------------
# 8. release_patient
# ---------------------------------------------------------------------------
def test_release_frees_staff_and_proposes_next(con):
    amputation(con)
    stroke(con)
    amputation(con, "Adam Nowak")
    assign_all(con)
    r = dispatch_tool("release_patient", {"patient": "Kowalski", "outcome": "evacuated"}, con=con)
    assert r["ok"] and r["freed_staff_id"] == "S01"
    kowalski = db.get_patient(con, r["patient_id"])
    assert kowalski.status == "evacuated" and kowalski.assigned_staff_id is None
    assert "Nowak" in (r.get("summary") or "") or r.get("next_assignment")


def test_release_unknown_patient(con):
    r = dispatch_tool("release_patient", {"patient": "Nikt Taki", "outcome": "evacuated"}, con=con)
    assert not r.get("ok")


# ---------------------------------------------------------------------------
# 9. classify_wound_photo (YOLO offline, uruchamiany automatycznie przed LLM)
# ---------------------------------------------------------------------------
PHOTO = ROOT / "data" / "test_photos" / "rana1.jpeg"


@pytest.mark.skipif(not PHOTO.exists(), reason="brak zdjęcia testowego")
def test_photo_classification_returns_polish_result():
    pytest.importorskip("onnxruntime")
    res, note = analyze_photo_for_turn(str(PHOTO))
    assert not res.get("error"), res
    assert res["label"] in {"oparzenie_1", "oparzenie_2", "oparzenie_3", "otarcie", "rana_kluta",
                            "rana_szarpana", "siniak", "skaleczenie"}
    assert 0 <= res["confidence"] <= 1
    assert "ANALIZA ZDJĘCIA" in note


@pytest.mark.skipif(not PHOTO.exists(), reason="brak zdjęcia testowego")
def test_register_with_photo_keeps_operator_description(con):
    pytest.importorskip("onnxruntime")
    r = dispatch_tool("register_patient", {"name": "Ewa Lis", "injuries": [{"type": "burn", "region": "upper_limb"}],
                                           "can_walk": True, "breathing": True, "mental_status": "A"},
                      con=con, raw_report="Ewa Lis, oparzenie ręki, chodzi, mówi", image_path=str(PHOTO))
    assert r.get("image")
    p = patient(con, "Ewa Lis")
    assert any(i.type == "burn" and str(getattr(i.region, "value", i.region)) == "upper_limb" for i in p.injuries)


def test_yolo_class_mapping_matches_model():
    pytest.importorskip("onnxruntime")
    from PIL import Image
    from medic.db.models import InjuryType, Region, Severity
    from medic.vision import wound_classifier as W
    _, names = W._backend(W.WOUND_MODEL)(Image.new("RGB", (224, 224), (200, 150, 120)))
    assert set(names.values()) == set(W.CLASS_INFO)            # każda klasa modelu ma mapowanie
    for info in W.CLASS_INFO.values():
        InjuryType(info["type"])
        Severity(info["severity"])
    _, body = W._backend(W.BODY_MODEL)(Image.new("RGB", (224, 224), (200, 150, 120)))
    assert set(body.values()) <= {r.value for r in Region}


def test_first_degree_burn_walking_is_green(con):
    r = register(con, "Ewa Lis, lekkie oparzenie ręki, chodzi, mówi", name="Ewa Lis",
                 injuries=[{"type": "burn", "region": "upper_limb", "severity": "lekki"}],
                 can_walk=True, breathing=True, mental_status="A")
    assert r["triage_color"] == "GREEN"
