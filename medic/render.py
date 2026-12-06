"""Deterministyczny renderer odpowiedzi Markdown (bez halucynacji i bez wtrąceń obcojęzycznych LLM)."""
from __future__ import annotations

from typing import Any

from medic.constants import INJURY_TYPE_PL

_COLOR_BADGE = {
    "RED": ("🔴", "CZERWONY"),
    "YELLOW": ("🟡", "ŻÓŁTY"),
    "GREEN": ("🟢", "ZIELONY"),
    "BLACK": ("⚫", "CZARNY"),
}
_EVAC_PL = {
    "urgent": "pilny (natychmiastowy)",
    "priority": "priorytetowy",
    "routine": "rutynowy",
    "none": "brak (kategoria CZARNY)",
}
_REGION_PL = {
    "head": "głowa",
    "neck": "szyja",
    "chest": "klatka piersiowa",
    "abdomen": "brzuch",
    "pelvis": "miednica",
    "abdomen_pelvis": "brzuch / miednica",
    "spine": "kręgosłup",
    "junctional": "okolica przejściowa (pachwina/pacha)",
    "upper_limb": "kończyna górna",
    "lower_limb": "kończyna dolna",
    "multiple": "wielomiejscowe",
    "body_surface": "powierzchnia ciała",
}


def render_needs_info(reg_res: dict[str, Any]) -> str:
    pid = reg_res.get("patient_id") or "Nowy ranny"
    lbl = reg_res.get("label")
    who = f"{pid} ({lbl})" if lbl else pid
    questions = [q for q in (reg_res.get("questions") or []) if q]
    if not questions and reg_res.get("question"):
        questions = [reg_res["question"]]

    lines = [f"### ❓ {who} — doprecyzuj dane do triażu SALT"]
    if len(questions) == 1:
        lines.append(f"- {questions[0]}")
    else:
        for idx, q in enumerate(questions, 1):
            lines.append(f"{idx}. {q}")
        lines.append("")
        lines.append("_Odpowiedz krótko po numerach (np. `1 tak, 2 oparzenie dłoni`)._")
    return "\n".join(lines)


def render_patient_card(
    reg_res: dict[str, Any],
    *,
    spec_res: dict[str, Any] | None = None,
    sup_res: dict[str, Any] | None = None,
    guid_res: dict[str, Any] | None = None,
) -> str:
    if reg_res.get("status") == "needs_info":
        return render_needs_info(reg_res)

    pid = reg_res.get("patient_id") or "?"
    if reg_res.get("status") == "rejected" or reg_res.get("approved") is False:
        note = reg_res.get("approval_note") or f"Odrzucono zapis karty pacjenta {pid}."
        return f"❌ **{note}**"

    snap = reg_res.get("patient_snapshot") or {}
    color = reg_res.get("triage_color") or snap.get("triage_color") or "?"
    emoji, color_pl = _COLOR_BADGE.get(color, ("⚪", str(color)))
    who_name = snap.get("name") or snap.get("label")
    who = f"{pid} ({who_name})" if who_name else pid

    lines = [f"### {emoji} {who}: **{color_pl}** `[{color}]`"]

    reason = snap.get("triage_reason")
    if not reason and isinstance(reg_res.get("summary"), str) and "Powód:" in reg_res["summary"]:
        reason = reg_res["summary"].split("Powód:", 1)[1].strip()
    if reason:
        lines.append(f"- **Powód (SALT):** {reason}")

    evac = reg_res.get("evac_priority") or snap.get("evac_priority")
    if evac:
        lines.append(f"- **Priorytet ewakuacji:** {_EVAC_PL.get(evac, evac)}")

    injuries = snap.get("injuries") or []
    conditions = snap.get("conditions") or []
    inj_parts = []
    for inj in injuries:
        t_pl = INJURY_TYPE_PL.get(inj.get("type", ""), inj.get("type", ""))
        reg = _REGION_PL.get(inj.get("region") or "", inj.get("region") or "")
        sev = inj.get("severity") or ""
        detail = ", ".join(x for x in (reg, sev) if x)
        inj_parts.append(f"{t_pl} ({detail})" if detail else t_pl)
    inj_parts.extend(f"stan: {c}" for c in conditions)
    if inj_parts:
        lines.append(f"- **Obrażenia / stany:** {', '.join(inj_parts)}")

    img = reg_res.get("image") or {}
    if img and not img.get("error"):
        conf = f"{img.get('confidence', 0):.0%}"
        uncertain = " — ocena niepewna" if img.get("low_confidence") else ""
        lines.append(f"- **Zdjęcie (YOLO offline):** {img.get('finding', 'rana')} ({conf}{uncertain})")

    if color == "BLACK":
        lines.append(
            "- **Postępowanie:** Kategoria CZARNY (brak oddechu po udrożnieniu dróg oddechowych) — "
            "zasoby personelu i sprzętu kierowane do poszkodowanych rokujących przeżycie."
        )
        return "\n".join(lines)

    # Personel (RED / YELLOW)
    if color in ("RED", "YELLOW") and isinstance(spec_res, dict):
        matched = next((a for a in (spec_res.get("assignments") or []) if a.get("patient_id") == pid), None)
        wait_row = next((w for w in (spec_res.get("waiting") or []) if w.get("patient_id") == pid), None)
        if spec_res.get("approved") is False:
            lines.append("- **Personel:** ❌ Odrzucono propozycję przydziału — pacjent pozostaje w kolejce oczekujących.")
        elif matched:
            moved = f" _(przejęty od {matched['reassigned_from']})_" if matched.get("reassigned_from") else ""
            status_tag = "✅ przypisano" if spec_res.get("approved") is True or not spec_res.get("dry_run") else "propozycja"
            lines.append(
                f"- **Personel ({status_tag}):** {matched['staff_name']} ({matched['staff_role']}){moved}"
            )
            qr_bundle = (spec_res.get("refreshed_qr") or {}).get(pid) or {}
            if qr_bundle.get("specialist_qr"):
                from pathlib import Path
                sp_q = Path(str(qr_bundle["specialist_qr"])).resolve()
                lines.append(f"- **Kod QR dla personelu:** [{sp_q.name}](file://{sp_q})")
            if qr_bundle.get("patient_qr"):
                from pathlib import Path
                pt_q = Path(str(qr_bundle["patient_qr"])).resolve()
                lines.append(f"- **Kod QR dla pacjenta (status przydziału):** [{pt_q.name}](file://{pt_q})")
            for pre in spec_res.get("unassigned_preempted") or []:
                pre_id = pre.get("patient_id")
                if pre_id and pre_id != pid:
                    lines.append(
                        f"- 🔄 **Wywłaszczenie (SALT RED > YELLOW):** pacjent **{pre_id}** wraca do kolejki (odświeżono jego kod QR)."
                    )
        elif wait_row:
            lines.append(f"- **Personel:** ⏳ Czeka w kolejce — {wait_row.get('reason', 'brak wolnego specjalisty')}")
        elif snap.get("required_role"):
            lines.append(f"- **Wymagana kompetencja:** {snap['required_role']}")

    # Sprzęt (RED / YELLOW / GREEN)
    if isinstance(sup_res, dict):
        alloc = next((a for a in (sup_res.get("allocations") or []) if a.get("patient_id") == pid), None)
        if sup_res.get("approved") is False:
            lines.append("- **Sprzęt z magazynu:** ❌ Odrzucono wydanie sprzętu (stan magazynu bez zmian).")
        elif alloc:
            granted = alloc.get("granted") or []
            shortages = alloc.get("shortages") or []
            if granted:
                tag = "✅ wydano" if sup_res.get("approved") is True or not sup_res.get("dry_run") else "propozycja"
                items_txt = ", ".join(f"{g['name']} ×{g['qty']}" for g in granted)
                lines.append(f"- **Sprzęt z magazynu ({tag}):** {items_txt}")
            if shortages:
                miss_txt = ", ".join(f"{s['name']} (brak {s['missing_qty']})" for s in shortages)
                lines.append(f"- **⚠️ Braki magazynowe:** {miss_txt}")

    # Instrukcje samopomocy / pomostowe + czerwone flagi + QR (GREEN lub czekający RED/YELLOW)
    if isinstance(guid_res, dict) and not guid_res.get("error"):
        qr_text = (guid_res.get("qr_text") or "").strip()
        qr_png = guid_res.get("qr_png")
        lines.append("")
        lines.append("**Instrukcje postępowania i czerwone flagi:**")
        if qr_text:
            lines.append("```text")
            lines.append(qr_text)
            lines.append("```")
        if qr_png:
            from pathlib import Path
            qp = Path(str(qr_png)).resolve()
            lines.append(f"- **Kod QR (offline):** [{qp.name}](file://{qp})")
            lines.append(f"\n![Kod QR {pid}](<{qp}>)")

    return "\n".join(lines)


def render_standalone_tool(name: str, result: dict[str, Any]) -> str | None:
    """Renderuje wynik pojedynczego wywołania narzędzia bez ponownego odpytywania LLM.
    Zwraca None, jeśli narzędzie zgłosiło błąd argumentów (wtedy LLM ma szansę poprawić wywołanie)."""
    if not isinstance(result, dict):
        return str(result)

    # Błąd walidacji / nierozpoznany pacjent -> niech pętla da szansę albo pokaże jasny komunikat
    if result.get("error") == "invalid_arguments":
        return None
    if result.get("ok") is False and result.get("status") not in ("needs_info", "rejected"):
        err = result.get("error") or result.get("text")
        if err and ("Błędne pola:" in str(err) or "Input should be" in str(err)):
            return None
        return f"⚠️ {err}" if err else None

    if name in ("get_status", "get_triage_status", "get_resource_status", "patient_guidance", "relieve_staff"):
        txt = result.get("text") or result.get("markdown_report")
        if txt:
            files = result.get("report_files") or []
            if files and "Zapisane pliki" not in txt and not any(str(f) in txt for f in files):
                txt = txt + "\n\n📁 **Zapisano raport:** " + ", ".join(f"`{f}`" for f in files)
            return txt

    if name == "manage_inventory":
        if result.get("approved") is False:
            return f"❌ {result.get('text') or result.get('approval_note') or 'Operacja magazynowa odrzucona.'}"
        txt = result.get("text") or result.get("summary")
        if txt:
            prefix = "✅ " if result.get("approved") is True else ""
            return f"{prefix}{txt}"

    if name == "release_patient":
        return f"✅ {result['summary']}" if result.get("summary") else None

    if name == "assign_specialists":
        if result.get("approved") is False:
            return f"❌ {result.get('approval_note') or 'Przydział personelu odrzucony.'}"
        done = [
            f"- **{a['patient_id']}** ({a.get('label') or '?'}) `[{a['triage_color']}]` → {a['staff_name']} ({a['staff_role']})"
            for a in (result.get("assignments") or [])
        ]
        wait = [
            f"- **{w['patient_id']}**: ⏳ czeka — {w.get('reason', 'brak wolnego specjalisty')}"
            for w in (result.get("waiting") or [])
        ]
        tag = "✅ **Zatwierdzono przydział personelu:**" if result.get("approved") is True else "📋 **Przydział personelu:**"
        body = "\n".join(done + wait) or "- Brak oczekujących pacjentów wymagających przydziału."
        refreshed = result.get("refreshed_qr") or {}
        if refreshed:
            from pathlib import Path
            qr_lines = []
            for r_pid, info in refreshed.items():
                if info.get("preempted") and info.get("patient_qr"):
                    qp = Path(str(info["patient_qr"])).resolve()
                    qr_lines.append(f"- 🔄 **{r_pid}** (powrót do kolejki) — odświeżony QR: [{qp.name}](file://{qp})")
                else:
                    parts = []
                    if info.get("specialist_qr"):
                        sp = Path(str(info["specialist_qr"])).resolve()
                        parts.append(f"personel: [{sp.name}](file://{sp})")
                    if info.get("patient_qr"):
                        pt = Path(str(info["patient_qr"])).resolve()
                        parts.append(f"pacjent: [{pt.name}](file://{pt})")
                    if parts:
                        qr_lines.append(f"- 🔄 **{r_pid}** — odświeżone kody QR ({', '.join(parts)})")
            if qr_lines:
                body += "\n\n**Zaktualizowane karty QR:**\n" + "\n".join(qr_lines)
        return f"{tag}\n{body}"

    if name == "allocate_supplies":
        if result.get("approved") is False:
            return f"❌ {result.get('approval_note') or 'Wydanie sprzętu odrzucone.'}"
        rows = []
        for a in result.get("allocations") or []:
            if a.get("granted"):
                items = ", ".join(f"{g['name']} ×{g['qty']}" for g in a["granted"])
                rows.append(f"- **{a['patient_id']}** ({a.get('label') or '?'}) `[{a['triage_color']}]`: {items}")
        tag = "✅ **Wydano sprzęt z magazynu:**" if result.get("approved") is True else "📋 **Dobór sprzętu:**"
        return f"{tag}\n" + ("\n".join(rows) if rows else "- Brak nowych pozycji do wydania.")

    return None
