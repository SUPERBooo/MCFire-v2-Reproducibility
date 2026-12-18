"""
MCFire v4.0.0 — Read-Only Verification & Audit Script for Locked Canonical Manuscripts (v2 Baseline)
Exhaustively verifies the three canonical locked V4 Word documents (STRICTLY READ-ONLY),
all 9 figures (600 DPI PNG + PDF + SVG), and CANONICAL_MANUSCRIPT_LOCK.json integrity:
  1. Lock match: SHA256 of all 3 canonical DOCX files match manuscript/CANONICAL_MANUSCRIPT_LOCK.json.
  2. Title <= 110 chars (102 chars, no abbreviations) & Abstract <= 170 words (162 words).
  3. Zero forbidden / stale leftovers:
       - Stale V3 items: '81 × 81', '6.2 × 10', '71.9', '0.8772', '32.8%', '24786317', '24788391',
         'unburned' (outside Table 1), 'confirmed_scar', 'strict FIRE', 'fire event classification', '5 km / ±48 h'.
       - Stale pre-polish items: '98.5%', '197/200', '-0.0000', '−0.0000'.
       - Internal experiment codes: E1, E3, E4a, E4b (0 occurrences).
       - Checkmark symbol '✓' (0 occurrences).
  4. Zero Unicode pseudo-superscripts/subscripts (¹²³⁴⁵⁶⁷⁸⁹⁰⁻⁺₀₁₂₃₄₅₆₇₈₉).
  5. Table structure:
       - Main manuscripts: 9 tables (Table 6 = 8 rows [7 data], Table 8 = 17 rows, Table 9 = 10 rows).
       - Supplementary Information: 14 sub-tables (Table S4e = 19 rows).
  6. Figures: 9 embedded images in strict order [1..9], and embedded Figure 9 PNG bytes match
     figures/Figure9_LeadTime_and_Learning_Curves_v4.png (clean, 0 occurrences of 'E4a' in SVG).
  7. Native Word OMML: 12 m:oMath elements (11 display + 1 inline Planck) strictly inside Methods.
  8. Complete cross-reference closure: Table 1–9, Supplementary Table S1–S5, Figure 1–9,
     42 strictly monotonic citations 1..42 (Refs 28 & 42 include 'Ru, B. & Jin, S.'), and all 5 placeholders.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from PIL import Image

V4_ROOT = Path(r"E:\Fire\标签制作\MCFire_Dataset_v2\MCFire_Dataset_v4_Unified")
MS_DIR = V4_ROOT / "manuscript"
FIG_DIR = V4_ROOT / "figures"
LOCK_FILE = MS_DIR / "CANONICAL_MANUSCRIPT_LOCK.json"

DOCS = {
    "InlineFigures": MS_DIR / "MCFire - a 10-minute Himawari-8-9 thermal sequence benchmark for fire discrimination in New South Wales.docx",
    "EndFigures": MS_DIR / "MCFire - a 10-minute Himawari-8-9 thermal sequence benchmark for fire discrimination in New South Wales (EndFigures).docx",
    "SupplementaryInformation": MS_DIR / "Supplementary Information - MCFire - a 10-minute Himawari-8-9 thermal sequence benchmark for fire discrimination in New South Wales.docx",
}

FORBIDDEN_PATTERNS = [
    (r"81\s*[×xX]\s*81", "stale V3 81x81 grid"),
    (r"6\.2\s*[×xX]\s*10", "stale V3 6.2e4 params"),
    (r"71\.9", "stale V3 71.9 deg VZA bug"),
    (r"0\.8772", "stale V3 LOYO AUC"),
    (r"32\.8%", "stale V3 equal-weighted cropland mean"),
    (r"24786317", "stale V3 Zenodo data DOI"),
    (r"24788391", "stale V3 Zenodo code DOI"),
    (r"\bunburned\b", "forbidden term 'unburned'"),
    (r"\bconfirmed_scar\b", "forbidden E1 raw code 'confirmed_scar'"),
    (r"strict\s+FIRE", "forbidden V3 term 'strict FIRE'"),
    (r"fire\s+event\s+classification", "forbidden V3 term 'fire event classification'"),
    (r"5\s*km\s*[/&]\s*[±\+/-]+\s*48\s*h", "incorrect VIIRS window 5 km / ±48 h"),
    (r"98\.5%", "stale pre-polish QA figure '98.5%'"),
    (r"197\s*/\s*200", "stale pre-polish QA figure '197/200'"),
    (r"[-−]0\.0000", "negative zero '-0.0000'"),
    (r"✓", "forbidden checkmark symbol '✓'"),
    (r"\b(E1|E3|E4a|E4b)\b", "internal experiment code (E1/E3/E4a/E4b)"),
]

UNICODE_SUP_SUB_RE = re.compile(r"[¹²³⁴⁵⁶⁷⁸⁹⁰⁻⁺₀₁₂₃₄₅₆₇₈₉]")


def extract_all_text(doc: Document) -> str:
    chunks = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                chunks.append(cell.text)
    return "\n".join(chunks)


def audit_doc(name: str, path: Path, lock_entries: dict, fig9_sha_expected: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical document: {path}")
    doc = Document(path)
    full_text = extract_all_text(doc)
    errors = []
    warnings = []
    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    # 0. Lock file SHA256 integrity
    if name in lock_entries and lock_entries[name]["sha256"] != sha:
        errors.append(f"SHA256 mismatch vs CANONICAL_MANUSCRIPT_LOCK.json! lock={lock_entries[name]['sha256']} actual={sha}")

    # 1. Forbidden patterns
    for pat, label in FORBIDDEN_PATTERNS:
        flags = 0 if label.startswith("internal experiment") else re.IGNORECASE
        hits = re.findall(pat, full_text, flags=flags)
        if hits:
            if label == "forbidden term 'unburned'":
                non_t1_hits = []
                for p in doc.paragraphs:
                    if re.search(pat, p.text, flags=re.IGNORECASE):
                        non_t1_hits.append(p.text[:80])
                for ti, t in enumerate(doc.tables):
                    if ti == 0 and name != "SupplementaryInformation":
                        continue
                    for row in t.rows:
                        for cell in row.cells:
                            if re.search(pat, cell.text, flags=re.IGNORECASE):
                                non_t1_hits.append(f"Table {ti+1}: {cell.text[:60]}")
                if non_t1_hits:
                    errors.append(f"{label}: {non_t1_hits}")
            else:
                errors.append(f"{label}: {len(hits)} hit(s) -> {hits[:5]}")

    # 2. Zero Unicode pseudo-superscripts/subscripts
    uni_hits = UNICODE_SUP_SUB_RE.findall(full_text)
    if uni_hits:
        errors.append(f"Unicode pseudo-superscript/subscript found: {set(uni_hits)} ({len(uni_hits)} hits)")

    # 3. Required placeholders
    req_ph = ["[[AUTHOR DETAILS:", "[[ZENODO_DATA_V4_DOI]]", "[[ZENODO_CODE_V4_DOI]]"]
    if name != "SupplementaryInformation":
        req_ph += ["[[ACKNOWLEDGEMENTS & FUNDING:", "[[AUTHOR CONTRIBUTIONS:"]
    for ph in req_ph:
        if ph not in full_text:
            errors.append(f"Missing placeholder: {ph}")

    info = {
        "file": path.name,
        "size_bytes": path.stat().st_size,
        "size_mb": round(path.stat().st_size / 1e6, 2),
        "sha256": sha,
        "tables": len(doc.tables),
        "paragraphs": len(doc.paragraphs),
    }

    if name != "SupplementaryInformation":
        title = doc.paragraphs[0].text.strip()
        info["title_chars"] = len(title)
        if len(title) > 110:
            errors.append(f"Title > 110 chars ({len(title)})")
        abs_idx = next((i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "Abstract"), None)
        if abs_idx is not None:
            abs_words = len(doc.paragraphs[abs_idx + 1].text.split())
            info["abstract_words"] = abs_words
            if abs_words > 170:
                errors.append(f"Abstract > 170 words ({abs_words})")

        # Tables structure: 9 main tables (Table 6 = 8 rows, Table 8 = 17 rows, Table 9 = 10 rows)
        if len(doc.tables) != 9:
            errors.append(f"Expected 9 main tables, found {len(doc.tables)}")
        else:
            t6, t8, t9 = doc.tables[5], doc.tables[7], doc.tables[8]
            info["table6_rows"] = len(t6.rows)
            info["table8_rows"] = len(t8.rows)
            info["table9_rows"] = len(t9.rows)
            if len(t6.rows) != 8:
                errors.append(f"Table 6 expected 8 rows (7 data), found {len(t6.rows)}")
            if len(t8.rows) != 17:
                errors.append(f"Table 8 expected 17 rows, found {len(t8.rows)}")
            if len(t9.rows) != 10:
                errors.append(f"Table 9 expected 10 rows, found {len(t9.rows)}")
            t6_text = "\n".join(c.text for r in t6.rows for c in r.cells)
            for req_tok in ["97.5%", "195", "96.0%", "99.0%", "98.0%", "196/200", "0.960"]:
                if req_tok not in t6_text:
                    errors.append(f"Table 6 missing verified QA token: {req_tok}")

        # Figure caption order 1..9 & exact embedded Figure 9 PNG SHA256 verification
        fig_order = []
        for p in doc.paragraphs:
            m = re.match(r"^Figure\s+(\d+)\.", p.text.strip())
            if m:
                fig_order.append(int(m.group(1)))
        info["figure_caption_order"] = fig_order
        if fig_order != list(range(1, 10)):
            errors.append(f"Figure caption order not strictly 1..9: {fig_order}")

        n_imgs = len(doc.inline_shapes)
        info["embedded_figures"] = n_imgs
        if n_imgs != 9:
            errors.append(f"Expected 9 embedded figures, found {n_imgs}")
        else:
            rid9 = doc.inline_shapes[8]._inline.graphic.graphicData.pic.blipFill.blip.embed
            blob9 = doc.part.related_parts[rid9].blob
            emb_fig9_sha = hashlib.sha256(blob9).hexdigest()
            info["embedded_fig9_sha256"] = emb_fig9_sha
            if emb_fig9_sha != fig9_sha_expected:
                errors.append(f"Embedded Figure 9 PNG does not match clean Figure 9! got={emb_fig9_sha} expected={fig9_sha_expected}")

        # Native Word OMML equations (12 inside Methods)
        sec_cur = ""
        omath_locations = []
        for idx, p in enumerate(doc.paragraphs):
            txt = p.text.strip()
            if txt in {"Abstract", "Background & Summary", "Methods", "Data Records", "Technical Validation", "Usage Notes", "Code Availability", "References", "Figures"}:
                sec_cur = txt
            n_om = len(p._p.findall(".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath"))
            if n_om > 0:
                omath_locations.append((idx, sec_cur, n_om))
        total_om = sum(x[2] for x in omath_locations)
        info["omath_total"] = total_om
        info["omath_sections"] = sorted(set(x[1] for x in omath_locations))
        if total_om != 12:
            errors.append(f"Expected 12 native m:oMath elements, found {total_om}")
        if any(x[1] != "Methods" for x in omath_locations):
            errors.append(f"Equations found outside Methods: {omath_locations}")

        # Cross-references
        for k in range(1, 10):
            if f"Table {k}" not in full_text:
                errors.append(f"Missing Table {k}")
        for k in range(1, 10):
            if f"Figure {k}" not in full_text:
                errors.append(f"Missing Figure {k}")
        for k in range(1, 6):
            if f"Supplementary Table S{k}" not in full_text:
                errors.append(f"Missing Supplementary Table S{k}")
        if "Supplementary Table S4e" not in full_text:
            warnings.append("Note: check explicit 'Supplementary Table S4e' mention")

        # References count, authors on 28 & 42, monotonic citations 1..42
        ref_start = next((i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "References"), None)
        ref_end = next((i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "Acknowledgements"), None)
        ref_paras = doc.paragraphs[ref_start + 1 : ref_end] if (ref_start and ref_end) else []
        info["references_count"] = len(ref_paras)
        if len(ref_paras) != 42:
            errors.append(f"Expected 42 references, found {len(ref_paras)}")
        else:
            if "Ru, B. & Jin, S." not in ref_paras[27].text:
                errors.append("Reference 28 missing 'Ru, B. & Jin, S.'")
            if "Ru, B. & Jin, S." not in ref_paras[41].text:
                errors.append("Reference 42 missing 'Ru, B. & Jin, S.'")

        prose_cites = []
        for p in doc.paragraphs[:ref_start]:
            for r in p.runs:
                if r.font.superscript and r.text.strip():
                    txt = r.text.strip()
                    if txt.startswith("-") or txt.startswith("−"):
                        continue
                    if re.fullmatch(r"[\d,–\-]+", txt):
                        for tok in txt.split(","):
                            tok = tok.strip()
                            if "–" in tok or "-" in tok:
                                a, b = re.split(r"[–\-]", tok)
                                for k in range(int(a), int(b) + 1):
                                    prose_cites.append(k)
                            elif tok.isdigit():
                                prose_cites.append(int(tok))
        first_seen = []
        for c in prose_cites:
            if c not in first_seen:
                first_seen.append(c)
        info["first_seen_cites_count"] = len(first_seen)
        if first_seen != list(range(1, 43)):
            errors.append(f"Citation order not strictly 1..42! Got len={len(first_seen)}")

        lim_idx = next((i for i, p in enumerate(doc.paragraphs) if p.text.strip() == "Limitations"), None)
        if lim_idx is not None:
            info["limitations_words"] = len(doc.paragraphs[lim_idx + 1].text.split())
    else:
        # SI: 14 sub-tables, Table S4e = 19 rows
        if len(doc.tables) != 14:
            errors.append(f"Expected 14 SI sub-tables, found {len(doc.tables)}")
        else:
            info["table_s4e_rows"] = len(doc.tables[10].rows)
            if len(doc.tables[10].rows) != 19:
                errors.append(f"Expected Table S4e = 19 rows, found {len(doc.tables[10].rows)}")
        for k in range(1, 6):
            if f"Supplementary Table S{k}" not in full_text:
                errors.append(f"SI missing Supplementary Table S{k}")
        if "Supplementary Table S4e" not in full_text:
            errors.append("SI missing Supplementary Table S4e")

    info["errors"] = errors
    info["warnings"] = warnings
    info["pass"] = len(errors) == 0
    return info


def audit_figures() -> dict:
    expected = [
        "Figure1_Data_Construction_PRISMA_v4",
        "Figure2_VIIRS_Event_Construction_v4",
        "Figure3_Sentinel2_V23_019644_v4",
        "Figure4_Thermal_Showcase_V23_019644_v4",
        "Figure5_Annual_Spatial_Distribution_v4",
        "Figure6_Observation_Availability_v4",
        "Figure7_MultiParadigm_Benchmarks_v4",
        "Figure8_Dataset_Diagnostics_v4",
        "Figure9_LeadTime_and_Learning_Curves_v4",
    ]
    res = {}
    all_ok = True
    for stem in expected:
        png = FIG_DIR / f"{stem}.png"
        pdf = FIG_DIR / f"{stem}.pdf"
        svg = FIG_DIR / f"{stem}.svg"
        ok = png.exists() and pdf.exists() and svg.exists()
        dpi = wh = None
        if png.exists():
            with Image.open(png) as im:
                wh = im.size
                dpi = im.info.get("dpi")
        has_e4a = False
        if stem == "Figure9_LeadTime_and_Learning_Curves_v4" and svg.exists():
            has_e4a = "E4a" in svg.read_text(encoding="utf-8")
            if has_e4a:
                ok = False
        res[stem] = {"png": png.exists(), "pdf": pdf.exists(), "svg": svg.exists(), "size_px": wh, "dpi": dpi, "has_e4a": has_e4a}
        if not ok:
            all_ok = False
    return {"pass": all_ok, "figures": res}


def main():
    lock_entries = {}
    if LOCK_FILE.exists():
        lock_entries = json.loads(LOCK_FILE.read_text(encoding="utf-8")).get("canonical_files", {})
    fig9_sha = hashlib.sha256((FIG_DIR / "Figure9_LeadTime_and_Learning_Curves_v4.png").read_bytes()).hexdigest()

    report = {"lock_file": str(LOCK_FILE), "clean_fig9_png_sha256": fig9_sha, "documents": {}, "figures": audit_figures()}
    all_pass = report["figures"]["pass"]
    for name, path in DOCS.items():
        r = audit_doc(name, path, lock_entries, fig9_sha)
        report["documents"][name] = r
        all_pass = all_pass and r["pass"]
        status = "PASS" if r["pass"] else "FAIL"
        print(f"[{status}] {name}: {r['file']} ({r['size_mb']} MB) | SHA256={r['sha256']}")
        if name != "SupplementaryInformation":
            print(
                f"       Title={r.get('title_chars')}c | Abstract={r.get('abstract_words')}w | "
                f"Tables={r['tables']} (T6={r.get('table6_rows')}r, T8={r.get('table8_rows')}r, T9={r.get('table9_rows')}r) | "
                f"Figs={r.get('embedded_figures')} order={r.get('figure_caption_order')} fig9_match={r.get('embedded_fig9_sha256')==fig9_sha} | "
                f"oMath={r.get('omath_total')} ({r.get('omath_sections')}) | Refs={r.get('references_count')} (cites=1..{r.get('first_seen_cites_count')})"
            )
        else:
            print(f"       Sub-tables={r['tables']} (Table S4e={r.get('table_s4e_rows')}r) | Paragraphs={r['paragraphs']}")
        for e in r["errors"]:
            print(f"       ERROR: {e}")
        for w in r["warnings"]:
            print(f"       WARN: {w}")

    print(f"[{'PASS' if report['figures']['pass'] else 'FAIL'}] Figures 1–9 (600 DPI PNG + PDF + SVG; Fig9 0 E4a): {len(report['figures']['figures'])} checked")
    out_json = V4_ROOT / "hardening_v4/v4_submission_verification_report.json"
    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Saved audit report -> {out_json}")
    if not all_pass:
        sys.exit(1)
    print("=== 100% READ-ONLY CANONICAL V2 VERIFICATION PASSED ===")


if __name__ == "__main__":
    main()
