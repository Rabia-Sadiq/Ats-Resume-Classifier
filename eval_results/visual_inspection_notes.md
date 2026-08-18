# Visual inspection notes — top FN gates (Step 1)

Inspection of sample PDFs from the false-negative audit (`parseability_fn_audit.json`).
Rasterized via PyMuPDF text/span extraction; filenames are from `108 CVs/ATS/`.

## 1. `visuals` (12/13 FNs)

| File | Observation | Verdict |
|------|-------------|---------|
| `Dr Farukh Ahmad_Tabular Layout.pdf` | 2-column experience flow + small center graphic (~2% area). No 3-column skill matrix. | **Detection bug** — 2-col date/description table flagged as hard grid |
| `Qazi Junaid Ahmad_Tabular Layout ats.pdf` | Large background image (~96% page) with overlay text | **Real violation** — image-heavy layout |
| `Business Development_Tabular Layout.pdf` | Borderless alignment rows, single reading column | **Detection bug** — implicit table heuristic too aggressive |
| `Zain ul Abdin_Tabular Layout.pdf` | Standard section blocks, pdfplumber 2-col artifact | **Detection bug** |
| `Bakhtiar Ahmad_Tabular Layout.pdf` | Same pattern as above | **Detection bug** |

**Fix applied:** Hard visuals now require `max_table_columns >= 3`, or implicit grid with sustained multi-column layout, or significant embedded images (≥3% area / text overlap).

## 2. `fonts` (8/13 FNs)

| File | Observation | Verdict |
|------|-------------|---------|
| `ATS_03_Electrical_Engineer.pdf` | Calibri/Arial body; PyMuPDF reports 9.0–9.5pt for 10pt Word export | **Detection bug** — size rounding |
| `Amjad Ali_MultiPage Classic Layout.pdf` | Alegreya family throughout; readable serif | **Soft signal** — non-web-safe but parseable |
| `Tanseer Haider_Left Sidebar Picture Layout ats.pdf` | Poppins 9pt labels | **Mixed** — sidebar layout + small type |

**Fix applied:** Round span sizes before 10–12pt check; fonts gate is now soft (proportion web-safe + in-range).

## 3. `contact_info` (6/13 FNs)

| File | Observation | Verdict |
|------|-------------|---------|
| `ATS_03_Electrical_Engineer.pdf` | Email/phone on line 1 at y≈9.7% of page | **Detection bug** — body zone started at 12% |
| `Amjad Ali_MultiPage Classic Layout.pdf` | Contact line uses non-standard separators; regex miss | **Detection bug** — extraction sample |
| `Tanseer Haider_Left Sidebar Picture Layout ats.pdf` | Phone in sidebar band, not in text sample | **Real partial miss** — soft score 0.3 |

**Fix applied:** Expanded contact body band to y 8–92%; contact is a soft gate (1.0 / 0.6 / 0.3 / 0.0 tiers).
