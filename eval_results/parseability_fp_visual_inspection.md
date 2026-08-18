# FP visual inspection notes (5 remaining @ threshold 0.60)

| File | Classification | Rationale |
|------|----------------|-----------|
| `NonATS_06_Occupational_Therapist.pdf` | **(b) borderline** | Single-column, web-safe structure; passes all hard gates. Confidence 0.628 is barely above threshold. Label may reflect content quality, not parseability. |
| `Zain ul Abdin_Tabular Layout non-ats.pdf` | **(b) borderline** | `has_implicit_table=true` but no 3-col grid or images. Visually tabular but parser extracts text linearly. Tightening implicit-table hard gate would increase ATS FN on tabular-labeled resumes. |
| `Dr Hammad Ejaz Khan_Tabular Layout non-ats.pdf` | **(b) borderline** | Same as Zain — implicit alignment grid only. |
| `Ali Irtiza_MultiPage Classic Layout not-ats.pdf` | **(c) questionable label** | No sidebar, table, or image detected. High confidence (0.94) from perfect soft gates. Structurally indistinguishable from ATS single-column resumes. |
| `Shahbaz Muhammad Alvi_MultiPage Classic Layout non-ats.pdf` | **(c) questionable label** | Same as Ali Irtiza — clean parse to the detector. |

**Detection bugs fixed before this audit:** sidebar picture layouts (Usama, Asif, Syed Hurr), tabular+picture combos (Ayaz, Sobia), and corner images now fail hard gates and are no longer FPs.
