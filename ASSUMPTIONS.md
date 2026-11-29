# Assumptions Register – Project Raven (K158 billing from drone flights)

_Last updated: 2026-11-28 (P1 engine built). Evidence lives in `explore/REPORT.md`, `explore/*.json` and engine runs in `outputs/`._
_Numeric settings for these assumptions live in `config/raven.yaml`._
_Update the **Status** column as answers come in. Every billed number in the final report should name the assumptions it depends on._

**Status legend:** 🔴 open and critical · 🟡 open · ✅ confirmed · ❌ contradicted by data (needs a design change) · 🔧 our own choice (documented, can change)

**Plan items** (from the build plan): P1 height-vs-design engine · P2 bill + map · P3 lengths (curbs, road) · P4 validation · P5 plain-language Q&A + invoice text · P6 candidate checker · P7 materials on site

---

## 1. Top risks (resolve first)

| ID | Assumption | Status | Evidence so far | If wrong | How to resolve | Plan |
|---|---|---|---|---|---|---|
| D3 | The design area (EP boundary) is the whole billable work area | ❌ (flagged in P1) | Retention basin and SE pond are **not** in the design files. Engine (trees masked): 01/25→01/26 9.8k m³ fill / 4.6k m³ cut in 9 zones; 01/26→11/26 24.7k m³ fill / 1.6k m³ cut in 15 zones outside design + 10 m. Some zones are crops/grass | Real work is missing from the bill | Zones in `outputs/*/zones/outside_design_*.geojson` for review; ask Bunte for basin/ditch designs and scope | P1, P2 |
| M2 | Height going up = work built | 🔧 handled in P1 | Engine splits height above the design surface per cell into *original ground* (cut still to do) and *added since the first flight* (stockpile / preload / overfill, **not billed**): 10.4k m³ (01/26), 12.5k m³ (11/26). Fill placed **below** design level that is really a heap cannot be told apart geometrically | Temporary heaps below design level billed as fill | Review the flagged zones; colour/shape check later | P1 |
| L1 | Asphalt package is 29 cm in total | 🔴 | One histogram peak (gravel top 29 cm below OKD on 2026-01-15) | Asphalt tonnage (~27k t for 01/26→11/26) off by ±30–50 % | Bunte: road layer build-up (Regelquerschnitt / Oberbau), or read thicknesses from the bill of quantities | P1 |
| L4 | The ~2 cm gap below OKD in 11/2026 is measurement offset, not a missing 4 cm surface course | 🔴 | Indistinguishable in the data; colour can't help in November light | "Finished" area is really binder course; surface course still to come | Bunte: is the surface course (Deckschicht) laid? | P1, P2 |
| L5 | Surface change = material placed (no settlement, no soil replacement below subgrade) | 🔴 | Both earlier-grade and raised road show lowering. The groups occupy different stretches. Their difference depends on the spatial comparison, and the crossing decks changed between flights. Repeat levelling is needed to attribute settlement. | Earthworks under-counted | Bunte: soil conditions, preload/settlement monitoring, any soil replacement | P1, P4 |
| B2 | Grid-based volume comparison is acceptable for billing | 🔴 | Unknown; contracts often prescribe the measurement method (e.g. cross-sections every 20 m) | Accurate but not contractually valid | Bunte: contractual measurement rules. Also compute the cross-section method as a cross-check (P4) | P4 |

---

## 2. Data and georeferencing

| ID | Assumption | Status | Evidence | If wrong | How to resolve |
|---|---|---|---|---|---|
| A1 | Point clouds are the top surface (cars, trees, machines included); classification is meaningless | ✅ | All points labelled ground (class 2), single return, trees and vehicles visible | — | — |
| A2 | All flights and the design share CRS (ETRS89 / UTM 32N) and height datum (NHN) | 🟡 | Flights align within 0–6 cm; 11/2026 asphalt sits on the design within ~2 cm. 2026-01-15 CRS is unnamed, 2025 vertical CRS "unknown" | Every volume is biased | Propeller / Bunte confirmation |
| A3 | Offset between two flights is one constant (1–3 cm), no tilt | 🟡 | Hard-surface medians +2.9 / −1.1 / +1.7 cm; plane tilt ≤ 0.1 m/km; only ~8 ha of stable reference | ±1.7k m³ per cm over the design area | Obtain per-flight surveyed checkpoints on permanent marks near the road. The visible in-work targets are on changing ground. |
| A4 | 0.5 m cell averages represent the surface for volumes | 🔧 | Point spacing ~10 cm, ~25–40 points per cell; heights stored at 1 cm steps (2026) | Fine for volumes, **not** for curbs | Use 0.1 m grids for edges and curbs |
| U1 | Vertical measurement error is correlated within a spatial block, with a common component across the item footprint | 🔧 | Use NMAD of exterior block means for the local term. Treat the 200 m block-median IQR divided by 1.349 as a conservative common term, with a configured floor. Sparse references use the documented fallback | The ± column covers vertical measurement only. Spatial correlations, design, material identification and contract rules also affect quantities | Check against repeat levelling and known quantities | P1, P4 |
| U2 | Tight design-height bands are useful for local inspection | 🔧 | Use disjoint point halves for repeatability, spatial blocks for evaluation and known-height injections for patch recovery. The halves share registration and photogrammetry. RGB from the corresponding survey can guide edges and visual review | A common datum error or changed pavement can dominate a centimetre-scale finish decision | Survey independent permanent marks and confirm the surface course and contractual tolerance | P1, P4 |
| A5 | Each flight is one consistent, complete state of the site within the design area | ✅ | Gaps inside the design area < 0.5k m² | — | — |
| A6 | The orthophoto and the 2026-11-05 point cloud are co-registered | ✅ | Shift −1.2 / +0.5 cm, identical in 16 windows | — | — |

## 3. Design

| ID | Assumption | Status | Evidence | If wrong | How to resolve |
|---|---|---|---|---|---|
| D1 | EP = top of earthworks (Erdplanum), OKD = top of asphalt (Oberkante Decke) | 🟡 | OKD − EP = 0.50 m median; 11/2026 asphalt matches OKD | Layer model wrong | Bunte |
| D2 | EP V31 (10/2026) and OKD V2 (07/2026) apply to all three dates; no approved design changes | 🟡 | File dates only | Progress measured against the wrong design | Bunte: current design versions, change orders |
| D3 | Design area = billable work area | ❌ | See top risks | | |
| D4 | Bridges are excluded from earthworks | 🔧 | Bridges are gaps in the design surfaces; engine masks design jumps > 3 m plus road cells where the last flight is > 4 m above OKD (deck over the road), + 3 m buffer: 2.0k m² | Bridge approaches mis-measured | Bunte: is the bridge in scope? |
| D5 | LandXML coordinates are N, E, Z and need swapping | ✅ | Matches the point clouds | — | — |
| D6 | Local stationing follows the direction of each traced axis and starts at zero for that branch | 🔧 provisional | The reference layer records each branch and direction. Cells near competing branches and cells too far from any axis have separate allocation rows. | Local station IDs may differ from contract chainage | Replace the provisional axes with the approved alignment, station origin and direction |

## 4. Layers and volumes

| ID | Assumption | Status | Evidence | If wrong | How to resolve |
|---|---|---|---|---|---|
| L1 | Asphalt package 29 cm | 🔴 | See top risks. **As-built evidence (V8):** on 196 marked new pieces (7.2k m²) whose Jan 2026 surface sat at the design base top, the surface rose by a median 23.9 cm (IQR 22.0–26.8 cm) to Nov 2026, consistent with the 22–26 cm German B85 packages (Continue_Dev §13) | | |
| L2 | Layer build-up is the same across the road width | 🟡 | OKD − EP is only ~25 cm at the thinnest 5 % (edges, shoulders) | Layer split wrong at edges | Layer build-up from Bunte, per cross-section type |
| L3 | Asphalt density 2.45 t/m³ | 🔧 | Textbook value | Tonnage off by a few % | Mix design from the bill of quantities |
| L4 | ~2 cm gap = offset, not a missing surface course | 🔴 | See top risks | | |
| L5 | No settlement, no soil replacement | 🔴 | See top risks | | |
| L6 | Volumes are in-place (compacted) geometric volumes, not loose/truck volumes | 🟡 | Our definition | Wrong billing unit | Bunte: billing unit per item |
| L7 | The 22.01.2025 flight is the original ground; nothing (e.g. topsoil stripping) happened before it | 🟡 | 2025 looks pre-construction (fields, old road) | Early work missing | Bunte: construction start date |
| L8 | Net change per interval = billable work; dig-and-refill within an interval is invisible | 🔧 | Closure check: fill closes within 1.4 %, cut does not (2.3k direct vs 8.0k summed). P1 status-vs-interval check: drop in remaining fill = interval fill − cut within 1 % | Under-count where material moved back and forth | Always bill per consecutive flight interval; more frequent flights would help |
| L9 | Every surface lowering is excavation (cut), whatever band it passes through; layers are only ever *placed* | 🔧 | Removal between subgrade and design top is original soil or old pavement (01/25→01/26: 11.2k m³; 01/26→11/26: 15.2k m³) | Old-pavement break-up billed as soil cut (or vice versa) | Bunte: is breaking up old pavement a separate item? Colour of the removed surface could tell |

## 5. Masking and processing

| ID | Assumption | Status | Evidence | If wrong | How to resolve |
|---|---|---|---|---|---|
| M1 | Vehicles, machines and tall narrow objects (trees, posts) are masked and filled from neighbouring ground | 🔧 | Slope-corrected roughness ≥ 15 cm, or > 2.5 m above the local ground and < 10 m wide; ~10–12k m² filled per interval in the design area. Without the tall-object rule, tree canopy (Jan bare / Nov leaves) produced 220k m³ of false change | Small volume error under large machines | Optional: exact outlines with SAM (P6/P7 tooling) |
| M6 | A smooth mound crest has continuous side slopes across the tall-object window | 🔧 | Check eight transects against the configured grade and within-cell roughness allowance. Retain the roughness mask. Validate with injected heaps and equipment | Smooth vegetation or irregular heaps may still be misclassified | Inspect the flagged surface and compare injection recovery | P1 |
| M7 | Lowering beneath a disappeared tall object requires review | 🔧 | The earlier ground was interpolated. Hold the estimated lowering out of excavation and map its footprint. A moved vehicle can also trigger this flag | Some genuine soil cut awaits confirmation | Determine clearing and soil items from site records | P1, P2 |
| M8 | Machines visible in the dated orthophoto (SegFly vehicle/truck) need masking beyond the roughness and tall-object rules | 🔧 tested, off | `scripts/validate_volumes.py`: Nov 464 m² detected, 104 m² already rough; most detections are moving cars that the multi-view cloud already averaged out (median height 0.01 m; 7 of 69 objects ≥ 1 m). Every interval item moves ≤ 1 % and ≤ 0.1 × its ± (largest: cut −103 m³ of 17.2k). `masks.semantic_machines.enabled: false` | Parked plant left in the surface | Re-run the validation on new flights before relying on it |
| M5 | Wide tree groups (> 10 m) are not mistaken for earthworks | 🟡 | One above-design zone along the railway includes a tree strip | False stockpile / outside-design flags | Colour (autumn foliage / green) filter, or review |
| M2 | Rising height = built work | ❌ | See top risks | | |
| M3 | Water in ditches and the basin is measured at the water surface | 🟡 | Photogrammetry can't see under water | Excavation under-counted | Flag water areas; ask for basin survey |
| M4 | Grass on slopes adds only a few cm | 🟡 | January flights have low vegetation; November has grown grass | Topsoil area/volume slightly off | Colour mask for vegetation; compare with design |

## 6. Objects (counts)

| ID | Assumption | Status | Evidence | If wrong | How to resolve |
|---|---|---|---|---|---|
| O1 | Only 11/2026 has an orthophoto, so an object on new road is assumed built after 01/2026 | 🟡 | Earlier dates only have ~10 cm point-cloud colour | Wrong interval for some objects | Bunte / Propeller: orthophotos for 2025-01 and 2026-01 |
| O2 | A visible object counts as installed (unclear for a shaft without its cover) | 🟡 | Scan found manhole risers under construction | Wrong count per billing rule | Bunte: billing rule for partly finished items |
| O3 | Drainage pipes can't be seen once buried; length needs a plan | ✅ | Only stored pipes and open trenches are visible | — | Bunte: drainage plan |
| O4 | The proposal list represents the full drainage inventory | 🟡 | Single-date candidate review and small-window checks establish visible examples. No positive targets were visible in the geographic test sections. The three object-rich sections were selected around known proposals. | Missed installations or incorrect project counts | Expand independently selected, exhaustively reviewed sections and check earlier visibility |
| O5 | Curbs can be measured from point-cloud height steps | ❌ | Naive detector finds cars and ridges, misses low curbs | **Curbs (P3) are risky as an MVP item** | Use ortho + 0.1 m heights on the latest date only; keep "finished road length" as the reliable P3 item |
| V1 | Paved road and path surfaces can be identified from orthophoto colour and texture on this flight | 🟡 | Spatial holdouts show confusion on exposed grey soil and misses on shadowed road. Labels come from one visual interpretation. | Visible area can be over- or under-estimated | Review difficult surfaces on fresh sections and obtain a second independent interpretation |
| V2 | The final visible component can attribute earlier measured quantities at the same location | 🔧 reporting convention | The dated orthophoto supports final component labels. Earlier surfaces have cloud colour and height states. | A historical allocation may be read as evidence the component already existed | Use the earlier dated evidence for construction stage and review visibility separately for each survey |
| V3 | Native imagery plus local height and texture identifies candidate pavement components | 🟡 | The new candidate increased binary pavement overlap but also increased mean boundary error on existing holdouts. The distinction between main carriageway, other paving and raised surfaces still needs independent references. | Area by component, curb alignment and station attribution can be wrong even when geometry totals reconcile | Use the reserved blind point and boundary references and report class support before promotion |
| V4 | Public zero-shot aerial segmentation models (SegFly-Firefly, SegFormer on Semantic Drone Dataset labels) identify paved, gravel, soil and vegetation surfaces on this site when run at a few cm per pixel | 🔧 SegFly 2.5 cm selected for the final pipeline (2026-11-29); non-commercial licence | SegFly at 2.5 cm: pooled IoU 0.93 on the six November test sections (current model 0.74), November patch macro F1 0.59 vs 0.45 for the site-trained methods; January weak (phantom asphalt on winter gravel). Class mapping in `raven/surface_fusion.py`. SegFly is CC BY-NC-SA 4.0 and the SegFormer licence is unstated | Wrong material areas and review flags; commercial use not allowed | Independent blind labels; Bunte's approval; retrain on own labels before any commercial use |
| V5 | Visible material crossed with the flight height against EP/OKD (layer model L1, tolerances L4) identifies the construction stage; contradictions are review cells | 🔧 informational | Lookup in `surface_fusion.fuse`, tested in `tests/test_surface_fusion.py`. Paved-looking cells at the unbound-base top are treated as base (height veto). Never changes a billed quantity (T2) | Wrong stage labels where the layer build-up differs from L1 or the ~2 cm offset (L4) applies | Bunte's layer build-up and surface-course status |
| V6 | A rise into the asphalt band is asphalt only where that date's orthophoto shows pavement; elsewhere it is unbound base. Newly paved cells count the asphalt present at the end, including where gravel already sat in the band | 🔧 on (2026-11-29, site team confirmed Jan 2026 asphalt) | `scripts/validate_pavement_gate.py`: Jan 2025→Jan 2026 asphalt 2,934 → 2,274 m³ (660 m³ to base; 96 % of the kept asphalt is the north-west stretch visibly paved without markings in Jan 2026, confirmed by the site team); Jan 2026→Nov 2026 asphalt 10,175 → 10,358 m³ (−561 m³ unpaved gravel at asphalt level, +744 m³ laid over gravel already in the band). `layers.visible_pavement.enabled`; dates without an orthophoto (2025) are not gated | SegFly phantom asphalt on compacted gravel would stay asphalt (≈100 m³ outside the confirmed stretch in Jan 2026) | Review the kept asphalt areas; independent pavement labels |
| V7 | Road area built = paved in the dated orthophoto (0.25 m) with the piece's median height inside the asphalt layer; at / below design and built-before are decided per 10 m piece | 🔧 on — billed finished-road area since 2026-11-29 (height-only value kept as cross-check) | `raven/road_area.py`, tests in `tests/test_surface_fusion.py`. Jan 2026→Nov 2026: 34.1k m² new at design vs 34.9k m² from the 0.5 m engine (−2.3 %); Jan 2025→Jan 2026: 11.5k m² vs 7.3k m² (the engine loses 3.4k m² of the north-west stretch to per-cell striping). Closure: 495 m² of 13.8k m² built by Jan 2026 is counted new again in the next interval. 2025 has no orthophoto: existing road = inside the asphalt layer with unchanged height | Area of pieces at the 5 cm threshold swings (3/5/8 cm: 25.3k / 34.1k / 37.5k m²); piece edges | Bunte's contractual tolerance (B5) and surface-course status (L4) |
| V8 | White lane markings in the dated orthophoto mean the top asphalt course is laid (site team rule, 2026-11-29); yellow markings are temporary and do not count | 🔧 on | `raven/markings.py` (white top-hat, elongated components), decided over 30 m of road. Controls at 0.5 % cover: 3 % of the confirmed-unmarked Jan 2026 north-west pieces called marked, 99 % of the same pieces marked in Nov 2026. Nov: 19.0k of 38.8k m² new road marked; unmarked road (paths, ramps) is decided by height with the 5 cm tolerance | Snow edges and white curbs in January (≈ 0.6k m²) | Independent marking labels |

## 7. Billing

| ID | Assumption | Status | Evidence | If wrong | How to resolve |
|---|---|---|---|---|---|
| B1 | Billing items are the typical road-building ones (earthworks, base, asphalt, curbs, manholes, gullies, topsoil) | 🔴 | We haven't seen Bunte's list | We build the wrong items | Bunte: bill of quantities (Leistungsverzeichnis, ideally GAEB) |
| B2 | Grid volume comparison is contractually acceptable | 🔴 | See top risks | | |
| B3 | Three flights = two billing intervals | 🔧 | Closure check shows intervals must not be skipped | — | Bunte: billing periods |
| B4 | Bunte's reference quantities are ground truth | 🟡 | They have their own measurement error | Our "error" partly theirs | Ask how they were measured |
| B5 | Accuracy target ±5 % | 🟡 | Guess | Wrong success criterion | Bunte: tolerance for billing |
| B6 | All work on the site is Bunte's (single contractor) | 🟡 | Unknown | Billing other contractors' work | Bunte: scope boundaries |

## 8. Tooling and data handling

| ID | Assumption | Status | Notes |
|---|---|---|---|
| T1 | External APIs may be used **for testing** | 🔧 decided 2026-11-28 | The team has OpenAI credits. The data is Bunte's and was given to us as confidential, so: send only small crops or derived numbers, never the full orthophoto or point clouds; get Bunte's OK before any external API is used in the final pipeline or demo; keep a local fallback for every external step |
| T2 | Quantities never come from a language or vision model | 🔧 | Models only configure, check, explain or flag; every billed number comes from the height-vs-design engine |
| T3 | Training runs on the remote NVIDIA box, exploration on the Mac | 🔧 | Same `environment.yml`; torch installed per platform |

---

## Questions for Bunte (derived from the open items)

1. **Bill of quantities** (Leistungsverzeichnis / GAEB) and the **reference quantities**, per item and interval → B1, B4, L3, L6
2. **Road layer build-up** (layer types and thicknesses, per cross-section type) → L1, L2
3. Is the **asphalt surface course** laid on the new road as of 05.11.2026? → L4
4. **Contractual measurement rules** and **billing tolerance** → B2, B5
5. **Drainage plan** (manhole, gully, inlet positions; pipe runs) and **retention basin / ditch designs** → D3, O2, O3
6. **Soil conditions**, preload/surcharge, settlement, soil replacement → L5, M2
7. Current **design versions** and change orders; is the **bridge** in scope; other contractors on site? → D1, D2, D4, B6
8. **Orthophotos for 2025-01 and 2026-01**; Propeller **accuracy / GCP report**; height datum → O1, A2, A3
9. Permission to send **image crops or quantities to external AI APIs** → T1
