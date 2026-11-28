---
tags: [hackathon, drones, computer-vision, johann-bunte, roadmap]
challenge: Eyes in the Sky – Johann Bunte
event: 2026-11-27 to 2026-11-29
submission: 2026-11-29 13:00
demo_day: 2026-11-29 14:00
---

# 🛰️ Eyes in the Sky – Hackathon Roadmap

> [!quote] Mission
> Turn drone flights over a road site into **numbers a site manager can bill**.
> What was built and moved between two flights, and what can be billed?

---

## 🎯 What wins

**Jury looks at:**
1. **Accuracy** of counts, lengths, volumes (vs. Bunte's reference quantities)
2. **Reliable comparison** between flights
3. **Quantities ready for billing**
4. **Value for site management**

**Our winning slide** (everything we build feeds this):

| Billing item | Unit | Flight A | Flight B | Δ | Reference | Error |
|---|---|---|---|---|---|---|
| Manholes | pcs | | | | | |
| Drains / gullies | pcs | | | | | |
| Curb | m | | | | | |
| Earthworks cut/fill | m³ | | | | | |

**+ a map showing where every number comes from** (evidence = trust = billable).

---

## 🧭 Strategy in 5 rules

1. **Understand the data before writing solution code.** First 2–3 h = exploration (`data_explore.md`).
2. **End-to-end before accurate.** Ugly pipeline from 2 flights → report by **Sat 14:00**.
3. **Measure against the reference all the time.** An `eval` script runs after every change.
4. **Counts + volumes + report = MVP.** Curbs and LLM text are stretch goals.
5. **Every number has evidence and an uncertainty.** A site manager won't bill a number they can't check.

---

## 🧱 Scope

| Priority | Component | Approach (v0) | Owner |
|---|---|---|---|
| **MVP 1** | Count manholes + drains | Tile ortho → zero-shot pre-label → hand-correct → fine-tune YOLO → SAHI sliced inference → georeference → dedup | CV lead |
| **MVP 2** | Volume change | DSM(B) − DSM(A) inside work polygons → cut/fill m³, mask machines/vehicles | Geo / point cloud |
| **MVP 3** | Change between flights | Match objects by position (radius ~0.5–1 m) → new / removed / unchanged | CV lead |
| **MVP 4** | Billing report | Excel + PDF + interactive map, per billing item, with evidence crops | Full-stack / domain |
| **MVP 5** | Evaluation | Script: our quantities vs. reference → error table | Data |
| Stretch | Curb length | DSM height-step (~10–15 cm) + ortho segmentation → skeleton → polyline → m | Geo + CV |
| Stretch | Progress % per area, LLM summary, more classes | Only once the MVP is accurate | anyone |

---

## 🏁 Milestones

| # | When | Milestone | Done when… |
|---|---|---|---|
| **M0** | Fri 16:00 | **Questions answered** | All "must clarify" questions below answered by Bunte |
| **M1** | Fri 18:00 | **Data understood** | `explore/REPORT.md` written: formats, CRS, GSD, alignment, reference items |
| **M2** | Fri 23:00 | **First signal** | Labels for ≥150 objects · first DSM difference map · report template |
| **M3** | **Sat 14:00** | **✅ End-to-end v0** | 2 flights in → quantities + change + report + map out (any accuracy) |
| **M4** | Sat 22:00 | **Accuracy pass** | Eval vs. reference; largest error source found + fixed; counts ≥90% correct |
| **M5** | Sun 07:00 | **🧊 Feature freeze** | Only bug fixes after this |
| **M6** | Sun 09:00 | **Demo locked** | Demo runs from precomputed outputs; backup video recorded |
| **M7** | Sun 12:30 | **📦 Submitted** | Repo, README, video, one-pager, dataset (if permitted) |
| **M8** | Sun 14:00 | **🎤 Demo Day** | — |

---

## ❓ Must clarify BEFORE development (ask Bunte, Fri afternoon)

### Data
- [ ] **Do we get processed orthophotos + DSM/point clouds, or raw drone images?** (Raw → hours of photogrammetry; changes the whole plan)
- [ ] How many flights, which dates? Which pairs should be compared?
- [ ] Coordinate system (EPSG)? Ground sampling distance (cm/px)?
- [ ] Are flights georeferenced with ground control points (GCPs)? Are they aligned to each other?
- [ ] Point clouds classified (ground / non-ground)? DSM or DTM provided?
- [ ] Any CAD / design plan (DXF, LandXML) or site boundary / work-area polygons?

### Reference quantities
- [ ] Which quantities exist (counts, lengths, volumes)? For which flight interval?
- [ ] Format (Excel, PDF, CSV)? With locations or only totals?
- [ ] How were they measured (surveyor, manual Aufmaß)? How accurate are *they*?
- [ ] Will the jury evaluate on **hidden data / a held-out flight**? Do they run our pipeline live?

### Billing
- [ ] Which billing items (LV positions) matter most? Units?
- [ ] What accuracy is "good enough" to bill (e.g. ±2–5 %)?
- [ ] Example of a real quantity report / Aufmaß sheet? What format does the site manager want?
- [ ] Who reads the report (site manager, accounting, client)?

### Rules & legal
- [ ] **May we publish the data as an open dataset (Hugging Face)?** Real site, so we need explicit permission. Anonymise? Subset only?
- [ ] Can we use cloud GPUs / external APIs (LLMs) with this data?

### Team-internal (5 min, before coding)
- [ ] Roles and owners per milestone confirmed
- [ ] Shared repo, branch rule (`main` always runs), one shared `config.yaml` for paths
- [ ] Where does the data live (remote GPU path), who uploads, how long the transfer takes
- [ ] Sync every 3 h: done / blocked / next

---

## 💻 Remote GPU setup

- [ ] GPU box access tested by **everyone** (SSH keys, VPN if needed)
- [ ] `tmux` for long jobs (training, processing) so they survive disconnects
- [ ] One conda/venv env, `requirements.txt` committed
- [ ] **Data transfer early:** orthophotos/point clouds can be many GB, so start uploading immediately (`rsync -avP`)
- [ ] Jupyter / VS Code Remote-SSH for exploration; port-forward for dashboard (`ssh -L 8501:localhost:8501`)
- [ ] Check GPU: `nvidia-smi`, `python -c "import torch; print(torch.cuda.is_available())"`
- [ ] **The demo must not depend on the remote GPU.** Precompute results, demo from laptop

---

## 👥 Roles

| Role | Owns | Name |
|---|---|---|
| **CV lead** | Detection, tiling, georeferencing, object change matching | Danish |
| **Geo / point cloud** | Ingest, alignment, DSM differencing, volumes, curbs | |
| **Data / full-stack** | Eval script, report generation, map dashboard | |
| **Domain + pitch** | Billing mapping, report format, pitch, one-pager, video | |

---

## 📦 Deliverables

- [ ] Quantities from flight data (counts, lengths, volumes)
- [ ] Change between two flights
- [ ] Quantity report for site management & billing (Excel + PDF + map)
- [ ] 5-min pitch with live demo
- [ ] Demo video (backup for live demo too)
- [ ] Repo + README (setup, how to run, results table)
- [ ] One-pager
- [ ] Open dataset on Hugging Face (**only with Bunte's permission**) + dataset card

---

## 🎤 Pitch outline (5 min)

1. **Problem** (30 s): quantities judged by gut feeling or slow manual work → billing delays, disputes
2. **Live demo** (2 min): load two flights → map with detected objects + volume heatmap → report pops out
3. **How it works** (1 min): detect → measure → compare → bill, with evidence for every number
4. **Accuracy** (1 min): the error table vs. Bunte's reference ← strongest slide
5. **Next steps with Bunte** (30 s): every flight → automatic monthly Aufmaß

---

## ⚠️ Risks & fallbacks

| Risk | Fallback |
|---|---|
| Raw images only, no ortho/DSM | Check if Bunte has processed outputs; else OpenDroneMap (GPU) on a subset, start immediately |
| Flights misaligned | Co-register on stable areas (phase correlation / ICP); report residual error |
| Too few manhole examples to train | Zero-shot + hand-labelled + augmentation; or template matching (round covers) |
| Volumes distorted by machines/stockpiles | Mask vehicles; only compute inside agreed work polygons |
| Remote GPU down / slow | Small model, run inference on laptop; precomputed results for demo |
| Curbs too hard | Drop to stretch, or semi-automatic (click start/end, auto-trace) |
| Live demo fails | Backup video, recorded Sunday morning |

---

## 📝 Log
- **2026-11-27**: On site. Exploration starts with `data_explore.md`.
