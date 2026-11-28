# Eyes in the Sky

**Partner:** Johann Bunte · **Robot:** none, recorded drone flights · 3 teams × up to 5

Turn drone flights over a road site into numbers a site manager can bill.

## Why it matters

On Johann Bunte's road and infrastructure sites, progress and quantities are often judged by gut feeling or slow manual evaluation. Drones capture the site in minutes; reliable numbers are the missing step.

## Your mission

Work out what was built and moved between two flights and what can be billed. One way: detect and count elements such as drains and manholes in the orthophoto and compare point clouds for volumes. Or surprise us.

## Deliverables

1. Quantities from the flight data, e.g. counts, lengths or volumes
2. The change between two flights
3. A quantity report for site management and billing

## What the jury may look at

Accuracy of counts, lengths and volumes · reliable comparison between flights · quantities ready for billing · value for site management

## The site

The relocation of the county road K158 (project 24-0698), a corridor of about 2.8 × 2.8 km, flown at three dates.

![K158 orthophoto, 05.11.2026](preview_2026-11-05.jpg)

## Data

| File | Date | Details |
|---|---|---|
| `pointclouds/K158_2025-01-22.laz` | 22.01.2025 | 142 M points, ~26 pts/m², RGB, 1.2 GB |
| `pointclouds/K158_2026-01-15.laz` | 15.01.2026 | 143 M points, ~27 pts/m², RGB, 1.1 GB |
| `pointclouds/K158_2026-11-05.laz` | 05.11.2026 | 108 M points, ~15 pts/m², RGB, 1.0 GB, larger area |
| `orthophotos/K158_2026-11-05.tif` | 05.11.2026 | GeoTIFF, 2.5 cm/px, 110,984 × 113,547 px, 8.2 GB |
| `design/K158N-DGM-EP-V31.xml` | design | LandXML 1.2, design surface `EP` (TIN + breaklines) |
| `design/K158N-DGM-OKD-V2.xml` | design | LandXML 1.2, design surface `OKD` (TIN + breaklines) |

- **Coordinates:** ETRS89 / UTM zone 32N (EPSG:25832), metres
- **Point clouds:** LAS 1.4, point format 7 (XYZ, RGB, GPS time)
- **Orthophoto:** BigTIFF, RGBA, tiled with 8 zoom levels, so QGIS and rasterio open it quickly and read parts without loading the whole file. It shows the latest state; for change between dates, use the point clouds.
- **Design models:** exported from RIB Civil, two design surfaces of the new road
- **Reference quantities** from Johann Bunte for checking your numbers: *coming*

Download only what you need:

```bash
hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir hackathon-2026 --include "challenges/eyes-in-the-sky/design/*" "challenges/eyes-in-the-sky/pointclouds/K158_2026-*"
```

## Tools that help

- Point clouds: [PDAL](https://pdal.io), [laspy](https://laspy.readthedocs.io), [CloudCompare](https://www.cloudcompare.org) (M3C2 for change between dates)
- Orthophotos: [QGIS](https://qgis.org), [rasterio](https://rasterio.readthedocs.io)
- LandXML: QGIS plugins, or read the `Pnts` / `Faces` of each `Surface` yourself
- A GPU helps for detection models; bring one or use a cloud service

## Know-how that helps

Computer vision, point clouds, photogrammetry, GIS, LLMs. Surveying or construction background welcome.

**Special prize:** pitch your solution to Johann Bunte once more and take it further together.
