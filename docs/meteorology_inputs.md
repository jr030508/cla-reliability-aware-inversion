# Meteorological and terrain inputs (GBHG / Copenhagen 1978-10-19)

## One meteorological event, two grids

The authors used the same meteorological observations, physical settings and vertical grid across scenarios. The horizontal grid dimensions and west boundary change. Coordinates are UTM 33N in km. There are 136 receptors in each scenario.

| Scenario | NX × NY | Spacing | Southwest corner | Northeast grid boundary |
|---|---|---|---|---|
| S1 | 20 × 20 | 0.5 | 341.58, 6174.61 | 351.58, 6184.61 |
| S2 and S3 | 25 × 25 | 0.5 | 339.08, 6174.61 | 351.58, 6187.11 |

The S2/S3 grid adds five columns to the west and five rows to the north. All specified source positions fall within the respective horizontal grid. A comparison with the S1 west boundary therefore measures a spatial subgroup difference only.

## Archived S1 field

| Property | Value |
|---|---|
| File | `CALMET01_shared.DAT` (2.4 MB) |
| Domain | 20 × 20 cells, 0.5 km spacing |
| Origin | X = 341.580 km, Y = 6174.610 km |
| UTM zone | 33 |
| Vertical layers | NZ = 3 |
| Period | 1978-10-19, IBHR = 0 → **IEHR = 23** (24 hourly steps) |
| Output step | NSECDT = 1200 s (20-min fields) |
| Version | CALMET 6.334, level 110421 |

The time window 12:00–16:00 falls within the archived record.

## File inventory

| File | Role |
|---|---|
| `CALMET_shared.INP` | CALMET control file, extracted verbatim from the "embedded control file" block of `CALMET01_shared.DAT` (1 113 records). It is the control file that produced the archived field. |
| `CALMET01_shared.DAT` | the CALMET wind/turbulence field itself (binary) |
| `CALMET_shared.LST` | CALMET listing; listing for the 20 × 20 run |
| `surf.dat`, `up2.dat` | surface and upper-air station data (1978-10-19) |
| `geo.dat`, `lu.dat` | CTG-processed geophysical (terrain/elevation) and land-use fields |
| `ctgproc.inp` | CTGPROC control file used to build `geo.dat` / `lu.dat` |
| `GBHG_terrain.tif` | terrain raster for the GBHG area (open with Surfer or any GIS) |
| `CALPUFF-s1/s2/s3.INP` | scenario templates, including the grid and receptor settings |

## Replaying archived simulations

The three compressed tables under data/simulated already contain the receptor time series. Use the archived configuration IDs to preserve the original draws. The generation seed was not fixed. Seed 42 controls dataset splitting. The S3 split indices and targets are in the V1.1.0 replay archive. Neither a new CALMET run nor a new random sample is required for statistical replay.

## Preparing an independent forward run

1. Use the S1 control file for S1. For S2/S3 start with [CALMET_S23_template.INP](../revision/CALMET_S23_template.INP). This is a derived control template for the authors' settings. It retains the same time step, station coordinates and meteorological options. The archived listing text after the final control group was excluded.
2. Configure local file paths. Use surf.dat and up2.dat for the same event. The archived geo.dat header describes 20 × 20 cells. Generate or supply geophysical fields on the 25 × 25 domain, including terrain and land-use coverage of the added cells, before running CALMET for S2/S3. Changing a binary header or extending it by zeros does not generate those fields.
3. Run CALMET separately for each domain. Inspect the output header, grid, vertical layers and time coverage. Point each CALPUFF template at its matching output. Resolve the old machine-specific paths. Use S1 rates and S2 geometry with the same configuration ID for S3. Retain the archived receptor order and extract twelve 20-minute intervals for each configuration.
4. Compare the regenerated receptor time series with the archived values by configuration, time and receptor. Archive the resolved controls, geophysical inputs, field checksums and model logs.

The 25 × 25 historical binary and run logs were not retained. The templates document the design. The original 25 × 25 geophysical input and identical historical numerical output have not been independently verified. The larger regional CTG source raster is not included.
