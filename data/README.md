# Data directory

**No data ships with this repository.** The raw ERP dataset used in the paper
contains commercially sensitive records from a wholesale supplier and cannot
be published. To run the pipeline, place your own ERP export here:

```
data/
├── train/operations_for_high_waste_goods.csv
└── test/operations_for_high_waste_goods.csv
```

The train/test split is by date (`config.py`: train 2019-12-16 … 2025-03-02,
test 2025-03-03 … 2026-04-11); adjust the constants in `config.py` to match
your own data range. The two CSVs may also be one export split by those dates.

## Expected schema

One row per ERP operation (a single physical action logged when it occurred):

| Column | Type | Meaning |
|---|---|---|
| `Time` | datetime | Timestamp of the operation (date part is used) |
| `GoodID` | int | Product identifier |
| `Name` | str | Product name (metadata passthrough) |
| `Country` | str | Country of origin (used for country-level supply features) |
| `Category` | str | Product category (e.g. fruits, vegetables, nuts, herbs) |
| `Subcategory` | str | Product subcategory (grouping level for the Kaplan-Meier curves) |
| `OperType` | int | Operation type code (see below) |
| `Sign` | int | +1 / -1 stock direction (outbound operations such as sales and waste carry Sign = -1) |
| `Quantity` | float | Quantity moved by the operation; positive for all operation types except stock-taking, where the signed adjustment lives in Quantity itself |
| `PriceIn` | float | Purchase price (deliveries) |
| `PriceOut` | float | Sale price (sales) |
| `Discount` | float | Discount amount on the operation |

Operation type codes (`config.py`, as used in the supplier's ERP export):

| Code | Meaning |
|---|---|
| 1 | Delivery |
| 2 | Sale |
| 3 | Waste (the prediction target) |
| 4 | Stock-taking |
| 7 | Transfer in |
| 8 | Transfer out |
| 11 | Write-off |
| 15 | Consignment |

## External data

- **Weather**: fetched automatically by `features/fetch_weather.py` from the
  public Open-Meteo archive API (no API key required). The coordinates in
  that script are an anonymized placeholder (Sofia, Bulgaria) — the paper's
  results used the supplier's actual warehouse location, withheld for
  anonymity. Set `WAREHOUSE_LAT` / `WAREHOUSE_LON` to your own location.
- **Holidays**: the Bulgarian national/religious/economic calendar is generated
  by `features/build_holidays.py` with no external inputs (Orthodox Easter via
  Meeus' Julian-calendar algorithm plus the 13-day Julian-to-Gregorian offset).
