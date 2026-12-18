"""Shared paths and constants for the El Niño & Malaysian palm oil project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
REPORTS = ROOT / "reports"

# Raw files exactly as collected (see docs/data_sources.md for provenance).
RAW_FILES = {
    "mpob_state_monthly": RAW / "mpob_state_monthly_2000_2026.csv",
    "mpob_summary_monthly": RAW / "mpob_summary_monthly.csv",
    "noaa_oni": RAW / "noaa_oni.csv",
    "fred_palm_oil_price": RAW / "fred_PPOILUSDM.csv",
    "weather_era5_point_monthly": RAW / "weather_era5_point_monthly.csv",
    # Kept only to document why it was rejected (model switch in 2017).
    "weather_openmeteo_bestmatch_region": RAW / "openmeteo_weather_region_monthly.csv",
}

# MPOB reporting entities. "Other states" = Perlis, Penang, Melaka (MPOB grouping).
STATES = {
    "JOHOR": ("JHR", "Johor", "PM"),
    "KEDAH": ("KDH", "Kedah", "PM"),
    "KELANTAN": ("KTN", "Kelantan", "PM"),
    "NEGERI SEMBILAN": ("NSN", "Negeri Sembilan", "PM"),
    "PAHANG": ("PHG", "Pahang", "PM"),
    "PERAK": ("PRK", "Perak", "PM"),
    "SELANGOR": ("SGR", "Selangor", "PM"),
    "TERENGGANU": ("TRG", "Terengganu", "PM"),
    "OTHER STATES": ("OTH", "Other states (PM)", "PM"),
    "SABAH": ("SBH", "Sabah", "SBH"),
    "SARAWAK": ("SWK", "Sarawak", "SWK"),
}
AGGREGATES = {
    "P. MALAYSIA": ("PM", "Peninsular Malaysia"),
    "SABAH/SARAWAK": ("EM", "Sabah & Sarawak"),
    "MALAYSIA": ("MY", "Malaysia"),
}

# Water balance (agronomic convention for oil palm, monthly bucket model):
# potential evapotranspiration ~150 mm/month, soil available-water reserve 200 mm.
ETP_MM_PER_MONTH = 150.0
SOIL_RESERVE_MM = 200.0

# Hari Raya Aidilfitri (Eid al-Fitr), first day, Malaysia. Harvesting slows during
# Ramadan and stops for several days around Eid; the date moves ~11 days earlier
# each year, so it shifts output between calendar months. Dates are the public
# holiday in Malaysia (±1 day where moon sighting differed). 2000 had two.
EID_AL_FITR = [
    "2000-01-08", "2000-12-27", "2001-12-16", "2002-12-06", "2003-11-25",
    "2004-11-14", "2005-11-03", "2006-10-24", "2007-10-13", "2008-10-01",
    "2009-09-20", "2010-09-10", "2011-08-31", "2012-08-19", "2013-08-08",
    "2014-07-28", "2015-07-17", "2016-07-06", "2017-06-25", "2018-06-15",
    "2019-06-05", "2020-05-24", "2021-05-13", "2022-05-02", "2023-04-22",
    "2024-04-10", "2025-03-31", "2026-03-20", "2027-03-10", "2028-02-27",
]
RAMADAN_DAYS = 29  # fasting days before Eid
EID_BREAK_DAYS = 7  # typical estate shutdown/slow-down around Eid

# NOAA ONI thresholds (anomaly, °C) for ENSO phase.
ONI_EL_NINO = 0.5
ONI_LA_NINA = -0.5
