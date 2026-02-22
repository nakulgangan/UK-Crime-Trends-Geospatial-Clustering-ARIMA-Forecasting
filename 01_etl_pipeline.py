"""
UK Crime Trends Research - ETL Pipeline
MSc Geographic Data Science | University of Liverpool | 2024
Author: Nakul Gangan

Description:
    Fetches 36 months of crime data from Police.UK API and ONS API,
    cleans, normalises, and prepares data for spatial clustering and ARIMA analysis.
"""

import requests
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import time
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ─── CONFIG ────────────────────────────────────────────────────────────────────
CITIES = {
    "London":      (51.5074, -0.1278),
    "Birmingham":  (52.4862, -1.8904),
    "Manchester":  (53.4808, -2.2426),
    "Leeds":       (53.8008, -1.5491),
    "Bristol":     (51.4545, -2.5879),
    "Sheffield":   (53.3811, -1.4701),
    "Bradford":    (53.7960, -1.7594),
    "Liverpool":   (53.4084, -2.9916),
    "Newcastle":   (54.9783, -1.6178),
}

START_DATE = "2021-01"
END_DATE   = "2023-12"

POLICE_API = "https://data.police.uk/api"

# ─── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def generate_months(start: str, end: str) -> list[str]:
    """Generate list of YYYY-MM strings between start and end inclusive."""
    months = []
    current = datetime.strptime(start, "%Y-%m")
    end_dt  = datetime.strptime(end, "%Y-%m")
    while current <= end_dt:
        months.append(current.strftime("%Y-%m"))
        current += relativedelta(months=1)
    return months


def fetch_crimes_at_location(lat: float, lng: float, date: str) -> pd.DataFrame:
    """
    Fetch crimes from Police.UK API for a given lat/lng and month.
    Returns a DataFrame of crime records.
    """
    url = f"{POLICE_API}/crimes-at-location"
    params = {"lat": lat, "lng": lng, "date": date}

    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        data = r.json()
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        df["date"] = date
        return df
    except requests.exceptions.RequestException as e:
        logger.warning(f"API error for {lat},{lng} at {date}: {e}")
        return pd.DataFrame()


def clean_crime_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalise raw crime API response.
    - Extract nested location fields
    - Drop records missing coordinates
    - Standardise category names
    """
    if df.empty:
        return df

    # Extract nested location
    if "location" in df.columns:
        df["lat"]    = df["location"].apply(lambda x: float(x.get("latitude",  0)) if isinstance(x, dict) else None)
        df["lng"]    = df["location"].apply(lambda x: float(x.get("longitude", 0)) if isinstance(x, dict) else None)
        df["street"] = df["location"].apply(lambda x: x.get("street", {}).get("name", "") if isinstance(x, dict) else "")
        df.drop(columns=["location"], inplace=True)

    # Drop nulls
    df.dropna(subset=["lat", "lng"], inplace=True)
    df = df[df["lat"] != 0]

    # Standardise categories
    category_map = {
        "anti-social-behaviour":       "Anti-social Behaviour",
        "burglary":                    "Burglary",
        "robbery":                     "Robbery",
        "vehicle-crime":               "Vehicle Crime",
        "violent-crime":               "Violence & Sexual Offences",
        "theft-from-the-person":       "Theft",
        "shoplifting":                 "Theft",
        "drugs":                       "Drug Offences",
        "criminal-damage-arson":       "Criminal Damage",
        "other-crime":                 "Other",
        "other-theft":                 "Theft",
        "possession-of-weapons":       "Weapons",
        "public-order":                "Public Order",
        "bicycle-theft":               "Vehicle Crime",
    }
    if "category" in df.columns:
        df["category_clean"] = df["category"].map(category_map).fillna("Other")

    return df


# ─── MAIN ETL ──────────────────────────────────────────────────────────────────

def run_etl() -> pd.DataFrame:
    """
    Main ETL function: fetch, clean, and concatenate all city/month records.
    Returns a master DataFrame ready for analysis.
    """
    months = generate_months(START_DATE, END_DATE)
    all_records = []

    for city, (lat, lng) in CITIES.items():
        logger.info(f"Processing {city} ({len(months)} months)...")
        for month in months:
            raw = fetch_crimes_at_location(lat, lng, month)
            if not raw.empty:
                cleaned = clean_crime_df(raw)
                cleaned["city"] = city
                all_records.append(cleaned)
            time.sleep(0.2)  # Polite rate limiting

    if not all_records:
        logger.error("No records collected.")
        return pd.DataFrame()

    master = pd.concat(all_records, ignore_index=True)

    # Parse date
    master["year_month"] = pd.to_datetime(master["date"], format="%Y-%m")
    master["year"]  = master["year_month"].dt.year
    master["month"] = master["year_month"].dt.month

    logger.info(f"ETL complete. Total records: {len(master):,}")
    return master


def compute_monthly_rates(df: pd.DataFrame, population: dict) -> pd.DataFrame:
    """
    Compute monthly crime rate per 10,000 residents for each city.
    `population`: dict of city -> population (e.g., 2021 census)
    """
    counts = df.groupby(["city", "year_month"]).size().reset_index(name="crime_count")
    counts["population"] = counts["city"].map(population)
    counts["rate_per_10k"] = (counts["crime_count"] / counts["population"]) * 10000
    return counts


# ─── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    master_df = run_etl()

    # Save to CSV for downstream analysis
    master_df.to_csv("data/raw_crime_records.csv", index=False)
    logger.info("Saved to data/raw_crime_records.csv")

    # Compute rates
    POPULATION_2021 = {
        "London": 8799800, "Birmingham": 1144919, "Manchester": 553230,
        "Leeds": 812038, "Bristol": 472996, "Sheffield": 584853,
        "Bradford": 536986, "Liverpool": 498042, "Newcastle": 300196,
    }
    rates_df = compute_monthly_rates(master_df, POPULATION_2021)
    rates_df.to_csv("data/monthly_crime_rates.csv", index=False)
    logger.info("Saved monthly rates to data/monthly_crime_rates.csv")
