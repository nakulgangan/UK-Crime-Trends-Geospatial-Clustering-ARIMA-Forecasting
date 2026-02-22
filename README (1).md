# 🔍 UK Crime Trends Research — MSc Dissertation

> **MSc Geographic Data Science · University of Liverpool · September 2024**

End-to-end geospatial data science pipeline: from API ingestion to spatial clustering and ARIMA forecasting across 36 months of national crime records for England & Wales.

---

## 📌 Project Overview

This dissertation project investigates spatial and temporal patterns in UK crime data using machine learning clustering and time-series forecasting. Python ETL pipelines were built to automate data collection, cleaning, and analysis across 9 major UK cities.

### Research Questions
1. Are there identifiable spatial clusters of cities with similar crime profiles?
2. Which cities represent statistical outliers in the national crime landscape?
3. Can ARIMA models reliably forecast near-term crime rate trends?

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Data Ingestion** | Police.UK API · ONS API · Python `requests` |
| **ETL Pipeline** | Python · pandas · geopandas |
| **Spatial Clustering** | scikit-learn K-Means, DBSCAN |
| **Time Series** | statsmodels ARIMA |
| **Visualisation** | Folium (hotspot maps) · matplotlib · Chart.js |
| **Geospatial** | geopandas · shapely · pyproj |

---

## 📊 Methodology

### 1. ETL Pipeline
```python
# Simplified example of API ingestion
import requests, pandas as pd

def fetch_police_data(lat, lng, date):
    url = f"https://data.police.uk/api/crimes-at-location"
    r = requests.get(url, params={"lat": lat, "lng": lng, "date": date})
    return pd.DataFrame(r.json())

# Fetch 36 months across 9 city centroids
records = []
for city, coords in CITIES.items():
    for month in date_range:
        df = fetch_police_data(*coords, month)
        df['city'] = city
        records.append(df)

master_df = pd.concat(records)
```

### 2. K-Means Clustering
- **Features**: monthly crime rate (per 10k), category proportions, year-on-year trend, deprivation index
- **K=4** selected via elbow method and silhouette score (optimal = 0.62)
- Cities grouped into: Metro Core, Stable Suburbs, Coastal Transition, Outlier

### 3. DBSCAN Outlier Detection
- **eps=0.3, min_samples=2** in normalised feature space
- Bradford identified as a regional outlier (noise point) — high deprivation, rising trend

### 4. ARIMA Forecasting
- `ARIMA(2,1,2)` fitted on national monthly crime rate series
- 95% confidence intervals computed
- Seasonal decomposition reveals consistent July–August peaks (+8–12%)

---

## 🗺️ Cluster Results

| Cluster | Cities | Profile |
|---------|--------|---------|
| A — Metro Core | London, Birmingham, Manchester | High volume, diverse categories |
| B — Stable Suburbs | Leeds, Bristol, Sheffield | Low rate, low volatility |
| C — Outlier | **Bradford** | Rising trend, high deprivation |
| D — Coastal Transition | Liverpool, Newcastle | Mixed; post-industrial recovery |

---

## 📁 File Structure

```
02_uk_crime_trends/
├── index.html              # Interactive dashboard
├── README.md               # Project documentation
├── notebooks/
│   ├── 01_etl_pipeline.py  # Data ingestion & cleaning
│   ├── 02_clustering.py    # K-Means & DBSCAN
│   └── 03_arima_forecast.py# Time series forecasting
├── data/
│   └── sample_crime_data.csv
└── maps/
    └── (Folium hotspot map outputs)
```

---

## 🚀 How to Run

```bash
# Install dependencies
pip install pandas geopandas scikit-learn statsmodels folium requests matplotlib

# Run ETL pipeline
python notebooks/01_etl_pipeline.py

# Run clustering
python notebooks/02_clustering.py

# Run ARIMA forecast
python notebooks/03_arima_forecast.py
```

---

## 📚 Data Sources

- **Police.UK API**: `https://data.police.uk/api/`
- **ONS API**: Demographics, LSOA boundaries
- **English Indices of Deprivation**: MHCLG

---

## 👤 Author

**Nakul Gangan**  
MSc Geographic Data Science — University of Liverpool  
[LinkedIn](https://linkedin.com/in/nakulgangan066207104) | nakulgangan@gmail.com
