# Databricks notebook source
# MAGIC %md
# MAGIC # REITmap - Databricks Pipeline
# MAGIC
# MAGIC This notebook runs the REITmap pipeline in Databricks using the ATTOM API.

# COMMAND ----------

# MAGIC %pip install requests beautifulsoup4 plotly folium geopandas

# COMMAND ----------

import requests
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, sum as spark_sum
from typing import Dict, List, Optional
import time
from dataclasses import dataclass
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# ATTOM API Configuration
ATTOM_CONFIG = {
    "base_url": "https://api.gateway.attomdata.com",
    "headers": {
        "apikey": dbutils.secrets.get("dpechi", "attom-api")
    }
}

# Target states for analysis
TARGET_STATES = ["CA", "TX", "FL", "AZ", "GA", "NC", "WA", "CO"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Property Data Classes

# COMMAND ----------

@dataclass
class PropertyRecord:
    """Standard property record structure"""
    address: str
    city: str
    state: str
    zip_code: str
    sale_date: str
    sale_price: float
    buyer_name: str
    seller_name: str
    property_type: str
    square_feet: Optional[float] = None
    bedrooms: Optional[int] = None
    bathrooms: Optional[float] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None

# COMMAND ----------

# MAGIC %md
# MAGIC ## ATTOM Data Fetcher

# COMMAND ----------

class AttomDataFetcher:
    """ATTOM Data API client for property transaction data"""

    def __init__(self):
        self.base_url = ATTOM_CONFIG["base_url"]
        self.headers = ATTOM_CONFIG["headers"]
        self.session = requests.Session()
        self.session.headers.update({
            'Accept': 'application/json',
            **self.headers
        })
        logger.info("Initialized ATTOM Data fetcher")

    def get_sales_data(self, state: str, city: Optional[str] = None,
                      start_date: str = "2023-01-01",
                      end_date: str = "2024-12-31",
                      page_size: int = 1000) -> List[PropertyRecord]:
        """Fetch sales data for residential properties"""

        endpoint = f"{self.base_url}/propertyapi/v1.0.0/sales/detail"

        params = {
            'state': state,
            'propertytype': 'SFR',  # Single Family Residential
            'saleSearchDate': f"{start_date},{end_date}",
            'pagesize': page_size
        }

        if city:
            params['city'] = city

        try:
            logger.info(f"Fetching data for {state}" + (f", {city}" if city else ""))
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()

            data = response.json()
            properties = []

            for sale in data.get('sale', []):
                property_info = sale.get('property', {})
                address_info = property_info.get('address', {})

                # Extract location data
                location = property_info.get('location', {})

                record = PropertyRecord(
                    address=address_info.get('line1', ''),
                    city=address_info.get('locality', ''),
                    state=address_info.get('countrySubd', ''),
                    zip_code=address_info.get('postal1', ''),
                    sale_date=sale.get('saleSearchDate', ''),
                    sale_price=float(sale.get('amount', {}).get('saleamt', 0)),
                    buyer_name=sale.get('buyer', {}).get('name1full', ''),
                    seller_name=sale.get('seller', {}).get('name1full', ''),
                    property_type='SFR',
                    square_feet=property_info.get('building', {}).get('size', {}).get('livingsize', None),
                    bedrooms=property_info.get('building', {}).get('rooms', {}).get('beds', None),
                    bathrooms=property_info.get('building', {}).get('rooms', {}).get('bathstotal', None),
                    latitude=location.get('latitude', None),
                    longitude=location.get('longitude', None)
                )
                properties.append(record)

            logger.info(f"Fetched {len(properties)} property records for {state}")
            return properties

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching data from ATTOM: {e}")
            return []

# COMMAND ----------

# MAGIC %md
# MAGIC ## REIT Mapper

# COMMAND ----------

class REITMapper:
    """Maps buyer names to REITs"""

    def __init__(self):
        self.reit_database = self._build_reit_database()
        self.name_patterns = self._build_name_patterns()

    def _build_reit_database(self) -> Dict[str, dict]:
        """Build database of major residential REITs and their subsidiaries"""

        return {
            'AMH': {
                'name': 'American Homes 4 Rent',
                'sector': 'Single Family Rental',
                'subsidiaries': ['American Homes 4 Rent', 'AH4R', 'AMH'],
                'aliases': ['American Homes for Rent', 'AH4R Holdings']
            },
            'IVT': {
                'name': 'Invitation Homes',
                'sector': 'Single Family Rental',
                'subsidiaries': ['Invitation Homes', 'Blackstone', 'Starwood Waypoint'],
                'aliases': ['Invitation Homes Inc', 'Blackstone Real Estate']
            },
            'EQR': {
                'name': 'Equity Residential',
                'sector': 'Multifamily',
                'subsidiaries': ['Equity Residential', 'EQR'],
                'aliases': ['Equity Residential Properties Trust']
            },
            'AVB': {
                'name': 'AvalonBay Communities',
                'sector': 'Multifamily',
                'subsidiaries': ['AvalonBay', 'Avalon Communities'],
                'aliases': ['AvalonBay Communities Inc']
            },
            'UDR': {
                'name': 'UDR Inc',
                'sector': 'Multifamily',
                'subsidiaries': ['UDR', 'United Dominion Realty'],
                'aliases': ['United Dominion Realty Trust']
            },
            'PROGRESS': {
                'name': 'Progress Residential',
                'sector': 'Single Family Rental',
                'subsidiaries': ['Progress Residential', 'Progress Capital'],
                'aliases': ['Progress Residential Holdings']
            },
            'TRICON': {
                'name': 'Tricon Residential',
                'sector': 'Single Family Rental',
                'subsidiaries': ['Tricon', 'Tricon Capital'],
                'aliases': ['Tricon Residential Inc']
            }
        }

    def _build_name_patterns(self) -> Dict[str, str]:
        """Build regex patterns for matching buyer names to REITs"""
        patterns = {}

        for ticker, reit_info in self.reit_database.items():
            all_names = ([reit_info['name']] +
                        reit_info['subsidiaries'] +
                        reit_info['aliases'])

            pattern_parts = []
            for name in all_names:
                escaped = re.escape(name.lower())
                pattern_parts.append(escaped)

            pattern = '|'.join(pattern_parts)
            patterns[ticker] = f"({pattern})"

        return patterns

    def identify_reit_buyer(self, buyer_name: str) -> Optional[str]:
        """Identify if a buyer name matches a known REIT"""
        if not buyer_name:
            return None

        buyer_clean = buyer_name.lower().strip()
        buyer_clean = re.sub(r'\b(llc|inc|corp|ltd|lp|company|co|properties|prop|realty|real estate|holdings|trust|reit)\b',
                           '', buyer_clean).strip()

        for ticker, pattern in self.name_patterns.items():
            if re.search(pattern, buyer_clean):
                return ticker

        # Check for institutional investor patterns
        institutional_patterns = [
            r'\binvestment\b', r'\bcapital\b', r'\bfund\b', r'\bpartners\b',
            r'\bholdings\b', r'\basset\b.*\bmanagement\b'
        ]

        for pattern in institutional_patterns:
            if re.search(pattern, buyer_clean):
                return 'INSTITUTIONAL'

        return None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Pipeline Execution

# COMMAND ----------

# Initialize components
fetcher = AttomDataFetcher()
mapper = REITMapper()

# Test with a single state first
test_state = "TX"
print(f"Fetching sample data for {test_state}...")

# Fetch data
raw_records = fetcher.get_sales_data(test_state, page_size=500)

if raw_records:
    # Convert to DataFrame
    df_raw = pd.DataFrame([record.__dict__ for record in raw_records])

    print(f"Fetched {len(df_raw)} records")
    print("\nSample data:")
    display(df_raw.head())
else:
    print("No data fetched - check API key and connectivity")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Process Data for REIT Identification

# COMMAND ----------

if 'df_raw' in locals() and not df_raw.empty:
    # Add REIT identification
    df_raw['reit_ticker'] = df_raw['buyer_name'].apply(mapper.identify_reit_buyer)

    # Add REIT information
    def get_reit_info(ticker):
        if ticker and ticker in mapper.reit_database:
            return mapper.reit_database[ticker]['name']
        return None

    df_raw['reit_name'] = df_raw['reit_ticker'].apply(get_reit_info)
    df_raw['is_reit_purchase'] = df_raw['reit_ticker'].notna()

    # Add analysis flags
    df_raw['is_corporate_buyer'] = df_raw['buyer_name'].str.contains(
        r'\bllc\b|\bcorp\b|\binc\b|\bltd\b|\bcompany\b|\bco\b',
        case=False, na=False
    )

    print("Data processing completed!")
    print(f"Total purchases: {len(df_raw)}")
    print(f"REIT purchases: {df_raw['is_reit_purchase'].sum()}")
    print(f"Corporate purchases: {df_raw['is_corporate_buyer'].sum()}")

    display(df_raw[['buyer_name', 'reit_ticker', 'reit_name', 'sale_price', 'is_reit_purchase']].head(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Convert to Spark DataFrame

# COMMAND ----------

if 'df_raw' in locals() and not df_raw.empty:
    # Convert to Spark DataFrame
    df_spark = spark.createDataFrame(df_raw)

    # Cache for performance
    df_spark.cache()

    print("Created Spark DataFrame")
    print(f"Total records: {df_spark.count()}")

    # Show schema
    df_spark.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Spark Analysis

# COMMAND ----------

if 'df_spark' in locals():
    # Basic statistics
    total_purchases = df_spark.count()
    reit_purchases = df_spark.filter(col("is_reit_purchase") == True).count()

    print(f"=== REIT Analysis Results ===")
    print(f"Total purchases: {total_purchases:,}")
    print(f"REIT purchases: {reit_purchases:,}")
    print(f"REIT market share: {reit_purchases/total_purchases*100:.1f}%")

    # REIT summary by ticker
    reit_summary = df_spark.filter(col("is_reit_purchase") == True) \
                           .groupBy("reit_ticker", "reit_name") \
                           .agg(
                               count("*").alias("num_purchases"),
                               spark_sum("sale_price").alias("total_value"),
                               avg("sale_price").alias("avg_price")
                           ) \
                           .orderBy(col("num_purchases").desc())

    print("\n=== REIT Activity Summary ===")
    reit_summary.show()

    # Price analysis
    price_stats = df_spark.groupBy("is_reit_purchase") \
                          .agg(
                              count("*").alias("count"),
                              avg("sale_price").alias("avg_price"),
                              expr("percentile_approx(sale_price, 0.5)").alias("median_price")
                          )

    print("\n=== Price Analysis ===")
    price_stats.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Results

# COMMAND ----------

if 'df_spark' in locals():
    # Save to Delta table
    output_path = "/tmp/reitmap_processed_data"

    df_spark.write \
           .mode("overwrite") \
           .option("overwriteSchema", "true") \
           .parquet(output_path)

    print(f"Saved processed data to {output_path}")

    # Create a summary table
    summary_stats = df_spark.groupBy("state", "city") \
                           .agg(
                               count("*").alias("total_purchases"),
                               spark_sum(col("is_reit_purchase").cast("int")).alias("reit_purchases"),
                               avg("sale_price").alias("avg_price")
                           ) \
                           .withColumn("reit_share_pct",
                                     (col("reit_purchases") / col("total_purchases") * 100).cast("decimal(5,2)"))

    print("\n=== Geographic Summary ===")
    summary_stats.orderBy(col("reit_purchases").desc()).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Visualization Setup

# COMMAND ----------

if 'df_raw' in locals() and not df_raw.empty:
    import plotly.express as px
    import plotly.graph_objects as go

    # REIT vs Non-REIT pie chart
    reit_counts = df_raw['is_reit_purchase'].value_counts()

    fig_pie = px.pie(
        values=reit_counts.values,
        names=['Non-REIT', 'REIT'],
        title='Property Purchases: REIT vs Non-REIT'
    )

    fig_pie.show()

    # Price distribution
    fig_box = px.box(
        df_raw,
        x='is_reit_purchase',
        y='sale_price',
        title='Sale Price Distribution by Buyer Type'
    )

    fig_box.show()

    # Geographic map (if coordinates available)
    geo_df = df_raw.dropna(subset=['latitude', 'longitude'])

    if not geo_df.empty:
        fig_map = px.scatter_mapbox(
            geo_df.head(200),  # Limit for performance
            lat='latitude',
            lon='longitude',
            color='is_reit_purchase',
            size='sale_price',
            hover_data=['buyer_name', 'sale_price', 'city'],
            mapbox_style='open-street-map',
            title='Property Purchases by Location',
            zoom=6
        )

        fig_map.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Next Steps
# MAGIC
# MAGIC 1. **Scale Up**: Process multiple states in parallel
# MAGIC 2. **Automation**: Set up scheduled jobs for regular data updates
# MAGIC 3. **Advanced Analytics**: Add time series analysis and predictive modeling
# MAGIC 4. **Dashboard**: Deploy interactive dashboard for stakeholders
# MAGIC 5. **Data Quality**: Add validation and cleansing rules