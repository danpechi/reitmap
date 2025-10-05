"""
Configuration settings for REITmap
"""
import os
from pathlib import Path
from typing import List

# API Keys
# For Databricks - use dbutils.secrets
try:
    from pyspark.dbutils import DBUtils
    dbutils = DBUtils()
    ATTOM_API_KEY = dbutils.secrets.get("dpechi", "attom-api")
except:
    # Fallback to environment variables for local development
    ATTOM_API_KEY = os.getenv('ATTOM_API_KEY')

ZILLOW_API_KEY = os.getenv('ZILLOW_API_KEY')

# Data directories
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Create directories if they don't exist
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR]:
    dir_path.mkdir(exist_ok=True)

# Target states for analysis (major REIT activity states)
TARGET_STATES = [
    "CA",  # California
    "TX",  # Texas
    "FL",  # Florida
    "AZ",  # Arizona
    "GA",  # Georgia
    "NC",  # North Carolina
    "WA",  # Washington
    "CO",  # Colorado
    "NV",  # Nevada
    "UT",  # Utah
]

# Target cities for detailed analysis
TARGET_CITIES = {
    "CA": ["Los Angeles", "San Francisco", "San Diego", "Sacramento"],
    "TX": ["Austin", "Dallas", "Houston", "San Antonio"],
    "FL": ["Miami", "Tampa", "Orlando", "Jacksonville"],
    "AZ": ["Phoenix", "Tucson"],
    "GA": ["Atlanta"],
    "NC": ["Charlotte", "Raleigh"],
    "WA": ["Seattle"],
    "CO": ["Denver"],
    "NV": ["Las Vegas"],
    "UT": ["Salt Lake City"]
}

# Data processing settings
PRICE_THRESHOLD_MIN = 50000   # Minimum sale price to consider
PRICE_THRESHOLD_MAX = 5000000 # Maximum sale price to consider
DATE_RANGE_START = "2020-01-01"
DATE_RANGE_END = "2024-12-31"

# Visualization settings
MAP_CENTER_LAT = 39.8283
MAP_CENTER_LON = -98.5795
MAP_ZOOM = 4

# Database connection (for Databricks)
DATABRICKS_SERVER_HOSTNAME = os.getenv('DATABRICKS_SERVER_HOSTNAME')
DATABRICKS_HTTP_PATH = os.getenv('DATABRICKS_HTTP_PATH')
DATABRICKS_ACCESS_TOKEN = os.getenv('DATABRICKS_ACCESS_TOKEN')

# Spark configuration
SPARK_CONFIG = {
    "spark.sql.adaptive.enabled": "true",
    "spark.sql.adaptive.coalescePartitions.enabled": "true",
    "spark.sql.adaptive.skewJoin.enabled": "true",
    "spark.serializer": "org.apache.spark.serializer.KryoSerializer"
}