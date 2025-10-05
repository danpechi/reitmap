"""
Property data fetcher for residential properties from various APIs
"""
import requests
import pandas as pd
from typing import Dict, List, Optional
import time
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

class AttomDataFetcher:
    """ATTOM Data API client for property transaction data"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.gateway.attomdata.com"
        self.session = requests.Session()
        self.session.headers.update({
            'Accept': 'application/json',
            'apikey': self.api_key
        })
        logger.info("Initialized ATTOM Data fetcher with API key")

    def get_sales_data(self, state: str, city: Optional[str] = None,
                      start_date: str = "2023-01-01",
                      end_date: str = "2024-12-31") -> List[PropertyRecord]:
        """Fetch sales data for residential properties"""

        endpoint = f"{self.base_url}/propertyapi/v1.0.0/sales/detail"

        params = {
            'state': state,
            'propertytype': 'SFR',  # Single Family Residential
            'saleSearchDate': f"{start_date},{end_date}",
            'pagesize': 1000
        }

        if city:
            params['city'] = city

        try:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()

            data = response.json()
            properties = []

            for sale in data.get('sale', []):
                property_info = sale.get('property', {})
                address_info = property_info.get('address', {})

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
                    square_feet=property_info.get('lot', {}).get('lotSize1', None),
                    latitude=property_info.get('location', {}).get('latitude', None),
                    longitude=property_info.get('location', {}).get('longitude', None)
                )
                properties.append(record)

            logger.info(f"Fetched {len(properties)} property records for {state}")
            return properties

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching data from ATTOM: {e}")
            return []

class PublicRecordsFetcher:
    """Fetcher for publicly available property records"""

    def __init__(self):
        self.session = requests.Session()

    def get_county_records(self, county: str, state: str) -> List[PropertyRecord]:
        """
        Fetch property records from county public records
        This would need to be customized per county
        """
        # Placeholder - each county has different systems
        logger.info(f"Fetching records for {county}, {state}")
        return []

class DataIngestionPipeline:
    """Main pipeline for ingesting property data"""

    def __init__(self, attom_api_key: Optional[str] = None):
        self.attom_fetcher = AttomDataFetcher(attom_api_key) if attom_api_key else None
        self.public_fetcher = PublicRecordsFetcher()

    def fetch_residential_sales(self, states: List[str],
                              cities: Optional[List[str]] = None) -> pd.DataFrame:
        """Fetch residential sales data from all sources"""

        all_records = []

        if self.attom_fetcher:
            for state in states:
                if cities:
                    for city in cities:
                        records = self.attom_fetcher.get_sales_data(state, city)
                        all_records.extend(records)
                        time.sleep(1)  # Rate limiting
                else:
                    records = self.attom_fetcher.get_sales_data(state)
                    all_records.extend(records)
                    time.sleep(1)

        # Convert to DataFrame
        if all_records:
            df = pd.DataFrame([record.__dict__ for record in all_records])
            logger.info(f"Total records fetched: {len(df)}")
            return df
        else:
            logger.warning("No records fetched")
            return pd.DataFrame()

    def save_to_parquet(self, df: pd.DataFrame, filename: str):
        """Save DataFrame to parquet format"""
        df.to_parquet(f"../data/{filename}")
        logger.info(f"Saved {len(df)} records to {filename}")

if __name__ == "__main__":
    # Example usage
    pipeline = DataIngestionPipeline()

    # Test with a few states
    test_states = ["CA", "TX", "FL"]
    df = pipeline.fetch_residential_sales(test_states)

    if not df.empty:
        pipeline.save_to_parquet(df, "residential_sales_sample.parquet")