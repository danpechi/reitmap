"""
Economic data fetcher for Census, BLS, and FRED APIs
"""
import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
import logging
import time
from dataclasses import dataclass
import json

logger = logging.getLogger(__name__)

@dataclass
class EconomicIndicator:
    """Economic indicator data structure"""
    geography_id: str
    geography_name: str
    geography_type: str  # county, msa, zip, state
    indicator_type: str  # median_income, home_price, unemployment, etc.
    value: float
    year: int
    source: str  # census, bls, fred
    date_collected: str

class CensusDataFetcher:
    """US Census API client for demographic and economic data"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_url = "https://api.census.gov/data"
        self.session = requests.Session()

    def get_acs_data(self, variables: List[str], geography: str,
                     year: int = 2022, dataset: str = "acs5") -> pd.DataFrame:
        """
        Fetch American Community Survey data

        Common variables:
        - B19013_001E: Median household income
        - B25077_001E: Median home value
        - B08303_001E: Total commuters
        - B25003_001E: Total housing units
        """

        endpoint = f"{self.base_url}/{year}/{dataset}"

        params = {
            'get': ','.join(variables + ['NAME']),
            'for': geography
        }

        if self.api_key:
            params['key'] = self.api_key

        try:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()

            data = response.json()

            # Convert to DataFrame
            df = pd.DataFrame(data[1:], columns=data[0])

            # Clean up data types
            for var in variables:
                df[var] = pd.to_numeric(df[var], errors='coerce')

            logger.info(f"Fetched {len(df)} records from Census ACS")
            return df

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching Census data: {e}")
            return pd.DataFrame()

    def get_county_demographics(self, state_codes: List[str], year: int = 2022) -> pd.DataFrame:
        """Get key demographic indicators by county"""

        variables = [
            'B19013_001E',  # Median household income
            'B25077_001E',  # Median home value
            'B25003_001E',  # Total housing units
            'B25003_002E',  # Owner-occupied housing units
            'B25003_003E',  # Renter-occupied housing units
            'B01003_001E',  # Total population
            'B08303_001E'   # Total commuters
        ]

        all_data = []

        for state_code in state_codes:
            geography = f"county:*&in=state:{state_code}"
            df = self.get_acs_data(variables, geography, year)
            if not df.empty:
                all_data.append(df)
                time.sleep(0.5)  # Rate limiting

        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)

            # Rename columns for clarity
            column_mapping = {
                'B19013_001E': 'median_household_income',
                'B25077_001E': 'median_home_value',
                'B25003_001E': 'total_housing_units',
                'B25003_002E': 'owner_occupied_units',
                'B25003_003E': 'renter_occupied_units',
                'B01003_001E': 'total_population',
                'B08303_001E': 'total_commuters',
                'state': 'state_code',
                'county': 'county_code'
            }

            combined_df.rename(columns=column_mapping, inplace=True)

            # Calculate derived metrics
            combined_df['homeownership_rate'] = (
                combined_df['owner_occupied_units'] / combined_df['total_housing_units'] * 100
            )

            # Create geographic identifiers
            combined_df['fips_code'] = (
                combined_df['state_code'].astype(str).str.zfill(2) +
                combined_df['county_code'].astype(str).str.zfill(3)
            )

            return combined_df
        else:
            return pd.DataFrame()

class FREDDataFetcher:
    """Federal Reserve Economic Data (FRED) API client"""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.stlouisfed.org/fred"
        self.session = requests.Session()

    def get_series_data(self, series_id: str, start_date: str = "2020-01-01",
                       end_date: str = "2024-12-31") -> pd.DataFrame:
        """Fetch time series data for a specific FRED series"""

        endpoint = f"{self.base_url}/series/observations"

        params = {
            'series_id': series_id,
            'api_key': self.api_key,
            'file_type': 'json',
            'observation_start': start_date,
            'observation_end': end_date
        }

        try:
            response = self.session.get(endpoint, params=params)
            response.raise_for_status()

            data = response.json()
            observations = data.get('observations', [])

            if observations:
                df = pd.DataFrame(observations)
                df['date'] = pd.to_datetime(df['date'])
                df['value'] = pd.to_numeric(df['value'], errors='coerce')
                df['series_id'] = series_id

                return df
            else:
                return pd.DataFrame()

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching FRED data for {series_id}: {e}")
            return pd.DataFrame()

    def get_housing_price_index(self, msa_codes: List[str] = None) -> pd.DataFrame:
        """Get housing price index data for metro areas"""

        # Common housing price series
        national_series = [
            'HOSMEDUSM052N',  # Median Sales Price of Existing Homes
            'HPIPONM226S',    # House Price Index
            'MSPUS'           # Median Sales Price of Houses Sold
        ]

        all_data = []

        # Get national data
        for series_id in national_series:
            df = self.get_series_data(series_id)
            if not df.empty:
                df['geography'] = 'US'
                df['geography_type'] = 'national'
                all_data.append(df)
                time.sleep(0.5)

        # MSA-specific series (if codes provided)
        if msa_codes:
            for msa_code in msa_codes:
                # Try common MSA housing price series patterns
                msa_series = [
                    f"ATNHPIUS{msa_code}Q",  # All-Transactions House Price Index
                    f"MEDLISPRI{msa_code}"   # Median Listing Price
                ]

                for series_id in msa_series:
                    df = self.get_series_data(series_id)
                    if not df.empty:
                        df['geography'] = msa_code
                        df['geography_type'] = 'msa'
                        all_data.append(df)
                        time.sleep(0.5)

        if all_data:
            return pd.concat(all_data, ignore_index=True)
        else:
            return pd.DataFrame()

class BLSDataFetcher:
    """Bureau of Labor Statistics API client"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.base_url = "https://api.bls.gov/publicAPI/v2/timeseries/data"
        self.session = requests.Session()

    def get_unemployment_data(self, area_codes: List[str],
                            start_year: int = 2020, end_year: int = 2024) -> pd.DataFrame:
        """
        Get unemployment data for specific areas
        Area codes format: LAUCN + FIPS (e.g., LAUCN481530000000004 for unemployment rate)
        """

        # Construct series IDs for unemployment rates
        series_ids = []
        for area_code in area_codes:
            if area_code.startswith('LAUCN'):
                series_ids.append(area_code)
            else:
                # Assume it's a FIPS code and construct unemployment rate series
                series_ids.append(f"LAUCN{area_code}0000000004")

        headers = {'Content-type': 'application/json'}

        data = {
            'seriesid': series_ids,
            'startyear': str(start_year),
            'endyear': str(end_year),
            'registrationkey': self.api_key
        }

        try:
            response = self.session.post(self.base_url, data=json.dumps(data), headers=headers)
            response.raise_for_status()

            result = response.json()

            if result['status'] == 'REQUEST_SUCCEEDED':
                all_data = []

                for series in result['Results']['series']:
                    series_id = series['seriesID']

                    for item in series['data']:
                        all_data.append({
                            'series_id': series_id,
                            'year': int(item['year']),
                            'period': item['period'],
                            'value': float(item['value']) if item['value'] != '.' else np.nan,
                            'date': f"{item['year']}-{item['period'][1:]:0>2}-01"
                        })

                df = pd.DataFrame(all_data)
                df['date'] = pd.to_datetime(df['date'])

                # Extract area code from series ID
                df['area_code'] = df['series_id'].str.extract(r'LAUCN(\d+)0000000004')

                return df
            else:
                logger.error(f"BLS API error: {result['message']}")
                return pd.DataFrame()

        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching BLS data: {e}")
            return pd.DataFrame()

class EconomicDataPipeline:
    """Main pipeline for economic data ingestion"""

    def __init__(self, census_api_key: Optional[str] = None,
                 fred_api_key: Optional[str] = None,
                 bls_api_key: Optional[str] = None):
        self.census_fetcher = CensusDataFetcher(census_api_key)
        self.fred_fetcher = FREDDataFetcher(fred_api_key) if fred_api_key else None
        self.bls_fetcher = BLSDataFetcher(bls_api_key)

    def fetch_comprehensive_economic_data(self, state_codes: List[str],
                                        msa_codes: List[str] = None) -> Dict[str, pd.DataFrame]:
        """Fetch comprehensive economic data for analysis"""

        logger.info("Starting comprehensive economic data fetch...")

        results = {}

        # 1. Census demographic data
        logger.info("Fetching Census demographic data...")
        census_data = self.census_fetcher.get_county_demographics(state_codes)
        if not census_data.empty:
            results['census_demographics'] = census_data

        # 2. FRED housing data
        if self.fred_fetcher:
            logger.info("Fetching FRED housing price data...")
            housing_data = self.fred_fetcher.get_housing_price_index(msa_codes)
            if not housing_data.empty:
                results['fred_housing'] = housing_data

        # 3. BLS unemployment data
        logger.info("Fetching BLS unemployment data...")
        if not census_data.empty:
            # Use FIPS codes from census data
            fips_codes = census_data['fips_code'].unique()[:50]  # Limit for API
            unemployment_data = self.bls_fetcher.get_unemployment_data(fips_codes)
            if not unemployment_data.empty:
                results['bls_unemployment'] = unemployment_data

        logger.info(f"Economic data fetch completed. Retrieved {len(results)} datasets.")
        return results

if __name__ == "__main__":
    # Example usage
    pipeline = EconomicDataPipeline()

    # Test with Texas and Florida
    state_codes = ["48", "12"]  # TX, FL

    economic_data = pipeline.fetch_comprehensive_economic_data(state_codes)

    for dataset_name, df in economic_data.items():
        print(f"\n{dataset_name}: {len(df)} records")
        print(df.head())