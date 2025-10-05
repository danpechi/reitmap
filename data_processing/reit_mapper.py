"""
REIT name mapping and identification logic
"""
import pandas as pd
import re
from typing import Dict, List, Set, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class REITInfo:
    """Information about a REIT"""
    ticker: str
    name: str
    sector: str
    subsidiaries: List[str]
    aliases: List[str]

class REITMapper:
    """Maps buyer names to REITs"""

    def __init__(self):
        self.reit_database = self._build_reit_database()
        self.name_patterns = self._build_name_patterns()

    def _build_reit_database(self) -> Dict[str, REITInfo]:
        """Build database of major residential REITs and their subsidiaries"""

        # Major residential REITs (as of 2024)
        reits = {
            'EXR': REITInfo(
                ticker='EXR',
                name='Extended Stay America',
                sector='Residential',
                subsidiaries=['Extended Stay America', 'ESA', 'Extended Stay'],
                aliases=['Extended Stay America Inc', 'ESA Management']
            ),
            'AMH': REITInfo(
                ticker='AMH',
                name='American Homes 4 Rent',
                sector='Single Family Rental',
                subsidiaries=['American Homes 4 Rent', 'AH4R', 'AMH'],
                aliases=['American Homes for Rent', 'AH4R Holdings']
            ),
            'SFR': REITInfo(
                ticker='SFR',
                name='Starwood Waypoint Homes',
                sector='Single Family Rental',
                subsidiaries=['Starwood Waypoint', 'Waypoint Homes', 'Starwood Capital'],
                aliases=['Starwood Waypoint Residential Trust']
            ),
            'IRT': REITInfo(
                ticker='IRT',
                name='Independence Realty Trust',
                sector='Multifamily',
                subsidiaries=['Independence Realty', 'IRT'],
                aliases=['Independence Realty Trust Inc']
            ),
            'EQR': REITInfo(
                ticker='EQR',
                name='Equity Residential',
                sector='Multifamily',
                subsidiaries=['Equity Residential', 'EQR'],
                aliases=['Equity Residential Properties Trust']
            ),
            'AVB': REITInfo(
                ticker='AVB',
                name='AvalonBay Communities',
                sector='Multifamily',
                subsidiaries=['AvalonBay', 'Avalon Communities'],
                aliases=['AvalonBay Communities Inc']
            ),
            'UDR': REITInfo(
                ticker='UDR',
                name='UDR Inc',
                sector='Multifamily',
                subsidiaries=['UDR', 'United Dominion Realty'],
                aliases=['United Dominion Realty Trust']
            ),
            'CPT': REITInfo(
                ticker='CPT',
                name='Camden Property Trust',
                sector='Multifamily',
                subsidiaries=['Camden', 'Camden Properties'],
                aliases=['Camden Property Trust']
            ),
            'MAA': REITInfo(
                ticker='MAA',
                name='Mid-America Apartment Communities',
                sector='Multifamily',
                subsidiaries=['Mid-America Apartment', 'MAA'],
                aliases=['Mid-America Apartment Communities Inc']
            ),
            'ESS': REITInfo(
                ticker='ESS',
                name='Essex Property Trust',
                sector='Multifamily',
                subsidiaries=['Essex', 'Essex Property'],
                aliases=['Essex Property Trust Inc']
            )
        }

        # Add major private equity firms that buy residential properties
        private_firms = {
            'BLACKSTONE': REITInfo(
                ticker='PRIVATE',
                name='Blackstone',
                sector='Private Equity',
                subsidiaries=['Blackstone', 'Invitation Homes', 'BXP'],
                aliases=['Blackstone Group', 'Invitation Homes Inc']
            ),
            'PROGRESS': REITInfo(
                ticker='PRIVATE',
                name='Progress Residential',
                sector='Single Family Rental',
                subsidiaries=['Progress Residential', 'Progress Capital'],
                aliases=['Progress Residential Holdings']
            ),
            'TRICON': REITInfo(
                ticker='TCN',
                name='Tricon Residential',
                sector='Single Family Rental',
                subsidiaries=['Tricon', 'Tricon Capital'],
                aliases=['Tricon Residential Inc']
            )
        }

        reits.update(private_firms)
        return reits

    def _build_name_patterns(self) -> Dict[str, str]:
        """Build regex patterns for matching buyer names to REITs"""

        patterns = {}

        for ticker, reit_info in self.reit_database.items():
            # Create patterns for each REIT
            all_names = ([reit_info.name] +
                        reit_info.subsidiaries +
                        reit_info.aliases)

            # Clean and create regex patterns
            pattern_parts = []
            for name in all_names:
                # Escape special regex characters and create flexible matching
                escaped = re.escape(name.lower())
                # Allow for variations like LLC, Inc, etc.
                pattern_parts.append(escaped)

            pattern = '|'.join(pattern_parts)
            patterns[ticker] = f"({pattern})"

        return patterns

    def identify_reit_buyer(self, buyer_name: str) -> Optional[str]:
        """Identify if a buyer name matches a known REIT"""

        if not buyer_name:
            return None

        buyer_clean = buyer_name.lower().strip()

        # Remove common corporate suffixes for better matching
        buyer_clean = re.sub(r'\b(llc|inc|corp|ltd|lp|company|co|properties|prop|realty|real estate|holdings|trust|reit)\b',
                           '', buyer_clean).strip()

        for ticker, pattern in self.name_patterns.items():
            if re.search(pattern, buyer_clean):
                return ticker

        # Check for institutional investor patterns
        institutional_patterns = [
            r'\binvestment\b',
            r'\bcapital\b',
            r'\bfund\b',
            r'\bpartners\b',
            r'\bholdings\b',
            r'\basset\b.*\bmanagement\b',
            r'\breal\s*estate\b.*\binvestment\b'
        ]

        for pattern in institutional_patterns:
            if re.search(pattern, buyer_clean):
                return 'INSTITUTIONAL'

        return None

    def process_property_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process property DataFrame and add REIT identification"""

        df_processed = df.copy()

        # Identify REIT buyers
        df_processed['reit_ticker'] = df_processed['buyer_name'].apply(
            self.identify_reit_buyer
        )

        # Add REIT information
        def get_reit_info(ticker):
            if ticker and ticker in self.reit_database:
                return self.reit_database[ticker].name
            return None

        df_processed['reit_name'] = df_processed['reit_ticker'].apply(get_reit_info)

        # Flag potential REIT purchases
        df_processed['is_reit_purchase'] = df_processed['reit_ticker'].notna()

        # Add analysis flags
        df_processed['is_cash_buyer'] = df_processed['buyer_name'].str.contains(
            r'\bcash\b|\ball cash\b', case=False, na=False
        )

        df_processed['is_corporate_buyer'] = df_processed['buyer_name'].str.contains(
            r'\bllc\b|\bcorp\b|\binc\b|\bltd\b|\bcompany\b|\bco\b',
            case=False, na=False
        )

        logger.info(f"Processed {len(df_processed)} records")
        logger.info(f"Found {df_processed['is_reit_purchase'].sum()} potential REIT purchases")

        return df_processed

    def get_reit_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate summary statistics for REIT activity"""

        reit_df = df[df['is_reit_purchase'] == True].copy()

        if reit_df.empty:
            return pd.DataFrame()

        summary = reit_df.groupby(['reit_ticker', 'reit_name']).agg({
            'sale_price': ['count', 'sum', 'mean', 'median'],
            'square_feet': 'mean',
            'state': lambda x: x.value_counts().to_dict()
        }).round(2)

        summary.columns = ['num_purchases', 'total_value', 'avg_price', 'median_price',
                          'avg_sq_ft', 'states']

        return summary.reset_index()

if __name__ == "__main__":
    # Example usage
    mapper = REITMapper()

    # Test with sample data
    test_data = pd.DataFrame({
        'buyer_name': [
            'American Homes 4 Rent Properties LLC',
            'Blackstone Real Estate Holdings',
            'Progress Residential Trust',
            'John Smith',
            'ABC Investment Capital LLC',
            'Equity Residential Properties'
        ],
        'sale_price': [450000, 520000, 380000, 300000, 410000, 620000],
        'state': ['CA', 'TX', 'FL', 'CA', 'AZ', 'WA']
    })

    processed = mapper.process_property_data(test_data)
    print(processed[['buyer_name', 'reit_ticker', 'reit_name', 'is_reit_purchase']])

    summary = mapper.get_reit_summary(processed)
    print("\nREIT Summary:")
    print(summary)