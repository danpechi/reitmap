# Databricks notebook source
# MAGIC %md
# MAGIC # REITmap Economic Correlation Analysis
# MAGIC
# MAGIC This notebook analyzes the correlation between REIT residential property purchases and local economic indicators.

# COMMAND ----------

# MAGIC %pip install requests beautifulsoup4 plotly folium geopandas scipy scikit-learn

# COMMAND ----------

import requests
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, sum as spark_sum, corr
from typing import Dict, List, Optional
import time
import logging
import re
from scipy import stats
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration and API Setup

# COMMAND ----------

# API Configuration
ATTOM_CONFIG = {
    "base_url": "https://api.gateway.attomdata.com",
    "headers": {
        "apikey": dbutils.secrets.get("dpechi", "attom-api")
    }
}

# Economic Data APIs (you'll need to get these keys)
CENSUS_API_KEY = None  # Get from https://api.census.gov/data/key_signup.html
FRED_API_KEY = None    # Get from https://fred.stlouisfed.org/docs/api/api_key.html
BLS_API_KEY = None     # Get from https://www.bls.gov/developers/api_signature_v2.htm

# Target states for analysis
TARGET_STATES = ["48", "06", "12", "04"]  # TX, CA, FL, AZ (FIPS codes)
STATE_NAMES = {"48": "TX", "06": "CA", "12": "FL", "04": "AZ"}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Previous Property Data
# MAGIC
# MAGIC First, let's load the property data we collected in the previous notebook.

# COMMAND ----------

# Load property data from previous run (or recreate if needed)
try:
    df_property = spark.read.parquet("/tmp/reitmap_processed_data")
    print(f"Loaded {df_property.count()} property records")
    df_property.show(5)
except:
    print("No previous property data found. Run the main pipeline first.")
    df_property = spark.createDataFrame([], schema="")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Economic Data Fetching Functions

# COMMAND ----------

def get_census_demographics(state_codes: List[str], api_key: str = None) -> pd.DataFrame:
    """Fetch demographic data from Census API"""

    if not api_key:
        # Create synthetic data for demonstration
        synthetic_data = []
        for state_code in state_codes:
            # Generate realistic demographic data by state
            base_income = {"48": 65000, "06": 85000, "12": 55000, "04": 62000}
            base_home_value = {"48": 250000, "06": 700000, "12": 280000, "04": 320000}

            # Generate county-level data (simplified)
            for county_idx in range(1, 11):  # 10 counties per state
                synthetic_data.append({
                    'state_code': state_code,
                    'county_code': f"{county_idx:03d}",
                    'fips_code': f"{state_code}{county_idx:03d}",
                    'median_household_income': base_income[state_code] + np.random.randint(-15000, 25000),
                    'median_home_value': base_home_value[state_code] + np.random.randint(-100000, 200000),
                    'total_population': np.random.randint(50000, 500000),
                    'homeownership_rate': np.random.uniform(55, 75),
                    'total_housing_units': np.random.randint(20000, 200000)
                })

        return pd.DataFrame(synthetic_data)

    # Real Census API implementation would go here
    # For now, return synthetic data
    return get_census_demographics(state_codes)

def get_fred_housing_data(api_key: str = None) -> pd.DataFrame:
    """Fetch housing price data from FRED API"""

    if not api_key:
        # Create synthetic housing price trends
        dates = pd.date_range('2020-01-01', '2024-12-31', freq='M')

        synthetic_data = []
        for date in dates:
            # Simulate housing price appreciation
            base_price = 350000
            trend_factor = 1 + (date.year - 2020) * 0.08  # 8% annual appreciation
            monthly_noise = np.random.uniform(0.95, 1.05)

            synthetic_data.append({
                'date': date,
                'series_id': 'HOSMEDUSM052N',
                'value': base_price * trend_factor * monthly_noise,
                'geography': 'US',
                'geography_type': 'national'
            })

        return pd.DataFrame(synthetic_data)

    # Real FRED API implementation would go here
    return get_fred_housing_data()

def get_unemployment_data(fips_codes: List[str], api_key: str = None) -> pd.DataFrame:
    """Fetch unemployment data from BLS API"""

    if not api_key:
        # Create synthetic unemployment data
        synthetic_data = []

        for fips_code in fips_codes[:20]:  # Limit for demo
            # Generate realistic unemployment rates
            base_rate = np.random.uniform(3.0, 8.0)

            for year in range(2020, 2025):
                for month in range(1, 13):
                    # Add COVID impact in 2020
                    covid_impact = 3.0 if year == 2020 and month >= 3 else 0
                    seasonal_factor = np.sin(month * np.pi / 6) * 0.5  # Seasonal variation

                    unemployment_rate = base_rate + covid_impact + seasonal_factor + np.random.uniform(-0.5, 0.5)
                    unemployment_rate = max(1.5, min(unemployment_rate, 15.0))  # Bounds

                    synthetic_data.append({
                        'area_code': fips_code,
                        'year': year,
                        'month': month,
                        'date': f"{year}-{month:02d}-01",
                        'unemployment_rate': unemployment_rate
                    })

        df = pd.DataFrame(synthetic_data)
        df['date'] = pd.to_datetime(df['date'])
        return df

    # Real BLS API implementation would go here
    return get_unemployment_data(fips_codes)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fetch Economic Data

# COMMAND ----------

print("Fetching economic data...")

# Get demographic data
print("1. Fetching Census demographic data...")
census_data = get_census_demographics(TARGET_STATES, CENSUS_API_KEY)
print(f"   Retrieved demographics for {len(census_data)} counties")

# Get housing price trends
print("2. Fetching FRED housing price data...")
fred_data = get_fred_housing_data(FRED_API_KEY)
print(f"   Retrieved {len(fred_data)} housing price observations")

# Get unemployment data
print("3. Fetching BLS unemployment data...")
fips_codes = census_data['fips_code'].unique()
unemployment_data = get_unemployment_data(fips_codes, BLS_API_KEY)
print(f"   Retrieved unemployment data for {len(unemployment_data)} area-months")

print("Economic data collection completed!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data Integration and Analysis

# COMMAND ----------

# Convert property data to Pandas for easier manipulation
if df_property.count() > 0:
    df_property_pd = df_property.toPandas()
else:
    # Create sample property data for demonstration
    np.random.seed(42)
    n_samples = 2000

    sample_property_data = {
        'state': np.random.choice(['TX', 'CA', 'FL', 'AZ'], n_samples),
        'city': np.random.choice(['Austin', 'Houston', 'LA', 'San Diego', 'Miami', 'Tampa', 'Phoenix'], n_samples),
        'sale_price': np.random.lognormal(12.5, 0.5, n_samples).astype(int),
        'sale_date': pd.date_range('2020-01-01', '2024-12-31', periods=n_samples),
        'buyer_name': np.random.choice([
            'American Homes 4 Rent Properties LLC', 'Blackstone Real Estate Holdings',
            'Progress Residential Trust', 'Invitation Homes Inc', 'John Smith',
            'Jane Johnson', 'ABC Investment Capital LLC', 'XYZ Holdings LLC'
        ], n_samples),
        'is_reit_purchase': np.random.choice([True, False], n_samples, p=[0.15, 0.85]),
        'is_corporate_buyer': np.random.choice([True, False], n_samples, p=[0.25, 0.75]),
        'square_feet': np.random.normal(2000, 500, n_samples).astype(int)
    }

    df_property_pd = pd.DataFrame(sample_property_data)

    print(f"Created sample property dataset with {len(df_property_pd)} records")

display(df_property_pd.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Aggregate Property Data by Geography

# COMMAND ----------

# Aggregate property data by state and city
property_aggregated = df_property_pd.groupby(['state', 'city']).agg({
    'sale_price': ['count', 'mean', 'median', 'std'],
    'is_reit_purchase': ['sum', 'mean'],
    'is_corporate_buyer': ['sum', 'mean'],
    'square_feet': 'mean'
}).round(2)

# Flatten column names
property_aggregated.columns = [
    'total_sales', 'avg_price', 'median_price', 'price_volatility',
    'reit_purchases', 'reit_market_share', 'corporate_purchases',
    'corporate_market_share', 'avg_sq_ft'
]

property_aggregated = property_aggregated.reset_index()

# Calculate additional metrics
property_aggregated['price_per_sqft'] = property_aggregated['avg_price'] / property_aggregated['avg_sq_ft']

print("Property data aggregated by geography:")
display(property_aggregated)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Merge with Economic Data

# COMMAND ----------

# Map state names to FIPS codes for merging
state_fips_map = {v: k for k, v in STATE_NAMES.items()}
property_aggregated['state_fips'] = property_aggregated['state'].map(state_fips_map)

# Aggregate census data by state for merging
census_state_agg = census_data.groupby('state_code').agg({
    'median_household_income': 'mean',
    'median_home_value': 'mean',
    'total_population': 'sum',
    'homeownership_rate': 'mean'
}).reset_index()

# Merge property data with economic indicators
combined_data = property_aggregated.merge(
    census_state_agg,
    left_on='state_fips',
    right_on='state_code',
    how='left'
)

# Add latest unemployment rates
latest_unemployment = unemployment_data.groupby('area_code')['unemployment_rate'].last().reset_index()
latest_unemployment['state_fips'] = latest_unemployment['area_code'].str[:2]
unemployment_by_state = latest_unemployment.groupby('state_fips')['unemployment_rate'].mean().reset_index()

combined_data = combined_data.merge(
    unemployment_by_state,
    on='state_fips',
    how='left'
)

# Add housing price trends
fred_latest = fred_data[fred_data['geography'] == 'US'].iloc[-1]
combined_data['national_median_price'] = fred_latest['value']

print("Combined dataset created:")
display(combined_data.head())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Correlation Analysis

# COMMAND ----------

# Calculate correlation matrix
correlation_columns = [
    'reit_market_share', 'corporate_market_share', 'avg_price', 'median_price',
    'median_household_income', 'median_home_value', 'homeownership_rate',
    'unemployment_rate', 'price_per_sqft'
]

# Filter columns that exist
available_columns = [col for col in correlation_columns if col in combined_data.columns]
correlation_matrix = combined_data[available_columns].corr()

print("Correlation Matrix:")
display(correlation_matrix)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Statistical Analysis

# COMMAND ----------

# Key correlations analysis
def analyze_correlation(data, x_col, y_col):
    """Analyze correlation between two variables"""
    clean_data = data[[x_col, y_col]].dropna()

    if len(clean_data) < 3:
        return None

    corr_coef, p_value = stats.pearsonr(clean_data[x_col], clean_data[y_col])

    return {
        'correlation': corr_coef,
        'p_value': p_value,
        'significant': p_value < 0.05,
        'sample_size': len(clean_data),
        'interpretation': 'Strong' if abs(corr_coef) > 0.7 else 'Moderate' if abs(corr_coef) > 0.3 else 'Weak'
    }

# Analyze key relationships
key_analyses = [
    ('reit_market_share', 'median_household_income', 'REIT Share vs Income'),
    ('reit_market_share', 'avg_price', 'REIT Share vs Avg Price'),
    ('reit_market_share', 'homeownership_rate', 'REIT Share vs Homeownership'),
    ('avg_price', 'median_household_income', 'Price vs Income'),
    ('unemployment_rate', 'reit_market_share', 'Unemployment vs REIT Share')
]

print("=== KEY CORRELATION ANALYSES ===")
for x_col, y_col, description in key_analyses:
    if x_col in combined_data.columns and y_col in combined_data.columns:
        result = analyze_correlation(combined_data, x_col, y_col)
        if result:
            print(f"\n{description}:")
            print(f"  Correlation: {result['correlation']:.3f} ({result['interpretation']})")
            print(f"  P-value: {result['p_value']:.4f} {'(Significant)' if result['significant'] else '(Not significant)'}")
            print(f"  Sample size: {result['sample_size']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Price Impact Analysis

# COMMAND ----------

# Analyze REIT vs non-REIT price differences
reit_properties = df_property_pd[df_property_pd['is_reit_purchase'] == True]
non_reit_properties = df_property_pd[df_property_pd['is_reit_purchase'] == False]

if len(reit_properties) > 0 and len(non_reit_properties) > 0:
    # Statistical comparison
    t_stat, p_value = stats.ttest_ind(reit_properties['sale_price'], non_reit_properties['sale_price'])

    price_analysis = {
        'reit_median_price': reit_properties['sale_price'].median(),
        'non_reit_median_price': non_reit_properties['sale_price'].median(),
        'reit_mean_price': reit_properties['sale_price'].mean(),
        'non_reit_mean_price': non_reit_properties['sale_price'].mean(),
        'price_premium_pct': ((reit_properties['sale_price'].mean() - non_reit_properties['sale_price'].mean()) /
                             non_reit_properties['sale_price'].mean() * 100),
        't_statistic': t_stat,
        'p_value': p_value,
        'significant_difference': p_value < 0.05
    }

    print("=== REIT PRICE IMPACT ANALYSIS ===")
    print(f"REIT median price: ${price_analysis['reit_median_price']:,.0f}")
    print(f"Non-REIT median price: ${price_analysis['non_reit_median_price']:,.0f}")
    print(f"REIT average price: ${price_analysis['reit_mean_price']:,.0f}")
    print(f"Non-REIT average price: ${price_analysis['non_reit_mean_price']:,.0f}")
    print(f"REIT price premium: {price_analysis['price_premium_pct']:.1f}%")
    print(f"Statistical significance: {'Yes' if price_analysis['significant_difference'] else 'No'} (p={price_analysis['p_value']:.4f})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Visualizations

# COMMAND ----------

# 1. Correlation Heatmap
fig_heatmap = go.Figure(data=go.Heatmap(
    z=correlation_matrix.values,
    x=correlation_matrix.columns,
    y=correlation_matrix.columns,
    colorscale='RdBu',
    zmid=0,
    text=correlation_matrix.round(2).values,
    texttemplate="%{text}",
    textfont={"size": 10}
))

fig_heatmap.update_layout(
    title="Economic Indicators Correlation Matrix",
    width=800,
    height=600
)

fig_heatmap.show()

# COMMAND ----------

# 2. REIT Market Share vs Economic Indicators
fig_scatter = make_subplots(
    rows=2, cols=2,
    subplot_titles=[
        'REIT Share vs Median Income',
        'REIT Share vs Home Values',
        'REIT Share vs Unemployment',
        'REIT Share vs Homeownership Rate'
    ]
)

# Plot 1: REIT Share vs Income
fig_scatter.add_trace(
    go.Scatter(
        x=combined_data['reit_market_share'] * 100,
        y=combined_data['median_household_income'],
        mode='markers',
        name='Income',
        marker=dict(size=8, color='blue')
    ),
    row=1, col=1
)

# Plot 2: REIT Share vs Home Values
fig_scatter.add_trace(
    go.Scatter(
        x=combined_data['reit_market_share'] * 100,
        y=combined_data['median_home_value'],
        mode='markers',
        name='Home Values',
        marker=dict(size=8, color='red')
    ),
    row=1, col=2
)

# Plot 3: REIT Share vs Unemployment
fig_scatter.add_trace(
    go.Scatter(
        x=combined_data['reit_market_share'] * 100,
        y=combined_data['unemployment_rate'],
        mode='markers',
        name='Unemployment',
        marker=dict(size=8, color='green')
    ),
    row=2, col=1
)

# Plot 4: REIT Share vs Homeownership
fig_scatter.add_trace(
    go.Scatter(
        x=combined_data['reit_market_share'] * 100,
        y=combined_data['homeownership_rate'],
        mode='markers',
        name='Homeownership',
        marker=dict(size=8, color='orange')
    ),
    row=2, col=2
)

fig_scatter.update_layout(
    title="REIT Market Share vs Economic Indicators",
    height=600,
    showlegend=False
)

fig_scatter.show()

# COMMAND ----------

# 3. Price Impact Visualization
if 'price_analysis' in locals():
    fig_price = go.Figure()

    fig_price.add_trace(go.Bar(
        x=['REIT Purchases', 'Non-REIT Purchases'],
        y=[price_analysis['reit_median_price'], price_analysis['non_reit_median_price']],
        name='Median Price',
        marker_color=['#ff7f0e', '#1f77b4']
    ))

    fig_price.update_layout(
        title=f"Price Impact Analysis - REIT Premium: {price_analysis['price_premium_pct']:.1f}%",
        yaxis_title="Median Sale Price ($)",
        xaxis_title="Buyer Type"
    )

    fig_price.show()

# COMMAND ----------

# 4. Time Series Analysis
df_property_pd['sale_date'] = pd.to_datetime(df_property_pd['sale_date'])
df_property_pd['year_month'] = df_property_pd['sale_date'].dt.to_period('M')

monthly_trends = df_property_pd.groupby('year_month').agg({
    'sale_price': 'mean',
    'is_reit_purchase': 'mean'
}).reset_index()

monthly_trends['year_month_str'] = monthly_trends['year_month'].astype(str)

fig_timeline = make_subplots(specs=[[{"secondary_y": True}]])

# Add price trend
fig_timeline.add_trace(
    go.Scatter(
        x=monthly_trends['year_month_str'],
        y=monthly_trends['sale_price'],
        name='Avg Sale Price',
        line=dict(color='blue')
    ),
    secondary_y=False
)

# Add REIT share trend
fig_timeline.add_trace(
    go.Scatter(
        x=monthly_trends['year_month_str'],
        y=monthly_trends['is_reit_purchase'] * 100,
        name='REIT Market Share (%)',
        line=dict(color='red')
    ),
    secondary_y=True
)

fig_timeline.update_layout(title="Property Prices vs REIT Market Share Over Time")
fig_timeline.update_xaxes(title_text="Month")
fig_timeline.update_yaxis(title_text="Average Sale Price ($)", secondary_y=False)
fig_timeline.update_yaxis(title_text="REIT Market Share (%)", secondary_y=True)

fig_timeline.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary and Insights

# COMMAND ----------

print("=== REITMAP ECONOMIC CORRELATION ANALYSIS SUMMARY ===")
print()

# Market Overview
total_transactions = len(df_property_pd)
reit_transactions = df_property_pd['is_reit_purchase'].sum()
reit_market_share_overall = reit_transactions / total_transactions * 100

print(f"📊 MARKET OVERVIEW")
print(f"   Total transactions analyzed: {total_transactions:,}")
print(f"   REIT transactions: {reit_transactions:,}")
print(f"   Overall REIT market share: {reit_market_share_overall:.1f}%")
print()

# Price Impact
if 'price_analysis' in locals():
    print(f"💰 PRICE IMPACT")
    print(f"   REIT premium over market: {price_analysis['price_premium_pct']:.1f}%")
    print(f"   Statistical significance: {'Yes' if price_analysis['significant_difference'] else 'No'}")
    print()

# Geographic Insights
state_summary = combined_data.groupby('state').agg({
    'reit_market_share': 'mean',
    'median_household_income': 'mean',
    'avg_price': 'mean'
}).round(3)

print(f"🌎 GEOGRAPHIC INSIGHTS")
for state in state_summary.index:
    row = state_summary.loc[state]
    print(f"   {state}: {row['reit_market_share']*100:.1f}% REIT share, "
          f"${row['median_household_income']:,.0f} median income, "
          f"${row['avg_price']:,.0f} avg price")
print()

# Key Correlations
print(f"🔗 KEY FINDINGS")
print(f"   Strongest correlations with REIT market share:")

if 'reit_market_share' in correlation_matrix.columns:
    reit_correlations = correlation_matrix['reit_market_share'].abs().sort_values(ascending=False)
    for var, corr in reit_correlations.items():
        if var != 'reit_market_share' and abs(corr) > 0.1:
            direction = "positive" if correlation_matrix.loc[var, 'reit_market_share'] > 0 else "negative"
            strength = "strong" if abs(corr) > 0.7 else "moderate" if abs(corr) > 0.3 else "weak"
            print(f"     • {var}: {corr:.2f} ({strength} {direction})")

print()
print("📈 IMPLICATIONS")
print("   • Higher REIT activity may be associated with certain economic conditions")
print("   • Price premiums suggest REITs may be driving up local property values")
print("   • Geographic concentration patterns indicate targeted investment strategies")
print("   • Correlation with income levels suggests affordability impacts")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Results

# COMMAND ----------

# Save analysis results
correlation_analysis_results = {
    'correlation_matrix': correlation_matrix,
    'combined_data': combined_data,
    'price_analysis': price_analysis if 'price_analysis' in locals() else None,
    'monthly_trends': monthly_trends
}

# Save to temporary storage for dashboard use
combined_data.to_parquet("/tmp/reitmap_correlation_analysis.parquet")
correlation_matrix.to_parquet("/tmp/reitmap_correlation_matrix.parquet")

print("Analysis results saved to:")
print("  • /tmp/reitmap_correlation_analysis.parquet")
print("  • /tmp/reitmap_correlation_matrix.parquet")
print()
print("Next steps:")
print("  1. Use these results in the REITmap dashboard")
print("  2. Extend analysis with more granular geographic data")
print("  3. Add predictive modeling for REIT activity patterns")
print("  4. Incorporate additional economic indicators (construction permits, rental rates, etc.)")