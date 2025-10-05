"""
Correlation analysis between REIT activity and economic indicators
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class REITEconomicCorrelationAnalyzer:
    """Analyze correlations between REIT activity and economic indicators"""

    def __init__(self):
        self.scaler = StandardScaler()

    def prepare_correlation_dataset(self,
                                  property_data: pd.DataFrame,
                                  economic_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Combine property and economic data for correlation analysis
        """
        logger.info("Preparing correlation dataset...")

        # Aggregate property data by county/MSA
        reit_summary = self._aggregate_reit_activity(property_data)

        # Combine with economic indicators
        combined_data = self._merge_economic_indicators(reit_summary, economic_data)

        logger.info(f"Created correlation dataset with {len(combined_data)} geographic areas")
        return combined_data

    def _aggregate_reit_activity(self, property_data: pd.DataFrame) -> pd.DataFrame:
        """Aggregate REIT activity metrics by geographic area"""

        # Create county FIPS if not available
        if 'county_fips' not in property_data.columns:
            # Try to derive from zip code or other geography
            property_data['county_fips'] = property_data.get('zip_code', '').str[:5]

        # Aggregate by county
        agg_metrics = property_data.groupby(['state', 'city']).agg({
            'sale_price': ['count', 'mean', 'median', 'std'],
            'is_reit_purchase': ['sum', 'mean'],
            'is_corporate_buyer': ['sum', 'mean'],
            'square_feet': 'mean'
        }).round(2)

        # Flatten column names
        agg_metrics.columns = [
            'total_sales', 'avg_price', 'median_price', 'price_volatility',
            'reit_purchases', 'reit_market_share', 'corporate_purchases',
            'corporate_market_share', 'avg_sq_ft'
        ]

        agg_metrics = agg_metrics.reset_index()

        # Calculate additional metrics
        agg_metrics['price_per_sqft'] = agg_metrics['avg_price'] / agg_metrics['avg_sq_ft']
        agg_metrics['reit_premium'] = 0  # Will calculate later with non-REIT comparison

        return agg_metrics

    def _merge_economic_indicators(self,
                                 reit_data: pd.DataFrame,
                                 economic_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge REIT data with economic indicators"""

        combined = reit_data.copy()

        # Add Census demographic data
        if 'census_demographics' in economic_data:
            census_df = economic_data['census_demographics']

            # Create matching keys (simplified - you may need more sophisticated matching)
            combined['state_name'] = combined['state']

            # For demo purposes, use state-level aggregation
            census_state = census_df.groupby('state_code').agg({
                'median_household_income': 'mean',
                'median_home_value': 'mean',
                'total_population': 'sum',
                'homeownership_rate': 'mean'
            }).reset_index()

            # Simple state code mapping (you'd want a more complete mapping)
            state_code_map = {
                'TX': '48', 'CA': '06', 'FL': '12', 'AZ': '04',
                'GA': '13', 'NC': '37', 'WA': '53', 'CO': '08'
            }

            combined['state_code'] = combined['state'].map(state_code_map)
            combined = combined.merge(census_state, on='state_code', how='left')

        # Add FRED housing data (national trends)
        if 'fred_housing' in economic_data:
            fred_df = economic_data['fred_housing']

            # Get latest housing price trends
            latest_data = fred_df[fred_df['geography'] == 'US'].groupby('series_id').last()

            if 'HOSMEDUSM052N' in latest_data.index:
                combined['national_median_price'] = latest_data.loc['HOSMEDUSM052N', 'value']

        # Add BLS unemployment data
        if 'bls_unemployment' in economic_data:
            bls_df = economic_data['bls_unemployment']

            # Get latest unemployment rates by area
            latest_unemployment = bls_df.groupby('area_code')['value'].last().reset_index()
            latest_unemployment.columns = ['area_code', 'unemployment_rate']

            # This would need proper geographic matching in production
            combined['unemployment_rate'] = combined.get('unemployment_rate', 5.0)  # Default

        return combined

    def calculate_correlations(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate correlation coefficients between REIT activity and economic indicators"""

        # Define REIT activity metrics
        reit_metrics = ['reit_market_share', 'reit_purchases', 'corporate_market_share']

        # Define economic indicators
        economic_metrics = [
            'median_household_income', 'median_home_value', 'avg_price',
            'homeownership_rate', 'unemployment_rate', 'price_per_sqft'
        ]

        correlations = {}

        for reit_metric in reit_metrics:
            for econ_metric in economic_metrics:
                if reit_metric in data.columns and econ_metric in data.columns:
                    # Remove NaN values
                    clean_data = data[[reit_metric, econ_metric]].dropna()

                    if len(clean_data) > 3:  # Need minimum observations
                        corr_coef, p_value = stats.pearsonr(clean_data[reit_metric],
                                                          clean_data[econ_metric])

                        correlations[f"{reit_metric}_vs_{econ_metric}"] = {
                            'correlation': corr_coef,
                            'p_value': p_value,
                            'significant': p_value < 0.05,
                            'sample_size': len(clean_data)
                        }

        return correlations

    def analyze_price_impact(self, property_data: pd.DataFrame) -> Dict[str, any]:
        """Analyze the impact of REIT purchases on local property prices"""

        analysis_results = {}

        # Compare REIT vs non-REIT purchase prices
        reit_prices = property_data[property_data['is_reit_purchase'] == True]['sale_price']
        non_reit_prices = property_data[property_data['is_reit_purchase'] == False]['sale_price']

        if len(reit_prices) > 0 and len(non_reit_prices) > 0:
            # Statistical comparison
            t_stat, p_value = stats.ttest_ind(reit_prices, non_reit_prices)

            analysis_results['price_comparison'] = {
                'reit_median_price': reit_prices.median(),
                'non_reit_median_price': non_reit_prices.median(),
                'reit_mean_price': reit_prices.mean(),
                'non_reit_mean_price': non_reit_prices.mean(),
                'price_premium_pct': ((reit_prices.mean() - non_reit_prices.mean()) /
                                    non_reit_prices.mean() * 100),
                't_statistic': t_stat,
                'p_value': p_value,
                'significant_difference': p_value < 0.05
            }

        # Time series analysis (if date data available)
        if 'sale_date' in property_data.columns:
            property_data['sale_date'] = pd.to_datetime(property_data['sale_date'])
            monthly_trends = self._analyze_monthly_trends(property_data)
            analysis_results['monthly_trends'] = monthly_trends

        return analysis_results

    def _analyze_monthly_trends(self, property_data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Analyze monthly trends in REIT activity and prices"""

        property_data['year_month'] = property_data['sale_date'].dt.to_period('M')

        # Monthly aggregations
        monthly_stats = property_data.groupby('year_month').agg({
            'sale_price': ['count', 'mean', 'median'],
            'is_reit_purchase': ['sum', 'mean'],
            'is_corporate_buyer': ['sum', 'mean']
        })

        monthly_stats.columns = [
            'total_sales', 'avg_price', 'median_price',
            'reit_purchases', 'reit_share', 'corporate_purchases', 'corporate_share'
        ]

        monthly_stats = monthly_stats.reset_index()
        monthly_stats['year_month'] = monthly_stats['year_month'].astype(str)

        return {'monthly_aggregate': monthly_stats}

    def generate_correlation_visualizations(self,
                                          data: pd.DataFrame,
                                          correlations: Dict[str, any]) -> Dict[str, go.Figure]:
        """Generate visualizations for correlation analysis"""

        figs = {}

        # 1. Correlation heatmap
        correlation_matrix = self._create_correlation_matrix(data)
        figs['heatmap'] = self._plot_correlation_heatmap(correlation_matrix)

        # 2. Scatter plots for significant correlations
        significant_correlations = {
            k: v for k, v in correlations.items()
            if v.get('significant', False) and abs(v.get('correlation', 0)) > 0.3
        }

        figs['scatter_plots'] = self._plot_significant_correlations(data, significant_correlations)

        # 3. REIT market share vs economic indicators
        figs['market_share_analysis'] = self._plot_market_share_analysis(data)

        return figs

    def _create_correlation_matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create correlation matrix for numeric columns"""

        numeric_cols = data.select_dtypes(include=[np.number]).columns
        correlation_matrix = data[numeric_cols].corr()

        return correlation_matrix

    def _plot_correlation_heatmap(self, correlation_matrix: pd.DataFrame) -> go.Figure:
        """Plot correlation heatmap"""

        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix.values,
            x=correlation_matrix.columns,
            y=correlation_matrix.columns,
            colorscale='RdBu',
            zmid=0,
            text=correlation_matrix.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 10}
        ))

        fig.update_layout(
            title="Economic Indicators Correlation Matrix",
            xaxis_title="Economic Indicators",
            yaxis_title="Economic Indicators"
        )

        return fig

    def _plot_significant_correlations(self,
                                     data: pd.DataFrame,
                                     significant_correlations: Dict[str, any]) -> go.Figure:
        """Plot scatter plots for significant correlations"""

        n_plots = len(significant_correlations)
        if n_plots == 0:
            return go.Figure().add_annotation(text="No significant correlations found")

        # Create subplots
        cols = 2
        rows = (n_plots + 1) // 2

        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=list(significant_correlations.keys())
        )

        plot_idx = 0
        for correlation_name, corr_data in significant_correlations.items():
            row = (plot_idx // cols) + 1
            col = (plot_idx % cols) + 1

            # Parse variable names
            variables = correlation_name.split('_vs_')
            if len(variables) == 2 and all(var in data.columns for var in variables):
                x_var, y_var = variables

                clean_data = data[[x_var, y_var]].dropna()

                fig.add_trace(
                    go.Scatter(
                        x=clean_data[x_var],
                        y=clean_data[y_var],
                        mode='markers',
                        name=f"r={corr_data['correlation']:.2f}",
                        showlegend=False
                    ),
                    row=row, col=col
                )

                # Add trend line
                if len(clean_data) > 1:
                    z = np.polyfit(clean_data[x_var], clean_data[y_var], 1)
                    p = np.poly1d(z)

                    fig.add_trace(
                        go.Scatter(
                            x=clean_data[x_var],
                            y=p(clean_data[x_var]),
                            mode='lines',
                            name='Trend',
                            line=dict(color='red'),
                            showlegend=False
                        ),
                        row=row, col=col
                    )

            plot_idx += 1

        fig.update_layout(
            title="Significant Correlations: REIT Activity vs Economic Indicators",
            height=300 * rows
        )

        return fig

    def _plot_market_share_analysis(self, data: pd.DataFrame) -> go.Figure:
        """Plot REIT market share vs key economic indicators"""

        if 'reit_market_share' not in data.columns:
            return go.Figure().add_annotation(text="No REIT market share data available")

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'REIT Share vs Median Income',
                'REIT Share vs Home Values',
                'REIT Share vs Avg Price',
                'REIT Share vs Homeownership Rate'
            ]
        )

        # Plot configurations
        plots = [
            ('median_household_income', 1, 1),
            ('median_home_value', 1, 2),
            ('avg_price', 2, 1),
            ('homeownership_rate', 2, 2)
        ]

        for y_var, row, col in plots:
            if y_var in data.columns:
                clean_data = data[['reit_market_share', y_var]].dropna()

                if not clean_data.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=clean_data['reit_market_share'] * 100,  # Convert to percentage
                            y=clean_data[y_var],
                            mode='markers',
                            showlegend=False,
                            marker=dict(size=8)
                        ),
                        row=row, col=col
                    )

        fig.update_layout(
            title="REIT Market Share Analysis",
            height=600
        )

        return fig

if __name__ == "__main__":
    # Example usage with sample data
    analyzer = REITEconomicCorrelationAnalyzer()

    # Create sample data for testing
    sample_property_data = pd.DataFrame({
        'state': ['TX', 'TX', 'CA', 'CA', 'FL', 'FL'],
        'city': ['Austin', 'Austin', 'LA', 'LA', 'Miami', 'Miami'],
        'sale_price': [450000, 520000, 800000, 750000, 600000, 580000],
        'is_reit_purchase': [True, False, True, False, True, False],
        'is_corporate_buyer': [True, False, True, True, False, False],
        'square_feet': [2000, 2200, 1800, 1900, 2100, 2000]
    })

    sample_economic_data = {
        'census_demographics': pd.DataFrame({
            'state_code': ['48', '06', '12'],
            'median_household_income': [65000, 85000, 70000],
            'median_home_value': [200000, 600000, 300000],
            'homeownership_rate': [65, 55, 68]
        })
    }

    # Run analysis
    correlation_data = analyzer.prepare_correlation_dataset(
        sample_property_data, sample_economic_data
    )

    correlations = analyzer.calculate_correlations(correlation_data)
    price_impact = analyzer.analyze_price_impact(sample_property_data)

    print("Correlations found:")
    for key, value in correlations.items():
        print(f"{key}: {value['correlation']:.3f} (p={value['p_value']:.3f})")

    print(f"\nPrice analysis: {price_impact}")