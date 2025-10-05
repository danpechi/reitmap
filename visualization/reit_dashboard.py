"""
REITmap Dashboard - Interactive visualization of REIT residential property purchases
"""
import dash
from dash import dcc, html, Input, Output, callback
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from data_processing.reit_mapper import REITMapper
from data_processing.correlation_analyzer import REITEconomicCorrelationAnalyzer
from data_ingestion.economic_data_fetcher import EconomicDataPipeline
from config.config import *

# Initialize the Dash app
app = dash.Dash(__name__)

# Sample data for demonstration
def create_sample_data():
    """Create sample data for demonstration purposes"""
    np.random.seed(42)

    # Create sample property transactions
    n_samples = 1000

    sample_data = {
        'address': [f"{np.random.randint(100, 9999)} {np.random.choice(['Main St', 'Oak Ave', 'Pine Dr', 'Cedar Ln', 'Elm St'])}"
                   for _ in range(n_samples)],
        'city': np.random.choice(['Austin', 'Houston', 'Dallas', 'Phoenix', 'Miami', 'Atlanta'], n_samples),
        'state': np.random.choice(['TX', 'AZ', 'FL', 'GA'], n_samples),
        'zip_code': [f"{np.random.randint(10000, 99999)}" for _ in range(n_samples)],
        'sale_date': pd.date_range('2020-01-01', '2024-12-31', periods=n_samples),
        'sale_price': np.random.lognormal(12.5, 0.5, n_samples).astype(int),
        'buyer_name': np.random.choice([
            'American Homes 4 Rent Properties LLC',
            'Blackstone Real Estate Holdings',
            'Progress Residential Trust',
            'John Smith',
            'ABC Investment Capital LLC',
            'Equity Residential Properties',
            'Jane Johnson',
            'XYZ Holdings LLC',
            'Invitation Homes Inc',
            'Camden Property Trust',
            'Private Individual',
            'Family Trust'
        ], n_samples),
        'square_feet': np.random.normal(2000, 500, n_samples).astype(int),
        'latitude': np.random.uniform(25.0, 33.0, n_samples),
        'longitude': np.random.uniform(-106.0, -80.0, n_samples),
    }

    return pd.DataFrame(sample_data)

# Initialize data and analyzers
df_sample = create_sample_data()
mapper = REITMapper()
analyzer = REITEconomicCorrelationAnalyzer()
df_processed = mapper.process_property_data(df_sample)

# Create sample economic data
sample_economic_data = {
    'census_demographics': pd.DataFrame({
        'state_code': ['48', '04', '12', '13'],  # TX, AZ, FL, GA
        'median_household_income': [65000, 70000, 60000, 62000],
        'median_home_value': [220000, 280000, 260000, 200000],
        'homeownership_rate': [63, 65, 67, 64],
        'total_population': [500000, 400000, 600000, 450000]
    })
}

# Prepare correlation data
correlation_data = analyzer.prepare_correlation_dataset(df_processed, sample_economic_data)
correlations = analyzer.calculate_correlations(correlation_data)
price_impact = analyzer.analyze_price_impact(df_processed)

# Define the app layout
app.layout = html.Div([
    html.Div([
        html.H1("REITmap: Residential Property REIT Analysis",
                className="header-title"),
        html.P("Interactive dashboard showing REIT ownership patterns in residential real estate",
               className="header-description")
    ], className="header"),

    html.Div([
        html.Div([
            html.H3("Filters"),
            html.Label("Select States:"),
            dcc.Dropdown(
                id='state-dropdown',
                options=[{'label': state, 'value': state}
                        for state in df_processed['state'].unique()],
                value=list(df_processed['state'].unique()),
                multi=True
            ),
            html.Br(),
            html.Label("Price Range:"),
            dcc.RangeSlider(
                id='price-slider',
                min=df_processed['sale_price'].min(),
                max=df_processed['sale_price'].max(),
                value=[df_processed['sale_price'].min(),
                      df_processed['sale_price'].max()],
                marks={
                    int(df_processed['sale_price'].min()): f"${int(df_processed['sale_price'].min()):,}",
                    int(df_processed['sale_price'].max()): f"${int(df_processed['sale_price'].max()):,}"
                },
                tooltip={"placement": "bottom", "always_visible": True}
            ),
            html.Br(),
            html.Label("Date Range:"),
            dcc.DatePickerRange(
                id='date-picker',
                start_date=df_processed['sale_date'].min(),
                end_date=df_processed['sale_date'].max(),
                display_format='YYYY-MM-DD'
            )
        ], className="filters-panel"),

        html.Div([
            # Summary Cards
            html.Div([
                html.Div([
                    html.H4("Total Properties"),
                    html.H2(id="total-properties", children="")
                ], className="summary-card"),

                html.Div([
                    html.H4("REIT Purchases"),
                    html.H2(id="reit-purchases", children="")
                ], className="summary-card"),

                html.Div([
                    html.H4("REIT Market Share"),
                    html.H2(id="reit-market-share", children="")
                ], className="summary-card"),

                html.Div([
                    html.H4("Avg REIT Price"),
                    html.H2(id="avg-reit-price", children="")
                ], className="summary-card")
            ], className="summary-cards"),

            # Main visualizations
            html.Div([
                dcc.Graph(id="reit-pie-chart")
            ], className="chart-container"),

            html.Div([
                dcc.Graph(id="price-distribution")
            ], className="chart-container"),

            html.Div([
                dcc.Graph(id="geographic-map")
            ], className="chart-container"),

            html.Div([
                dcc.Graph(id="reit-activity-timeline")
            ], className="chart-container"),

            html.Div([
                dcc.Graph(id="reit-summary-table")
            ], className="chart-container"),

            # Economic Analysis Section
            html.H2("Economic Impact Analysis", style={'margin-top': '40px'}),

            html.Div([
                dcc.Graph(id="correlation-heatmap")
            ], className="chart-container"),

            html.Div([
                dcc.Graph(id="price-impact-analysis")
            ], className="chart-container"),

            html.Div([
                dcc.Graph(id="economic-indicators-scatter")
            ], className="chart-container")
        ], className="main-content")
    ], className="dashboard-body")
])

# Callbacks for interactivity
@app.callback(
    [Output('total-properties', 'children'),
     Output('reit-purchases', 'children'),
     Output('reit-market-share', 'children'),
     Output('avg-reit-price', 'children'),
     Output('reit-pie-chart', 'figure'),
     Output('price-distribution', 'figure'),
     Output('geographic-map', 'figure'),
     Output('reit-activity-timeline', 'figure'),
     Output('reit-summary-table', 'figure'),
     Output('correlation-heatmap', 'figure'),
     Output('price-impact-analysis', 'figure'),
     Output('economic-indicators-scatter', 'figure')],
    [Input('state-dropdown', 'value'),
     Input('price-slider', 'value'),
     Input('date-picker', 'start_date'),
     Input('date-picker', 'end_date')]
)
def update_dashboard(selected_states, price_range, start_date, end_date):
    # Filter data based on inputs
    filtered_df = df_processed[
        (df_processed['state'].isin(selected_states)) &
        (df_processed['sale_price'] >= price_range[0]) &
        (df_processed['sale_price'] <= price_range[1]) &
        (df_processed['sale_date'] >= start_date) &
        (df_processed['sale_date'] <= end_date)
    ]

    # Summary statistics
    total_properties = len(filtered_df)
    reit_purchases = filtered_df['is_reit_purchase'].sum()
    reit_market_share = f"{(reit_purchases / total_properties * 100):.1f}%" if total_properties > 0 else "0%"
    avg_reit_price = f"${filtered_df[filtered_df['is_reit_purchase']]['sale_price'].mean():,.0f}" if reit_purchases > 0 else "$0"

    # REIT vs Non-REIT pie chart
    reit_counts = filtered_df['is_reit_purchase'].value_counts()
    pie_fig = px.pie(
        values=reit_counts.values,
        names=['Non-REIT', 'REIT'],
        title='Property Purchases: REIT vs Non-REIT',
        color_discrete_map={True: '#ff7f0e', False: '#1f77b4'}
    )

    # Price distribution
    price_fig = px.box(
        filtered_df,
        x='is_reit_purchase',
        y='sale_price',
        title='Sale Price Distribution by Buyer Type',
        labels={'is_reit_purchase': 'REIT Purchase', 'sale_price': 'Sale Price ($)'}
    )

    # Geographic map
    map_fig = px.scatter_mapbox(
        filtered_df,
        lat='latitude',
        lon='longitude',
        color='is_reit_purchase',
        size='sale_price',
        hover_data=['buyer_name', 'sale_price', 'city'],
        mapbox_style='open-street-map',
        title='Property Purchases by Location',
        zoom=4,
        center={'lat': MAP_CENTER_LAT, 'lon': MAP_CENTER_LON}
    )

    # Timeline of REIT activity
    timeline_df = filtered_df.groupby([
        filtered_df['sale_date'].dt.to_period('M'), 'is_reit_purchase'
    ]).size().reset_index(name='count')
    timeline_df['sale_date'] = timeline_df['sale_date'].astype(str)

    timeline_fig = px.line(
        timeline_df,
        x='sale_date',
        y='count',
        color='is_reit_purchase',
        title='Property Purchase Timeline',
        labels={'sale_date': 'Month', 'count': 'Number of Purchases'}
    )

    # REIT summary table
    reit_summary = mapper.get_reit_summary(filtered_df)
    if not reit_summary.empty:
        table_fig = go.Figure(data=[go.Table(
            header=dict(values=list(reit_summary.columns),
                       fill_color='paleturquoise',
                       align='left'),
            cells=dict(values=[reit_summary[col] for col in reit_summary.columns],
                      fill_color='lavender',
                      align='left'))
        ])
        table_fig.update_layout(title='REIT Activity Summary')
    else:
        table_fig = go.Figure()
        table_fig.add_annotation(text="No REIT activity in selected data",
                               xref="paper", yref="paper", x=0.5, y=0.5)

    # Economic Analysis Charts

    # 1. Correlation Heatmap
    correlation_matrix = correlation_data[['reit_market_share', 'median_household_income',
                                        'median_home_value', 'avg_price', 'homeownership_rate']].corr()

    heatmap_fig = go.Figure(data=go.Heatmap(
        z=correlation_matrix.values,
        x=correlation_matrix.columns,
        y=correlation_matrix.columns,
        colorscale='RdBu',
        zmid=0,
        text=correlation_matrix.round(2).values,
        texttemplate="%{text}",
        textfont={"size": 12}
    ))
    heatmap_fig.update_layout(title="Economic Indicators Correlation Matrix")

    # 2. Price Impact Analysis
    if price_impact and 'price_comparison' in price_impact:
        price_comp = price_impact['price_comparison']

        price_impact_fig = go.Figure()
        price_impact_fig.add_trace(go.Bar(
            x=['REIT Purchases', 'Non-REIT Purchases'],
            y=[price_comp['reit_median_price'], price_comp['non_reit_median_price']],
            name='Median Price',
            marker_color=['#ff7f0e', '#1f77b4']
        ))

        price_impact_fig.update_layout(
            title=f"Price Impact: REITs vs Non-REITs (Premium: {price_comp.get('price_premium_pct', 0):.1f}%)",
            yaxis_title="Median Sale Price ($)"
        )
    else:
        price_impact_fig = go.Figure()
        price_impact_fig.add_annotation(text="Price impact data not available",
                                      xref="paper", yref="paper", x=0.5, y=0.5)

    # 3. Economic Indicators Scatter Plot
    if not correlation_data.empty and 'reit_market_share' in correlation_data.columns:
        econ_scatter_fig = px.scatter(
            correlation_data,
            x='median_household_income',
            y='reit_market_share',
            size='total_sales',
            color='median_home_value',
            hover_data=['state', 'city'],
            title='REIT Market Share vs Median Household Income',
            labels={
                'median_household_income': 'Median Household Income ($)',
                'reit_market_share': 'REIT Market Share (%)',
                'median_home_value': 'Median Home Value ($)'
            }
        )
        econ_scatter_fig.update_traces(marker=dict(opacity=0.7))
    else:
        econ_scatter_fig = go.Figure()
        econ_scatter_fig.add_annotation(text="Economic correlation data not available",
                                      xref="paper", yref="paper", x=0.5, y=0.5)

    return (
        f"{total_properties:,}",
        f"{reit_purchases:,}",
        reit_market_share,
        avg_reit_price,
        pie_fig,
        price_fig,
        map_fig,
        timeline_fig,
        table_fig,
        heatmap_fig,
        price_impact_fig,
        econ_scatter_fig
    )

# CSS styling
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                font-family: Arial, sans-serif;
                margin: 0;
                padding: 0;
                background-color: #f5f5f5;
            }
            .header {
                background-color: #2c3e50;
                color: white;
                padding: 20px;
                text-align: center;
            }
            .header-title {
                margin: 0;
                font-size: 2.5em;
            }
            .header-description {
                margin: 10px 0 0 0;
                font-size: 1.2em;
                opacity: 0.9;
            }
            .dashboard-body {
                display: flex;
                min-height: calc(100vh - 120px);
            }
            .filters-panel {
                width: 250px;
                background-color: white;
                padding: 20px;
                box-shadow: 2px 0 5px rgba(0,0,0,0.1);
            }
            .main-content {
                flex: 1;
                padding: 20px;
            }
            .summary-cards {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 20px;
                margin-bottom: 20px;
            }
            .summary-card {
                background-color: white;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                text-align: center;
            }
            .summary-card h4 {
                margin: 0 0 10px 0;
                color: #666;
                font-weight: normal;
            }
            .summary-card h2 {
                margin: 0;
                color: #2c3e50;
                font-size: 2em;
            }
            .chart-container {
                background-color: white;
                margin-bottom: 20px;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                padding: 10px;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

if __name__ == '__main__':
    app.run_server(debug=True, port=8050)