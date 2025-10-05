# REITmap

A comprehensive data pipeline and visualization tool for analyzing REIT (Real Estate Investment Trust) ownership patterns in residential real estate across the United States.

## Overview

REITmap ingests property transaction data from various sources, identifies REIT purchases using sophisticated name matching algorithms, and provides interactive visualizations to understand institutional ownership patterns in residential real estate.

## Features

- **Data Ingestion**: Automated fetching from multiple data sources including ATTOM Data API
- **REIT Identification**: Smart mapping of buyer names to known REITs and institutional investors
- **PySpark Processing**: Scalable data processing using PySpark for large datasets
- **Interactive Dashboard**: Web-based dashboard with maps, charts, and filtering capabilities
- **Databricks Ready**: Configured for deployment on Databricks platform

## Project Structure

```
reitmap/
├── data_ingestion/           # Data fetching modules
│   └── property_data_fetcher.py
├── data_processing/          # Data processing and REIT mapping
│   └── reit_mapper.py
├── visualization/            # Dashboard and visualization
│   └── reit_dashboard.py
├── config/                   # Configuration files
│   └── config.py
├── notebooks/               # Jupyter notebooks for analysis
│   └── 01_data_exploration.ipynb
├── utils/                   # Utility functions
├── data/                    # Data storage (created automatically)
│   ├── raw/
│   └── processed/
└── main.py                  # Main application entry point
```

## Quick Start

### 1. Installation

```bash
# Clone and setup
git clone <repository-url>
cd reitmap

# Install dependencies with uv
uv sync
```

### 2. Configuration

Copy the example environment file and configure your API keys:

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run the Pipeline

```bash
# Run with sample data (no API key required)
uv run python main.py --no-spark --states TX FL

# Run with real data (requires ATTOM API key)
uv run python main.py --states CA TX FL NY

# Launch interactive dashboard
uv run python main.py --dashboard
```

## Data Sources

### Primary Sources
- **ATTOM Data**: Comprehensive property transaction database with ownership details
- **Public Records**: County-level property records (implementation varies by county)

### REIT Database
The system includes a comprehensive database of major residential REITs:
- American Homes 4 Rent (AMH)
- Invitation Homes (Blackstone)
- Starwood Waypoint Homes
- Equity Residential (EQR)
- AvalonBay Communities (AVB)
- And many more...

## Key Features

### REIT Identification Algorithm
- Pattern matching for corporate subsidiaries and aliases
- Recognition of institutional investor patterns
- Handling of name variations and corporate structures

### Interactive Dashboard
- Geographic mapping of REIT purchases
- Time series analysis of market activity
- Price distribution comparisons
- Market share analysis by region

### Scalable Processing
- PySpark for large-scale data processing
- Configurable for local development or Databricks deployment
- Efficient parquet storage format

## Usage Examples

### Basic Data Pipeline
```python
from main import REITMapPipeline

# Initialize pipeline
pipeline = REITMapPipeline(use_spark=True)

# Run for specific states
df = pipeline.run_full_pipeline(states=['CA', 'TX', 'FL'])
```

### REIT Analysis
```python
from data_processing.reit_mapper import REITMapper

mapper = REITMapper()
processed_df = mapper.process_property_data(raw_df)
summary = mapper.get_reit_summary(processed_df)
```

### Custom Visualization
```python
import plotly.express as px

# Geographic scatter plot
fig = px.scatter_mapbox(
    df, lat='latitude', lon='longitude',
    color='is_reit_purchase',
    size='sale_price'
)
```

## Development

### Running Tests
```bash
uv run pytest tests/
```

### Jupyter Notebooks
```bash
uv run jupyter lab notebooks/
```

### Adding New Data Sources
1. Create fetcher class in `data_ingestion/`
2. Implement standard `PropertyRecord` interface
3. Add to `DataIngestionPipeline`

### Extending REIT Database
Edit `reit_mapper.py` to add new REITs or update existing information.

## Deployment

### Databricks
1. Configure Databricks connection in `.env`
2. Upload project to Databricks workspace
3. Run as scheduled job or interactive cluster

### Docker
```bash
docker build -t reitmap .
docker run -p 8050:8050 reitmap --dashboard
```

## Data Privacy & Compliance

- All data sources are public records or licensed APIs
- No personally identifiable information is stored
- Compliant with real estate data usage regulations

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new functionality
4. Submit pull request

## License

MIT License - see LICENSE file for details

## Support

For issues and questions, please create a GitHub issue or contact the development team.

---

**Note**: This project requires API keys from data providers for full functionality. Sample/demo mode is available without API keys for testing purposes.