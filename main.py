"""
REITmap - Main entry point for the application
"""
import os
import sys
from pathlib import Path
import argparse
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, sum as spark_sum

# Add modules to path
sys.path.append(str(Path(__file__).parent))

from data_ingestion.property_data_fetcher import DataIngestionPipeline
from data_processing.reit_mapper import REITMapper
from config.config import *

class REITMapPipeline:
    """Main pipeline for REITmap data processing"""

    def __init__(self, use_spark=True):
        self.use_spark = use_spark
        if use_spark:
            self.spark = self._create_spark_session()
        self.data_pipeline = DataIngestionPipeline(attom_api_key=ATTOM_API_KEY)
        self.reit_mapper = REITMapper()

    def _create_spark_session(self):
        """Create Spark session for data processing"""
        builder = SparkSession.builder.appName("REITmap")

        # Apply configuration
        for key, value in SPARK_CONFIG.items():
            builder = builder.config(key, value)

        return builder.getOrCreate()

    def ingest_data(self, states=None, cities=None):
        """Ingest property data from configured sources"""
        if not states:
            states = TARGET_STATES

        print(f"Ingesting data for states: {states}")

        # Fetch data using pandas pipeline
        df_pandas = self.data_pipeline.fetch_residential_sales(states, cities)

        if df_pandas.empty:
            print("No data fetched")
            return None

        # Save raw data
        raw_file = RAW_DATA_DIR / "property_sales_raw.parquet"
        df_pandas.to_parquet(raw_file)
        print(f"Saved raw data to {raw_file}")

        # Convert to Spark DataFrame if using Spark
        if self.use_spark:
            df_spark = self.spark.createDataFrame(df_pandas)
            return df_spark
        else:
            return df_pandas

    def process_data(self, df):
        """Process data to identify REIT purchases"""
        print("Processing data for REIT identification...")

        if self.use_spark:
            # Process with Spark
            # Convert to Pandas for REIT mapping (could be optimized with UDFs)
            df_pandas = df.toPandas()
            df_processed = self.reit_mapper.process_property_data(df_pandas)

            # Convert back to Spark
            df_spark = self.spark.createDataFrame(df_processed)
            return df_spark
        else:
            # Process with Pandas
            return self.reit_mapper.process_property_data(df)

    def analyze_data(self, df):
        """Perform analysis on processed data"""
        print("Analyzing REIT activity...")

        if self.use_spark:
            # Spark analysis
            total_purchases = df.count()
            reit_purchases = df.filter(col("is_reit_purchase") == True).count()

            print(f"Total purchases: {total_purchases}")
            print(f"REIT purchases: {reit_purchases}")
            print(f"REIT market share: {reit_purchases/total_purchases*100:.1f}%")

            # REIT summary
            reit_summary = df.filter(col("is_reit_purchase") == True) \
                           .groupBy("reit_ticker", "reit_name") \
                           .agg(
                               count("*").alias("num_purchases"),
                               spark_sum("sale_price").alias("total_value"),
                               avg("sale_price").alias("avg_price")
                           ) \
                           .orderBy(col("num_purchases").desc())

            reit_summary.show()

        else:
            # Pandas analysis
            total_purchases = len(df)
            reit_purchases = df['is_reit_purchase'].sum()

            print(f"Total purchases: {total_purchases}")
            print(f"REIT purchases: {reit_purchases}")
            if total_purchases > 0:
                print(f"REIT market share: {reit_purchases/total_purchases*100:.1f}%")

            # REIT summary
            reit_summary = self.reit_mapper.get_reit_summary(df)
            print("\\nREIT Summary:")
            print(reit_summary)

    def save_processed_data(self, df, filename="processed_data.parquet"):
        """Save processed data"""
        output_path = PROCESSED_DATA_DIR / filename

        if self.use_spark:
            df.write.mode("overwrite").parquet(str(output_path))
        else:
            df.to_parquet(output_path)

        print(f"Saved processed data to {output_path}")

    def run_full_pipeline(self, states=None, cities=None):
        """Run the complete data pipeline"""
        print("Starting REITmap data pipeline...")

        # 1. Ingest data
        df = self.ingest_data(states, cities)
        if df is None:
            print("Pipeline failed: No data ingested")
            return

        # 2. Process data
        df_processed = self.process_data(df)

        # 3. Analyze data
        self.analyze_data(df_processed)

        # 4. Save processed data
        self.save_processed_data(df_processed)

        print("Pipeline completed successfully!")

        return df_processed

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="REITmap Data Pipeline")
    parser.add_argument("--states", nargs="+", help="States to process (e.g., CA TX FL)")
    parser.add_argument("--cities", nargs="+", help="Specific cities to process")
    parser.add_argument("--no-spark", action="store_true", help="Use pandas instead of Spark")
    parser.add_argument("--dashboard", action="store_true", help="Launch dashboard")

    args = parser.parse_args()

    if args.dashboard:
        # Launch dashboard
        print("Launching REITmap dashboard...")
        from visualization.reit_dashboard import app
        app.run_server(debug=True, port=8050)
        return

    # Run data pipeline
    pipeline = REITMapPipeline(use_spark=not args.no_spark)

    try:
        df = pipeline.run_full_pipeline(
            states=args.states,
            cities=args.cities
        )
        print("\\nPipeline completed. Use --dashboard to launch visualization.")

    except Exception as e:
        print(f"Pipeline failed with error: {e}")
        raise

if __name__ == "__main__":
    main()