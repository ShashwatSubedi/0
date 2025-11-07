# backend/data_processing.py

import pandas as pd
from datetime import datetime
import numpy as np
import logging

logger = logging.getLogger(__name__)

class DataProcessor:
    """
    Handles data cleaning, structuring, and preparation (feature engineering) 
    for training and prediction.
    
    Relies on AirQualityMLModel.prepare_features for the actual feature engineering.
    """

    def __init__(self, ml_model_class):
        """
        Initializes the processor by linking to the model's feature preparation logic.
        
        Args:
            ml_model_class: The AirQualityMLModel class (or a placeholder instance) 
                            to access the prepare_features method.
        """
        # We need a dummy instance to access the prepare_features method
        # without initializing the full model components if not necessary.
        self.model_feature_preparer = ml_model_class
        logger.info("DataProcessor initialized, linked to model's feature logic.")
    
    def process_live_data(self, raw_data: dict) -> pd.DataFrame:
        """
        Processes the live data dictionary collected from the API for prediction.
        
        The raw_data is expected to come from DataCollector.collect_all_data:
        {
            'air_quality': {...}, 
            'weather': {...}, 
            'forecast': [...]
        }
        
        Returns:
            A Pandas DataFrame containing the single processed sample, ready 
            for feature engineering by the model's prepare_features.
        """
        logger.info("Starting live data processing for prediction...")

        aqi_data = raw_data.get('air_quality', {})
        weather_data = raw_data.get('weather', {})
        
        # 1. Flatten Data into a single dictionary (row)
        flat_data = {}
        
        # Combine AQI and Weather data
        flat_data.update(aqi_data)
        flat_data.update(weather_data)
        
        # NOTE: For live prediction, lagged features (aqi_lag1, etc.) cannot be created 
        # from a single observation. The model handles this by aligning features 
        # and handling NaNs. We must pass the data in a DataFrame format.
        
        # 2. Convert to DataFrame
        # Ensure single-row dictionary fields are list-wrapped for DataFrame creation
        single_row_data = {k: [v] for k, v in flat_data.items() if k not in ['location', 'source', 'forecast']}
        
        if 'timestamp' in flat_data:
            single_row_data['date'] = [flat_data['timestamp']]
        
        df = pd.DataFrame(single_row_data)
        
        if df.empty:
            logger.error("Flattened live data resulted in an empty DataFrame.")
            return pd.DataFrame()

        logger.info(f"Flattened live data with {len(df.columns)} columns.")

        # 3. Apply the model's feature preparation logic (this creates the full feature set)
        processed_features = self.model_feature_preparer.prepare_features(df)
        
        # For a live prediction, all lagged features will be NaN. The model.predict 
        # is responsible for handling these NaNs using the mean/imputation 
        # from the training set (as seen in model.predict).
        
        logger.info(f"Final live data features created: {processed_features.shape}")
        return processed_features


    def process_historical_data(self, historical_df: pd.DataFrame, weather_df: pd.DataFrame=None) -> tuple[pd.DataFrame, pd.Series]:
        """
        Prepares historical data (typically from EPA) for model training.
        
        Args:
            historical_df: DataFrame containing daily AQI and 'date' columns (from get_historical_epa_data).
            weather_df: Optional DataFrame of corresponding daily weather data (for full features).
            
        Returns:
            Tuple of (X_features, y_target) DataFrames/Series ready for model.train().
        """
        logger.info(f"Starting historical data processing with {len(historical_df)} samples.")
        
        # 1. Ensure 'date' is datetime index
        historical_df = historical_df.set_index('date').sort_index()
        
        # Rename target for clarity (assuming 'aqi' column exists)
        historical_df = historical_df.rename(columns={'aqi': 'target_aqi'})
        
        # 2. Merge with weather (if available) - IMPORTANT for training full features
        if weather_df is not None and not weather_df.empty:
            weather_df = weather_df.set_index('date')
            combined_df = historical_df.join(weather_df, how='left')
        else:
            combined_df = historical_df
        
        # 3. Separate target and input columns for feature preparation
        # 'aqi' is needed for lagged features, 'target_aqi' is the final y variable
        combined_df['aqi'] = combined_df['target_aqi']
        
        # 4. Apply the model's feature preparation logic
        X_features = self.model_feature_preparer.prepare_features(combined_df)
        y_target = combined_df['target_aqi']
        
        logger.info(f"Historical data processed. X shape: {X_features.shape}, y shape: {y_target.shape}")

        return X_features, y_target

# Example Usage (for testing purposes only)
if __name__ == '__main__':
    # NOTE: You will need to import your AirQualityMLModel class here for testing.
    # from models.ml_models import AirQualityMLModel 
    
    # Placeholder for model class to enable feature testing
    class DummyModel:
        def prepare_features(self, data):
            # The actual prepare_features from ml_models.py
            features = pd.DataFrame()
            if 'temperature' in data:
                features['temperature'] = data['temperature']
                features['temp_squared'] = data['temperature'] ** 2
            if 'humidity' in data:
                features['humidity'] = data['humidity']
            if 'wind_speed' in data:
                features['wind_speed'] = data['wind_speed']
                features['wind_speed_inv'] = 1 / (data['wind_speed'] + 0.1)
            if 'pressure' in data:
                features['pressure'] = data['pressure']
            if 'cloud_cover' in data:
                features['cloud_cover'] = data['cloud_cover']
            if 'temperature' in data and 'humidity' in data:
                features['temp_humidity'] = data['temperature'] * data['humidity'] / 100
            if 'temperature' in data and 'wind_speed' in data:
                features['temp_wind_ratio'] = data['temperature'] / (data['wind_speed'] + 1)
            
            if 'date' in data or 'timestamp' in data:
                date_col = data.get('date', data.get('timestamp'))
                if not pd.api.types.is_datetime64_any_dtype(date_col):
                    date_col = pd.to_datetime(date_col)
                features['day_sin'] = np.sin(2 * np.pi * date_col.dt.dayofyear / 365)
            
            if 'aqi' in data:
                features['aqi_lag1'] = data['aqi'].shift(1)
            
            return features
            
    processor = DataProcessor(DummyModel())

    # --- 1. Test Live Data Processing ---
    print("\n--- Testing Live Data Processing ---")
    live_raw_data = {
        'air_quality': {
            'timestamp': datetime.now(), 'location': '10001', 'aqi': 55, 
            'pm25': 20, 'ozone': 30, 'pm10': 15
        },
        'weather': {
            'timestamp': datetime.now(), 'location': '10001', 'source': 'noaa',
            'temperature': 75.5, 'humidity': 60, 'pressure': 30.1, 
            'wind_speed': 8.0, 'wind_direction': 90, 'visibility': 10, 'cloud_cover': 40
        },
        'forecast': []
    }

    live_features = processor.process_live_data(live_raw_data)
    print("Live Features (for prediction):")
    print(live_features)
    print(f"Number of features: {len(live_features.columns)}")
    
    # --- 2. Test Historical Data Processing ---
    print("\n--- Testing Historical Data Processing (for Training) ---")
    
    # Create synthetic historical data (AQI and Weather)
    n_days = 30
    hist_dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
    
    hist_aqi = pd.DataFrame({
        'date': hist_dates,
        'aqi': np.random.randint(20, 150, n_days)
    })
    
    hist_weather = pd.DataFrame({
        'date': hist_dates,
        'temperature': np.random.uniform(50, 90, n_days),
        'humidity': np.random.uniform(40, 80, n_days),
        'wind_speed': np.random.uniform(1, 15, n_days),
        'pressure': np.random.uniform(29.5, 30.5, n_days),
        'cloud_cover': np.random.uniform(0, 100, n_days),
    }).set_index('date')
    
    X_train, y_train = processor.process_historical_data(hist_aqi, hist_weather)
    
    print("Historical X_train Features (for training):")
    print(X_train.head())
    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")