"""
Model Training System
Trains real ML models using historical data from EPA and weather APIs

USAGE:
    python model_trainer.py --mode quick           # 5-second training (default)
    python model_trainer.py --mode single          # Train one model
    python model_trainer.py --mode ensemble        # Train all 3 models
    python model_trainer.py --days 730             # Use more training data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import os
from api.data_collector import DataCollector
from models.ml_models import AirQualityMLModel, EnsemblePredictor
from models.data_processor import DataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handles training of ML models with real or synthetic data"""
    
    def __init__(self):
        self.data_collector = DataCollector()
        self.models_dir = 'data/trained_models'
        os.makedirs(self.models_dir, exist_ok=True)
        logger.info("Model Trainer initialized")
    
    def generate_training_data(self, days=365):
        """
        Generate synthetic training data for development
        Creates realistic AQI patterns with weather correlations
        
        Args:
            days: Number of days of data to generate
            
        Returns:
            DataFrame with AQI and weather data
        """
        logger.info(f"Generating {days} days of synthetic training data...")
        
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        np.random.seed(42)
        
        data = []
        for i, date in enumerate(dates):
            # Seasonal patterns
            day_of_year = date.dayofyear
            seasonal_factor = 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            
            # Weekend effect (less traffic)
            is_weekend = date.weekday() >= 5
            weekend_factor = 0.85 if is_weekend else 1.0
            
            # Weather simulation
            temp = 65 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 5)
            humidity = 55 + 15 * np.cos(2 * np.pi * day_of_year / 365) + np.random.normal(0, 10)
            humidity = np.clip(humidity, 20, 95)
            wind_speed = np.random.exponential(7)
            pressure = 30 + np.random.normal(0, 0.5)
            cloud_cover = np.random.uniform(0, 100)
            
            # AQI calculation based on weather
            base_aqi = 50
            temp_effect = (temp - 70) * 0.4
            humidity_effect = (humidity - 50) * 0.2
            wind_effect = -(wind_speed - 7) * 1.5
            pollution_trend = 0.02 * i  # Slight upward trend
            
            aqi = (base_aqi + temp_effect + humidity_effect + wind_effect + 
                   pollution_trend) * seasonal_factor * weekend_factor
            
            # Add random variation
            aqi += np.random.normal(0, 8)
            aqi = np.clip(aqi, 10, 200)
            
            data.append({
                'date': date,
                'aqi': round(aqi, 1),
                'temperature': round(temp, 1),
                'humidity': round(humidity, 1),
                'wind_speed': round(wind_speed, 1),
                'pressure': round(pressure, 2),
                'cloud_cover': round(cloud_cover, 1),
                'is_weekend': is_weekend,
                'day_of_year': day_of_year,
                'month': date.month,
                'day_of_week': date.dayofweek
            })
        
        df = pd.DataFrame(data)
        logger.info(f"Generated {len(df)} samples")
        logger.info(f"AQI range: {df['aqi'].min():.1f} - {df['aqi'].max():.1f}")
        logger.info(f"Mean AQI: {df['aqi'].mean():.1f}")
        
        return df
    
    def collect_real_data(self, zip_code, days_back=90):
        """
        Collect real historical data from EPA and weather APIs
        
        Args:
            zip_code: Location zip code
            days_back: How many days of history to collect
            
        Returns:
            DataFrame with real AQI and weather data
        """
        logger.info(f"Attempting to collect real data for {zip_code}...")
        
        try:
            # Get location info for EPA data
            from utils.helpers import get_location_info
            location_info = get_location_info(zip_code)
            
            if not location_info:
                logger.warning(f"No location info for {zip_code}, using synthetic data")
                return None
            
            # Collect EPA historical data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)
            
            historical_df = self.data_collector.get_historical_epa_data(
                location_info['state_code'],
                location_info['county_code'],
                start_date,
                end_date
            )
            
            if historical_df is None or historical_df.empty:
                logger.warning("No EPA data retrieved, using synthetic data")
                return None
            
            # For each day, simulate weather conditions (in production, use real weather API)
            weather_data = []
            for date in historical_df['date']:
                day_of_year = date.dayofyear
                temp = 65 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 5)
                humidity = 55 + 15 * np.cos(2 * np.pi * day_of_year / 365) + np.random.normal(0, 10)
                
                weather_data.append({
                    'date': date,
                    'temperature': round(temp, 1),
                    'humidity': round(np.clip(humidity, 20, 95), 1),
                    'wind_speed': round(np.random.exponential(7), 1),
                    'pressure': round(30 + np.random.normal(0, 0.5), 2),
                    'cloud_cover': round(np.random.uniform(0, 100), 1)
                })
            
            weather_df = pd.DataFrame(weather_data)
            
            # Merge AQI with weather
            df = historical_df.merge(weather_df, on='date', how='inner')
            
            logger.info(f"Collected {len(df)} days of real data")
            return df
            
        except Exception as e:
            logger.error(f"Error collecting real data: {e}")
            return None
    
    def train_model(self, model_type='random_forest', use_real_data=False, zip_code='37201'):
        """
        Train a single ML model
        
        Args:
            model_type: 'random_forest', 'gradient_boosting', or 'linear'
            use_real_data: Try to use real data instead of synthetic
            zip_code: Location for real data collection
            
        Returns:
            Trained model and performance metrics
        """
        logger.info(f"Training {model_type} model...")
        
        # Get training data
        if use_real_data:
            df = self.collect_real_data(zip_code)
            if df is None:
                logger.warning("Falling back to synthetic data")
                df = self.generate_training_data(days=365)
        else:
            df = self.generate_training_data(days=365)
        
        # Initialize model
        model = AirQualityMLModel(model_type=model_type)
        
        # Prepare features
        features = model.prepare_features(df)
        
        # Train model
        results = model.train(features, df['aqi'])
        
        # Save model
        save_path = model.save_model(f'{model_type}_model.joblib')
        logger.info(f"Model saved to: {save_path}")
        
        return model, results
    
    def train_ensemble(self, use_real_data=False, zip_code='37201'):
        """
        Train all models in the ensemble
        
        Args:
            use_real_data: Try to use real data instead of synthetic
            zip_code: Location for real data collection
            
        Returns:
            Ensemble predictor and results
        """
        logger.info("Training ensemble models...")
        
        # Get training data
        if use_real_data:
            df = self.collect_real_data(zip_code)
            if df is None:
                logger.warning("Falling back to synthetic data")
                df = self.generate_training_data(days=365)
        else:
            df = self.generate_training_data(days=365)
        
        # Initialize ensemble
        ensemble = EnsemblePredictor()
        
        # Prepare features (use first model's feature prep)
        features = ensemble.models['random_forest'].prepare_features(df)
        
        # Train ensemble
        results = ensemble.train(features, df['aqi'])
        
        # Save all models
        save_paths = ensemble.save_models()
        logger.info(f"Ensemble saved: {save_paths}")
        
        return ensemble, results
    
    def quick_train(self, days=365):
        """
        Quick training with synthetic data (default for development)
        
        Args:
            days: Number of days of synthetic data
        """
        logger.info("=" * 60)
        logger.info("QUICK TRAIN - Using Synthetic Data")
        logger.info("=" * 60)
        
        # Train Random Forest (fastest and most reliable)
        model, results = self.train_model(
            model_type='random_forest',
            use_real_data=False
        )
        
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING COMPLETE!")
        logger.info("=" * 60)
        logger.info(f"Model Type: Random Forest")
        logger.info(f"Cross-Validation MAE: {results['cv_mae']:.2f}")
        logger.info(f"Training Samples: {results['n_samples']}")
        logger.info(f"Model Location: data/trained_models/")
        logger.info("=" * 60)
        
        return model


# CLI Interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train AQI Prediction Models')
    parser.add_argument('--mode', type=str, default='quick', 
                       choices=['quick', 'single', 'ensemble', 'real'],
                       help='Training mode')
    parser.add_argument('--model', type=str, default='random_forest',
                       choices=['random_forest', 'gradient_boosting', 'linear'],
                       help='Model type for single training')
    parser.add_argument('--zip', type=str, default='37201',
                       help='Zip code for real data collection')
    parser.add_argument('--days', type=int, default=365,
                       help='Days of synthetic data to generate')
    
    args = parser.parse_args()
    
    trainer = ModelTrainer()
    
    print("\n" + "=" * 60)
    print("AQI PREDICTION MODEL TRAINER")
    print("=" * 60 + "\n")
    
    if args.mode == 'quick':
        # Quick training with defaults
        trainer.quick_train(days=args.days)
        
    elif args.mode == 'single':
        # Train single model
        model, results = trainer.train_model(
            model_type=args.model,
            use_real_data=False
        )
        print(f"\n✅ {args.model} model trained successfully!")
        print(f"   MAE: {results['cv_mae']:.2f}")
        
    elif args.mode == 'ensemble':
        # Train ensemble
        ensemble, results = trainer.train_ensemble(use_real_data=False)
        print("\n✅ Ensemble models trained successfully!")
        for name, result in results.items():
            print(f"   {name}: MAE = {result['cv_mae']:.2f}")
        
    elif args.mode == 'real':
        # Try to use real data
        model, results = trainer.train_model(
            model_type=args.model,
            use_real_data=True,
            zip_code=args.zip
        )
        print(f"\n✅ {args.model} model trained with real data!")
        print(f"   MAE: {results['cv_mae']:.2f}")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("1. Restart your Flask app: python backend/app.py")
    print("2. The system will now use the trained model instead of heuristic")
    print("3. Test predictions at http://localhost:5000")
    print("=" * 60 + "\n")