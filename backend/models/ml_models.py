

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import joblib
import logging
from datetime import datetime, timedelta
import os

logger = logging.getLogger(__name__)

class AirQualityMLModel:
    
    def __init__(self, model_type='random_forest'):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.is_trained = False
        self.model_path = 'data/trained_models/'
        
        os.makedirs(self.model_path, exist_ok=True)
        
        self._initialize_model()
    
    def _initialize_model(self):
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        elif self.model_type == 'linear':
            self.model = LinearRegression()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(f"Initialized {self.model_type} model")
    
    def prepare_features(self, data):
        features = pd.DataFrame()
        
        # Weather features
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
            
            features['day_of_year'] = date_col.dt.dayofyear
            features['month'] = date_col.dt.month
            features['day_of_week'] = date_col.dt.dayofweek
            features['is_weekend'] = (date_col.dt.dayofweek >= 5).astype(int)
            
            features['day_sin'] = np.sin(2 * np.pi * date_col.dt.dayofyear / 365)
            features['day_cos'] = np.cos(2 * np.pi * date_col.dt.dayofyear / 365)
        
        if 'aqi' in data:
            features['aqi_lag1'] = data['aqi'].shift(1)
            features['aqi_lag2'] = data['aqi'].shift(2)
            features['aqi_lag3'] = data['aqi'].shift(3)
            features['aqi_7day_avg'] = data['aqi'].rolling(window=7, min_periods=1).mean()
        
        return features
    
    def train(self, X, y, validation_split=0.2):
        logger.info(f"Training {self.model_type} model with {len(X)} samples")
        
        # Storing
        self.feature_names = X.columns.tolist()
        
        # Remove NaN values
        mask = ~(X.isna().any(axis=1) | y.isna())
        X_clean = X[mask]
        y_clean = y[mask]
        
        logger.info(f"After cleaning: {len(X_clean)} samples")
        
        # Scaling features
        X_scaled = self.scaler.fit_transform(X_clean)
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = cross_val_score(
            self.model, X_scaled, y_clean, 
            cv=tscv, scoring='neg_mean_absolute_error',
            n_jobs=-1
        )
        
        logger.info(f"Cross-validation MAE: {-cv_scores.mean():.2f} (+/- {cv_scores.std():.2f})")
        
        # Train on full data
        self.model.fit(X_scaled, y_clean)
        self.is_trained = True
        
        # Feature importance for tree-based models
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            logger.info(f"Top 5 features:\n{importance.head()}")
        
        return {
            'cv_mae': -cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'n_samples': len(X_clean)
        }
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Ensure features match training
        X_aligned = X[self.feature_names]
        
        # Handle missing values
        X_aligned = X_aligned.fillna(X_aligned.mean())
        
        # Scale and predict
        X_scaled = self.scaler.transform(X_aligned)
        predictions = self.model.predict(X_scaled)
        
        # Ensure predictions are within valid AQI range
        predictions = np.clip(predictions, 0, 500)
        
        return predictions
    
    def save_model(self, filename=None):
        """Save trained model to disk"""
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{self.model_type}_model_{timestamp}.joblib"
        
        filepath = os.path.join(self.model_path, filename)
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'trained_date': datetime.now(),
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
        
        return filepath
    
    def load_model(self, filepath):
        """Load trained model from disk"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.model_type = model_data['model_type']
        self.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from {filepath}")
        logger.info(f"Model trained on: {model_data.get('trained_date', 'unknown')}")


class EnsemblePredictor:
    """Ensemble of multiple models for robust predictions"""
    
    def __init__(self):
        self.models = {
            'random_forest': AirQualityMLModel('random_forest'),
            'gradient_boosting': AirQualityMLModel('gradient_boosting'),
            'linear': AirQualityMLModel('linear')
        }
        self.weights = {
            'random_forest': 0.4,
            'gradient_boosting': 0.4,
            'linear': 0.2
        }
        self.is_trained = False
    
    def train(self, X, y):
        """Train all models in ensemble"""
        logger.info("Training ensemble models...")
        
        results = {}
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            result = model.train(X, y)
            results[name] = result
        
        self.is_trained = True
        logger.info("Ensemble training complete")
        
        return results
    
    def predict(self, X):
        """Make weighted ensemble predictions"""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before predictions")
        
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(X)
        
        # Weighted average
        ensemble_pred = sum(
            predictions[name] * self.weights[name] 
            for name in self.models.keys()
        )
        
        return ensemble_pred
    
    def save_models(self):
        """Save all models in ensemble"""
        saved_paths = {}
        for name, model in self.models.items():
            filepath = model.save_model(f"{name}_ensemble.joblib")
            saved_paths[name] = filepath
        
        return saved_paths
    
    def load_models(self, model_dir='data/trained_models/'):
        """Load all models in ensemble"""
        for name, model in self.models.items():
            filepath = os.path.join(model_dir, f"{name}_ensemble.joblib")
            if os.path.exists(filepath):
                model.load_model(filepath)
                logger.info(f"Loaded {name} model")
            else:
                logger.warning(f"Model file not found: {filepath}")
        
        self.is_trained = all(m.is_trained for m in self.models.values())


class TimeSeriesLSTMModel:
    
    def __init__(self):
        logger.info("LSTM model initialized (placeholder)")
        logger.info("For production, implement with TensorFlow/Keras")
        self.is_trained = False
    
    def train(self, X, y):
        logger.info("LSTM training would happen here")
        logger.info("Requires: TensorFlow/Keras installation")
        logger.info("Implementation: Sequential LSTM layers with dropout")
        
        pass
    
    def predict(self, X):
        """Make predictions"""
        logger.info("LSTM predictions would happen here")
        pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing ML Models...")
    
    np.random.seed(42)
    n_samples = 1000
    
    sample_data = pd.DataFrame({
        'temperature': np.random.normal(70, 15, n_samples),
        'humidity': np.random.normal(60, 20, n_samples),
        'wind_speed': np.random.exponential(8, n_samples),
        'pressure': np.random.normal(30, 1, n_samples),
        'cloud_cover': np.random.uniform(0, 100, n_samples),
        'date': pd.date_range(start='2022-01-01', periods=n_samples, freq='D')
    })
    
    sample_data['aqi'] = (
        50 + 
        sample_data['temperature'] * 0.3 - 
        sample_data['wind_speed'] * 2 +
        sample_data['humidity'] * 0.2 +
        np.random.normal(0, 10, n_samples)
    ).clip(0, 200)
    
    print("\n1. Testing Random Forest Model...")
    rf_model = AirQualityMLModel('random_forest')
    features = rf_model.prepare_features(sample_data)
    result = rf_model.train(features, sample_data['aqi'])
    print(f"Training completed: MAE = {result['cv_mae']:.2f}")
    
    test_sample = features.iloc[:5]
    predictions = rf_model.predict(test_sample)
    print(f"Sample predictions: {predictions}")
    
    saved_path = rf_model.save_model()
    print(f"Model saved to: {saved_path}")
    
    print("\n2. Testing Ensemble Model...")
    ensemble = EnsemblePredictor()
    ensemble.train(features, sample_data['aqi'])
    ensemble_pred = ensemble.predict(test_sample)
    print(f"Ensemble predictions: {ensemble_pred}")
    
    print("\nML Models test complete!")