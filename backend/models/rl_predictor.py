"""
Reinforcement Learning AQI Predictor
Uses reward-based learning to improve predictions over time

Rewards:
- Accurate AQI prediction: +10 points per accurate prediction
- Accurate weather variable prediction: +2 points per variable
- Small error (within 5 AQI): +5 points
- Medium error (5-10 AQI): +1 point
- Large error (>20 AQI): -10 points
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from datetime import datetime, timedelta
import logging
import joblib
import os
from collections import deque
import json

logger = logging.getLogger(__name__)

class RLAQIPredictor:
    """
    Reinforcement Learning based AQI predictor
    Learns from actual outcomes and improves over time
    """
    
    def __init__(self, model_path='data/trained_models/rl_model.joblib'):
        self.model_path = model_path
        self.model = None
        self.feature_names = []
        
        # RL Components
        self.experience_buffer = deque(maxlen=1000)  # Store last 1000 experiences
        self.total_reward = 0
        self.prediction_count = 0
        self.reward_history = []
        
        # Performance tracking
        self.performance_metrics = {
            'total_predictions': 0,
            'accurate_predictions': 0,  # Within 5 AQI
            'good_predictions': 0,       # Within 10 AQI
            'poor_predictions': 0,       # >20 AQI error
            'average_error': [],
            'cumulative_reward': [],
            'best_epoch_reward': -float('inf'),
            'epochs_trained': 0
        }
        
        # Initialize model
        self._initialize_model()
        logger.info("RL AQI Predictor initialized")
    
    def _initialize_model(self):
        """Initialize the prediction model"""
        # Using Gradient Boosting with learning rate adjustment
        self.model = GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,  # Lower for fine-tuning
            max_depth=7,
            min_samples_split=4,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42,
            verbose=0
        )
        
        self.feature_names = [
            'temperature', 'humidity', 'wind_speed', 'pressure', 'cloud_cover',
            'temp_squared', 'humidity_squared', 'wind_speed_inv',
            'temp_humidity', 'temp_wind_ratio',
            'day_of_year', 'month', 'day_of_week', 'is_weekend',
            'day_sin', 'day_cos',
            'aqi_lag1', 'aqi_lag2', 'aqi_lag3',
            'hour_of_day', 'hour_sin', 'hour_cos'
        ]
        
        logger.info(f"Model initialized with {len(self.feature_names)} features")
    
    def prepare_features(self, data):
        """
        Prepare features from raw data
        
        Args:
            data: Dict with weather and AQI information
            
        Returns:
            Feature array ready for prediction
        """
        features = {}
        
        # Basic weather features
        features['temperature'] = data.get('temperature', 70)
        features['humidity'] = data.get('humidity', 50)
        features['wind_speed'] = data.get('wind_speed', 5)
        features['pressure'] = data.get('pressure', 30)
        features['cloud_cover'] = data.get('cloud_cover', 50)
        
        # Polynomial features
        features['temp_squared'] = features['temperature'] ** 2
        features['humidity_squared'] = features['humidity'] ** 2
        features['wind_speed_inv'] = 1 / (features['wind_speed'] + 0.1)
        
        # Interaction features
        features['temp_humidity'] = features['temperature'] * features['humidity'] / 100
        features['temp_wind_ratio'] = features['temperature'] / (features['wind_speed'] + 1)
        
        # Time features
        timestamp = data.get('timestamp', datetime.now())
        if not isinstance(timestamp, datetime):
            timestamp = datetime.now()
        
        features['day_of_year'] = timestamp.timetofday()
        features['month'] = timestamp.month
        features['day_of_week'] = timestamp.weekday()
        features['is_weekend'] = 1 if timestamp.weekday() >= 5 else 0
        
        features['day_sin'] = np.sin(2 * np.pi * timestamp.timetuple().tm_yday / 365)
        features['day_cos'] = np.cos(2 * np.pi * timestamp.timetuple().tm_yday / 365)
        
        # Hour features
        hour = timestamp.hour
        features['hour_of_day'] = hour
        features['hour_sin'] = np.sin(2 * np.pi * hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * hour / 24)
        
        # Lagged AQI features
        features['aqi_lag1'] = data.get('aqi_lag1', data.get('current_aqi', 50))
        features['aqi_lag2'] = data.get('aqi_lag2', features['aqi_lag1'])
        features['aqi_lag3'] = data.get('aqi_lag3', features['aqi_lag1'])
        
        # Convert to array in correct order
        feature_array = np.array([features[name] for name in self.feature_names]).reshape(1, -1)
        
        return feature_array, features
    
    def calculate_reward(self, predicted_aqi, actual_aqi, predicted_weather=None, actual_weather=None):
        """
        Calculate reward based on prediction accuracy
        
        Reward structure:
        - Excellent (error <= 5): +10
        - Good (error <= 10): +5
        - Acceptable (error <= 15): +2
        - Poor (error <= 20): 0
        - Very Poor (error > 20): -10
        - Bonus for accurate weather predictions: +1 per variable
        
        Args:
            predicted_aqi: Predicted AQI value
            actual_aqi: Actual AQI value
            predicted_weather: Dict of predicted weather variables
            actual_weather: Dict of actual weather variables
            
        Returns:
            Total reward value
        """
        error = abs(predicted_aqi - actual_aqi)
        
        # Base AQI reward
        if error <= 5:
            reward = 10
            self.performance_metrics['accurate_predictions'] += 1
        elif error <= 10:
            reward = 5
            self.performance_metrics['good_predictions'] += 1
        elif error <= 15:
            reward = 2
        elif error <= 20:
            reward = 0
        else:
            reward = -10
            self.performance_metrics['poor_predictions'] += 1
        
        # Weather prediction bonus
        if predicted_weather and actual_weather:
            weather_vars = ['temperature', 'humidity', 'wind_speed', 'pressure', 'cloud_cover']
            for var in weather_vars:
                if var in predicted_weather and var in actual_weather:
                    pred_val = predicted_weather[var]
                    actual_val = actual_weather[var]
                    
                    # Different tolerance for different variables
                    if var == 'temperature':
                        tolerance = 5  # 5°F
                    elif var == 'humidity':
                        tolerance = 10  # 10%
                    elif var == 'wind_speed':
                        tolerance = 3  # 3 mph
                    elif var == 'pressure':
                        tolerance = 0.5  # 0.5 inHg
                    else:  # cloud_cover
                        tolerance = 15  # 15%
                    
                    if abs(pred_val - actual_val) <= tolerance:
                        reward += 1  # Bonus for accurate weather prediction
        
        return reward
    
    def store_experience(self, state, action, reward, next_state, actual_outcome):
        """
        Store an experience in the replay buffer
        
        Args:
            state: Feature dict at prediction time
            action: Predicted values
            reward: Calculated reward
            next_state: Feature dict after actual data received
            actual_outcome: Actual AQI and weather values
        """
        experience = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'actual_outcome': actual_outcome,
            'timestamp': datetime.now().isoformat()
        }
        
        self.experience_buffer.append(experience)
        self.total_reward += reward
        self.prediction_count += 1
        self.reward_history.append(reward)
        
        logger.info(f"Experience stored - Reward: {reward:.2f}, Total Reward: {self.total_reward:.2f}")
    
    def train_from_experiences(self, min_experiences=50, epochs=5):
        """
        Train the model using experiences from the buffer
        Uses experience replay for stable learning
        
        Args:
            min_experiences: Minimum experiences needed before training
            epochs: Number of training epochs
            
        Returns:
            Training results
        """
        if len(self.experience_buffer) < min_experiences:
            logger.warning(f"Need at least {min_experiences} experiences to train. Currently have {len(self.experience_buffer)}")
            return None
        
        logger.info(f"Training from {len(self.experience_buffer)} experiences...")
        
        # Extract training data from experiences
        X_train = []
        y_train = []
        weights = []  # Weight samples by their reward
        
        for exp in self.experience_buffer:
            # Create feature vector from state
            feature_vector = [exp['state'][name] for name in self.feature_names]
            X_train.append(feature_vector)
            
            # Target is the actual AQI
            y_train.append(exp['actual_outcome']['aqi'])
            
            # Weight by reward (normalized)
            # Good predictions get higher weight
            weight = 1.0 + (exp['reward'] / 20.0)  # Normalize rewards
            weight = max(0.1, weight)  # Minimum weight of 0.1
            weights.append(weight)
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        weights = np.array(weights)
        
        # Train model with weighted samples
        best_score = -float('inf')
        
        for epoch in range(epochs):
            # Sample with replacement, weighted by reward
            sample_indices = np.random.choice(
                len(X_train), 
                size=min(len(X_train), 500),  # Use up to 500 samples per epoch
                p=weights/weights.sum()
            )
            
            X_epoch = X_train[sample_indices]
            y_epoch = y_train[sample_indices]
            
            # Partial fit (warm start)
            if epoch == 0:
                self.model.fit(X_epoch, y_epoch)
            else:
                # For GradientBoosting, we need to create new estimators
                # This is a simplified approach - in production, use more sophisticated methods
                self.model.n_estimators += 10
                self.model.fit(X_train, y_train, sample_weight=weights)
            
            # Calculate epoch reward
            predictions = self.model.predict(X_train)
            epoch_reward = sum([
                self.calculate_reward(pred, actual, None, None)
                for pred, actual in zip(predictions, y_train)
            ])
            
            logger.info(f"Epoch {epoch + 1}/{epochs} - Reward: {epoch_reward:.2f}")
            
            if epoch_reward > best_score:
                best_score = epoch_reward
                self.save_model()
        
        # Update performance metrics
        self.performance_metrics['epochs_trained'] += epochs
        self.performance_metrics['best_epoch_reward'] = max(
            self.performance_metrics['best_epoch_reward'],
            best_score
        )
        self.performance_metrics['cumulative_reward'].append(self.total_reward)
        
        avg_error = np.mean([abs(self.model.predict([X_train[i]])[0] - y_train[i]) for i in range(len(X_train))])
        self.performance_metrics['average_error'].append(avg_error)
        
        logger.info(f"Training complete - Best Reward: {best_score:.2f}, Avg Error: {avg_error:.2f}")
        
        return {
            'epochs': epochs,
            'samples_used': len(X_train),
            'best_reward': best_score,
            'average_error': avg_error,
            'total_experiences': len(self.experience_buffer)
        }
    
    def predict(self, data):
        """
        Make a prediction
        
        Args:
            data: Dict with current weather and AQI
            
        Returns:
            Predicted AQI value
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        feature_array, _ = self.prepare_features(data)
        prediction = self.model.predict(feature_array)[0]
        
        # Clip to valid AQI range
        prediction = np.clip(prediction, 0, 500)
        
        return prediction
    
    def update_with_actual(self, prediction_data, actual_data):
        """
        Update model with actual outcome
        This is where the reinforcement learning happens
        
        Args:
            prediction_data: Dict with prediction details
            actual_data: Dict with actual AQI and weather
            
        Returns:
            Reward received
        """
        # Calculate reward
        reward = self.calculate_reward(
            prediction_data['predicted_aqi'],
            actual_data['aqi'],
            prediction_data.get('predicted_weather'),
            actual_data.get('weather')
        )
        
        # Store experience
        self.store_experience(
            state=prediction_data['features'],
            action=prediction_data['predicted_aqi'],
            reward=reward,
            next_state=self.prepare_features(actual_data)[1],
            actual_outcome=actual_data
        )
        
        # Update metrics
        self.performance_metrics['total_predictions'] += 1
        
        # Auto-train if we have enough experiences
        if len(self.experience_buffer) >= 100 and len(self.experience_buffer) % 50 == 0:
            logger.info("Auto-training triggered...")
            self.train_from_experiences(min_experiences=50, epochs=3)
        
        return reward
    
    def save_model(self, filename=None):
        """Save model and all RL state"""
        if filename is None:
            filename = self.model_path
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'experience_buffer': list(self.experience_buffer),
            'total_reward': self.total_reward,
            'prediction_count': self.prediction_count,
            'reward_history': self.reward_history,
            'performance_metrics': self.performance_metrics,
            'saved_at': datetime.now().isoformat()
        }
        
        joblib.dump(model_data, filename)
        logger.info(f"RL Model saved to {filename}")
    
    def load_model(self, filename=None):
        """Load model and RL state"""
        if filename is None:
            filename = self.model_path
        
        if not os.path.exists(filename):
            logger.warning(f"No saved model found at {filename}")
            return False
        
        model_data = joblib.load(filename)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.experience_buffer = deque(model_data['experience_buffer'], maxlen=1000)
        self.total_reward = model_data['total_reward']
        self.prediction_count = model_data['prediction_count']
        self.reward_history = model_data['reward_history']
        self.performance_metrics = model_data['performance_metrics']
        
        logger.info(f"RL Model loaded from {filename}")
        logger.info(f"Total experiences: {len(self.experience_buffer)}")
        logger.info(f"Total reward: {self.total_reward:.2f}")
        
        return True
    
    def get_performance_summary(self):
        """Get a summary of model performance"""
        if self.prediction_count == 0:
            return "No predictions made yet"
        
        accuracy_rate = (self.performance_metrics['accurate_predictions'] / 
                        self.performance_metrics['total_predictions'] * 100)
        
        good_rate = (self.performance_metrics['good_predictions'] / 
                    self.performance_metrics['total_predictions'] * 100)
        
        avg_reward = self.total_reward / self.prediction_count
        
        return {
            'total_predictions': self.performance_metrics['total_predictions'],
            'accuracy_rate': f"{accuracy_rate:.1f}%",
            'good_predictions_rate': f"{good_rate:.1f}%",
            'poor_predictions': self.performance_metrics['poor_predictions'],
            'average_reward': f"{avg_reward:.2f}",
            'total_reward': f"{self.total_reward:.2f}",
            'experiences_stored': len(self.experience_buffer),
            'epochs_trained': self.performance_metrics['epochs_trained']
        }


# Testing and demonstration
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 60)
    print("RL AQI PREDICTOR - Demonstration")
    print("=" * 60)
    
    # Initialize predictor
    predictor = RLAQIPredictor()
    
    # Generate synthetic training data
    print("\nGenerating synthetic experiences...")
    for i in range(200):
        # Simulate a prediction scenario
        hour = i % 24
        day = i // 24
        
        current_data = {
            'temperature': 70 + 10 * np.sin(hour * np.pi / 12) + np.random.normal(0, 2),
            'humidity': 60 + 15 * np.cos(hour * np.pi / 12) + np.random.normal(0, 5),
            'wind_speed': 5 + np.random.exponential(2),
            'pressure': 30 + np.random.normal(0, 0.2),
            'cloud_cover': np.random.uniform(0, 100),
            'current_aqi': 50 + np.random.normal(0, 10),
            'timestamp': datetime.now() + timedelta(hours=i)
        }
        
        # Make prediction
        features, feature_dict = predictor.prepare_features(current_data)
        
        # For initial predictions before model is trained, use simple heuristic
        if i < 50:
            predicted_aqi = current_data['current_aqi'] + np.random.normal(0, 5)
        else:
            predicted_aqi = predictor.predict(current_data)
        
        # Simulate actual outcome (with some correlation to prediction)
        actual_aqi = predicted_aqi + np.random.normal(0, 8)
        actual_aqi = np.clip(actual_aqi, 10, 200)
        
        # Store experience and get reward
        prediction_data = {
            'predicted_aqi': predicted_aqi,
            'features': feature_dict
        }
        
        actual_data = {
            'aqi': actual_aqi,
            'weather': current_data
        }
        
        reward = predictor.update_with_actual(prediction_data, actual_data)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1} predictions...")
    
    # Manual training
    print("\nTraining from experiences...")
    results = predictor.train_from_experiences(min_experiences=50, epochs=10)
    
    print("\n" + "=" * 60)
    print("TRAINING RESULTS")
    print("=" * 60)
    print(json.dumps(results, indent=2))
    
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    print(json.dumps(predictor.get_performance_summary(), indent=2))
    
    # Save model
    predictor.save_model()
    print("\n✅ Model saved successfully!")