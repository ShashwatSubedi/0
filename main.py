import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import warnings
warnings.filterwarnings('ignore')

from datetime import datetime, timedelta
import json
plt.style.use('default')
sns.set_palette("husl")

print("Air Quality Health Prediction Project - Starting Up!")
print("=" * 50)

# Step 1: Data Collection Setup
print("\n STEP 1: Setting Up Data Collection")
print("-" * 30)

class AirQualityDataCollector:
    """Handles data collection from various APIs"""
    
    def __init__(self):
        self.base_urls = {
            'airnow': 'https://www.airnowapi.org/aq/observation/zipCode/current/',
            'openweather': 'http://api.openweathermap.org/data/2.5/weather',
            'epa': 'https://aqs.epa.gov/data/api'
        }
        print("Data collector initialized")
        print("Ready to collect from EPA AirNow, Weather APIs, and historical data")
    
    def get_current_air_quality(self, zip_code, api_key):
        """Get current air quality for a zip code"""
        try:
            url = f"{self.base_urls['airnow']}?format=application/json&zipCode={zip_code}&distance=25&API_KEY={api_key}"
            # Note: You'll need to get a free API key from airnowapi.org
            print(f"Checking air quality for zip code: {zip_code}")
            # Placeholder for actual API call
            return {"status": "ready_for_api_key", "zip_code": zip_code}
        except Exception as e:
            print(f"Error fetching air quality data: {e}")
            return None
    
    def create_sample_data(self):
        """Create sample historical data for development"""
        print("Creating sample historical data for development...")
        
        # Generate 2 years of daily data
        dates = pd.date_range(start='2022-01-01', end='2024-01-01', freq='D')
        
        # Simulate realistic air quality patterns
        np.random.seed(42)
        
        sample_data = []
        for date in dates:
            # Seasonal patterns (summer wildfires, winter inversions)
            seasonal_factor = 1.2 if date.month in [7, 8, 9] else 1.0
            winter_factor = 1.1 if date.month in [12, 1, 2] else 1.0
            
            # Weekend vs weekday (less traffic on weekends)
            weekday_factor = 0.9 if date.weekday() >= 5 else 1.0
            
            # Base AQI with realistic variation
            base_aqi = np.random.normal(45, 15) * seasonal_factor * winter_factor * weekday_factor
            base_aqi = max(0, min(200, base_aqi))  # Clamp between 0-200
            
            # Weather factors
            temp = 65 + 15 * np.sin(2 * np.pi * (date.dayofyear - 80) / 365) + np.random.normal(0, 5)
            humidity = np.random.normal(55, 15)
            wind_speed = np.random.exponential(8)
            
            sample_data.append({
                'date': date,
                'aqi': round(base_aqi),
                'pm25': round(base_aqi * 0.6, 1),
                'ozone': round(base_aqi * 0.8, 1),
                'temperature': round(temp, 1),
                'humidity': round(max(0, min(100, humidity)), 1),
                'wind_speed': round(wind_speed, 1),
                'is_weekend': date.weekday() >= 5,
                'season': ['Winter', 'Spring', 'Summer', 'Fall'][(date.month-1)//3],
                'health_risk': 'Good' if base_aqi <= 50 else 
                              'Moderate' if base_aqi <= 100 else 
                              'Unhealthy for Sensitive' if base_aqi <= 150 else 'Unhealthy'
            })
        
        df = pd.DataFrame(sample_data)
        print(f" Created {len(df)} days of sample data")
        return df

# Step 2: Initial Data Exploration
print("\nSTEP 2: Data Exploration Setup")
print("-" * 30)

def explore_air_quality_data(df):
    """Basic exploration of air quality data"""
    print("Data Overview:")
    print(f"   • Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"   • Total records: {len(df)}")
    print(f"   • Average AQI: {df['aqi'].mean():.1f}")
    print(f"   • AQI range: {df['aqi'].min()}-{df['aqi'].max()}")
    
    print("\n Health Risk Distribution:")
    risk_counts = df['health_risk'].value_counts()
    for risk, count in risk_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   • {risk}: {count} days ({percentage:.1f}%)")
    
    return df.describe()

# Step 3: Visualization Setup
print("\n STEP 3: Visualization Functions")
print("-" * 30)

def create_basic_visualizations(df):
    """Create initial exploratory visualizations"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Air Quality Data Exploration', fontsize=16, fontweight='bold')
    
    # AQI over time
    axes[0, 0].plot(df['date'], df['aqi'], alpha=0.7, color='steelblue')
    axes[0, 0].set_title('Air Quality Index Over Time')
    axes[0, 0].set_ylabel('AQI')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # AQI distribution
    axes[0, 1].hist(df['aqi'], bins=30, color='lightcoral', alpha=0.7, edgecolor='black')
    axes[0, 1].set_title('AQI Distribution')
    axes[0, 1].set_xlabel('AQI Value')
    axes[0, 1].set_ylabel('Frequency')
    
    # Seasonal patterns
    seasonal_avg = df.groupby('season')['aqi'].mean().sort_values(ascending=False)
    axes[1, 0].bar(seasonal_avg.index, seasonal_avg.values, color='lightgreen', alpha=0.8)
    axes[1, 0].set_title('Average AQI by Season')
    axes[1, 0].set_ylabel('Average AQI')
    
    # Weekend vs Weekday
    weekend_avg = df.groupby('is_weekend')['aqi'].mean()
    labels = ['Weekday', 'Weekend']
    axes[1, 1].bar(labels, weekend_avg.values, color=['orange', 'purple'], alpha=0.8)
    axes[1, 1].set_title('Average AQI: Weekday vs Weekend')
    axes[1, 1].set_ylabel('Average AQI')
    
    plt.tight_layout()
    return fig

# Step 4: Feature Engineering Foundation
print("\n STEP 4: Feature Engineering Setup")
print("-" * 30)

def create_basic_features(df):
    """Create initial features for ML models"""
    print(" Creating basic features...")
    
    # Time-based features
    df['day_of_year'] = df['date'].dt.dayofyear
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.dayofweek
    
    # Lagged features (previous days' AQI)
    df = df.sort_values('date')
    df['aqi_lag1'] = df['aqi'].shift(1)
    df['aqi_lag2'] = df['aqi'].shift(2)
    df['aqi_lag3'] = df['aqi'].shift(3)
    
    # Rolling averages
    df['aqi_7day_avg'] = df['aqi'].rolling(window=7, min_periods=1).mean()
    df['aqi_30day_avg'] = df['aqi'].rolling(window=30, min_periods=1).mean()
    
    # Weather interaction features
    df['temp_humidity_interaction'] = df['temperature'] * df['humidity'] / 100
    df['wind_temp_ratio'] = df['wind_speed'] / (df['temperature'] + 273.15)  # Normalize by absolute temp
    
    print(f" Added {len(df.columns) - 9} new features")  # Original had 9 columns
    return df

# Step 5: ML Model Foundation
print("\n STEP 5: Machine Learning Setup")
print("-" * 30)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

def prepare_ml_data(df):
    """Prepare data for machine learning"""
    print(" Preparing data for ML models...")
    
    # Select features for modeling
    feature_columns = ['temperature', 'humidity', 'wind_speed', 'day_of_year', 
                      'month', 'day_of_week', 'is_weekend', 'aqi_lag1', 'aqi_lag2', 
                      'aqi_lag3', 'aqi_7day_avg', 'temp_humidity_interaction']
    
    # Remove rows with NaN (due to lagged features)
    ml_data = df.dropna()
    
    X = ml_data[feature_columns]
    y = ml_data['aqi']
    
    print(f"   • Features: {len(feature_columns)}")
    print(f"   • Training samples: {len(X)}")
    
    return X, y, ml_data

def train_baseline_models(X, y):
    """Train initial baseline models"""
    print(" Training baseline models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)
    
    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    
    print(f" Model Performance:")
    print(f"   Linear Regression - MAE: {lr_mae:.2f}, R²: {lr_r2:.3f}")
    print(f"   Random Forest     - MAE: {rf_mae:.2f}, R²: {rf_r2:.3f}")
    
    return {
        'lr_model': lr_model, 'rf_model': rf_model,
        'X_test': X_test, 'y_test': y_test,
        'lr_pred': lr_pred, 'rf_pred': rf_pred
    }

# Main execution
if __name__ == "__main__":
    print("\n RUNNING PROJECT INITIALIZATION")
    print("=" * 50)
    
    # Initialize data collector
    collector = AirQualityDataCollector()
    
    # Create sample data for development
    print("\n Creating sample dataset...")
    df = collector.create_sample_data()
    
    # Explore the data
    print("\n Exploring data...")
    stats = explore_air_quality_data(df)
    
    # Create features
    print("\n Engineering features...")
    df_with_features = create_basic_features(df)
    
    # Prepare ML data
    print("\n Preparing ML data...")
    X, y, ml_data = prepare_ml_data(df_with_features)
    
    # Train baseline models
    print("\n Training baseline models...")
    models = train_baseline_models(X, y)
    
    print("\n PROJECT INITIALIZATION COMPLETE!")
    print("=" * 50)
    print("Next steps:")
    print("• Run create_basic_visualizations(df) to see data patterns")
    print("• Get real API keys for live data collection")
    print("• Expand feature engineering with more weather interactions")
    print("• Implement time series cross-validation")
    print("• Add LSTM models for temporal patterns")
    print("• Create health impact prediction models")
    
    # Store key variables for continued work
    project_data = {
        'original_df': df,
        'featured_df': df_with_features,
        'ml_data': ml_data,
        'X': X, 'y': y,
        'models': models,
        'collector': collector
    }
    
    print(f"\n Data stored in 'project_data' dictionary")
    print(f"   • Original data: {len(df)} records")
    print(f"   • ML-ready data: {len(ml_data)} records") 
    print(f"   • Features: {len(X.columns)}")