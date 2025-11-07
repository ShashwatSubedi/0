import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    
    # API Keys - WeatherAPI.com (provides both weather and air quality)
    WEATHERAPI_KEY = os.environ.get('WEATHERAPI_KEY') or 'a9bde9dfd8cd42c1aef222101250211'
    
    # Legacy API Keys (deprecated - keeping for backwards compatibility)
    AIRNOW_API_KEY = os.environ.get('AIRNOW_API_KEY')
    EPA_API_EMAIL = os.environ.get('EPA_API_EMAIL')
    
    # Database
    SQLALCHEMY_DATABASE_URI = os.environ.get('DATABASE_URL') or 'sqlite:///air_quality.db'
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Cache settings
    CACHE_TYPE = 'simple'
    CACHE_DEFAULT_TIMEOUT = 300
    
    # Model settings
    MODEL_UPDATE_INTERVAL = 3600
    PREDICTION_HORIZON = 48
    
    # WeatherAPI Settings
    WEATHERAPI_BASE_URL = 'http://api.weatherapi.com/v1'
    WEATHERAPI_RATE_LIMIT = 1000000  # 1M calls/month on free tier
    WEATHERAPI_CALLS_PER_DAY = 33000  # Approximate daily limit

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False
    # In production, always use environment variables
    WEATHERAPI_KEY = os.environ.get('WEATHERAPI_KEY')
    if not WEATHERAPI_KEY:
        raise ValueError("WEATHERAPI_KEY environment variable must be set in production")

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}