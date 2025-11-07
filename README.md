# Air Quality Health Prediction System

Machine learning system that predicts dangerous air quality levels 24-48 hours in advance and provides health recommendations for vulnerable populations.

## Features
- Real-time air quality monitoring via AirNow API
- Weather data integration (NOAA and wttr.in)
- ML-based AQI prediction
- 7-day forecasting
- Personalized health recommendations
- Historical data analysis via EPA API

## Setup

### 1. Get API Keys
- AirNow API: https://docs.airnowapi.org/ (Free)
- EPA API: Just need email registration

### 2. Installation
```bash
# Clone repository
git clone <your-repo>
cd air-quality-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.template .env
# Edit .env with your API keys

# Create data directories
mkdir -p data/raw data/processed data/trained_models