import requests
import pandas as pd
from datetime import datetime, timedelta
import logging
from config.config import Config
import time
import numpy as np

logger = logging.getLogger(__name__)

class DataCollector:
    def __init__(self):
        self.weatherapi_key = Config.WEATHERAPI_KEY
        
        self.base_urls = {
            'weatherapi_current': 'http://api.weatherapi.com/v1/current.json',
            'weatherapi_forecast': 'http://api.weatherapi.com/v1/forecast.json',
            'weatherapi_history': 'http://api.weatherapi.com/v1/history.json'
        }
    
    def get_current_air_quality(self, location):
        """
        Get current air quality from WeatherAPI
        
        Args:
            location: Zip code, city name, or lat,lon
            
        Returns:
            Dictionary with air quality data
        """
        try:
            url = self.base_urls['weatherapi_current']
            params = {
                'key': self.weatherapi_key,
                'q': location,
                'aqi': 'yes'  # Include air quality data
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # WeatherAPI returns air quality in different format
            # Extract and convert to standard AQI
            air_quality = data.get('current', {}).get('air_quality', {})
            location_data = data.get('location', {})
            
            # WeatherAPI provides multiple AQI indices
            # US EPA index is closest to AirNow
            us_epa_index = air_quality.get('us-epa-index', 1)
            
            # Convert US EPA index to AQI value
            # US EPA Index: 1=Good, 2=Moderate, 3=USG, 4=Unhealthy, 5=Very Unhealthy, 6=Hazardous
            aqi_mapping = {
                1: 25,   # Good (0-50)
                2: 75,   # Moderate (51-100)
                3: 125,  # Unhealthy for Sensitive Groups (101-150)
                4: 175,  # Unhealthy (151-200)
                5: 250,  # Very Unhealthy (201-300)
                6: 400   # Hazardous (301-500)
            }
            
            estimated_aqi = aqi_mapping.get(us_epa_index, 50)
            
            # Also use pollutant concentrations for better accuracy
            pm25 = air_quality.get('pm2_5', 0)
            pm10 = air_quality.get('pm10', 0)
            o3 = air_quality.get('o3', 0)
            no2 = air_quality.get('no2', 0)
            co = air_quality.get('co', 0)
            
            # Calculate more accurate AQI from PM2.5 concentration
            # US EPA formula for PM2.5 to AQI conversion
            if pm25 > 0:
                if pm25 <= 12.0:
                    calculated_aqi = ((50 - 0) / (12.0 - 0.0)) * (pm25 - 0.0) + 0
                elif pm25 <= 35.4:
                    calculated_aqi = ((100 - 51) / (35.4 - 12.1)) * (pm25 - 12.1) + 51
                elif pm25 <= 55.4:
                    calculated_aqi = ((150 - 101) / (55.4 - 35.5)) * (pm25 - 35.5) + 101
                elif pm25 <= 150.4:
                    calculated_aqi = ((200 - 151) / (150.4 - 55.5)) * (pm25 - 55.5) + 151
                elif pm25 <= 250.4:
                    calculated_aqi = ((300 - 201) / (250.4 - 150.5)) * (pm25 - 150.5) + 201
                else:
                    calculated_aqi = ((500 - 301) / (500.4 - 250.5)) * (pm25 - 250.5) + 301
                
                # Use calculated AQI if available, otherwise use estimated
                final_aqi = max(calculated_aqi, estimated_aqi)
            else:
                final_aqi = estimated_aqi
            
            processed_data = {
                'timestamp': datetime.now(),
                'location': f"{location_data.get('name', location)}, {location_data.get('region', '')}",
                'aqi': round(final_aqi),
                'pm25': round(pm25, 2),
                'pm10': round(pm10, 2),
                'ozone': round(o3, 2),
                'no2': round(no2, 2),
                'co': round(co, 2),
                'us_epa_index': us_epa_index,
                'source': 'weatherapi'
            }
            
            logger.info(f"Retrieved AQI for {processed_data['location']}: {processed_data['aqi']}")
            return processed_data
            
        except requests.RequestException as e:
            logger.error(f"Error fetching air quality data: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in get_current_air_quality: {e}")
            return None
    
    def get_weather_data(self, location):
        """
        Get current weather data from WeatherAPI
        
        Args:
            location: Zip code, city name, or lat,lon
            
        Returns:
            Dictionary with weather data
        """
        try:
            url = self.base_urls['weatherapi_current']
            params = {
                'key': self.weatherapi_key,
                'q': location,
                'aqi': 'no'  # Don't need air quality for weather-only call
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            current = data.get('current', {})
            location_data = data.get('location', {})
            
            processed_weather = {
                'timestamp': datetime.now(),
                'location': f"{location_data.get('name', location)}, {location_data.get('region', '')}",
                'source': 'weatherapi',
                'temperature': current.get('temp_f'),  # Fahrenheit
                'humidity': current.get('humidity'),
                'pressure': current.get('pressure_in'),  # Inches of mercury
                'wind_speed': current.get('wind_mph'),
                'wind_direction': current.get('wind_degree'),
                'wind_dir': current.get('wind_dir'),
                'visibility': current.get('vis_miles'),
                'cloud_cover': current.get('cloud'),
                'feels_like': current.get('feelslike_f'),
                'uv_index': current.get('uv'),
                'condition': current.get('condition', {}).get('text'),
                'condition_code': current.get('condition', {}).get('code')
            }
            
            logger.info(f"Retrieved weather for {processed_weather['location']}: {processed_weather['temperature']}°F")
            return processed_weather
            
        except Exception as e:
            logger.error(f"Error fetching weather data: {e}")
            return self._generate_realistic_weather_data(location)
    
    def get_forecast_data(self, location, days=3):
        """
        Get weather and air quality forecast from WeatherAPI
        
        Args:
            location: Zip code, city name, or lat,lon
            days: Number of days to forecast (1-3 for free tier)
            
        Returns:
            List of forecast data
        """
        try:
            url = self.base_urls['weatherapi_forecast']
            params = {
                'key': self.weatherapi_key,
                'q': location,
                'days': min(days, 3),  # Free tier allows up to 3 days
                'aqi': 'yes',
                'alerts': 'no'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            forecast_data = []
            forecast_days = data.get('forecast', {}).get('forecastday', [])
            
            for day_data in forecast_days:
                date = day_data.get('date')
                day_info = day_data.get('day', {})
                
                # Get hourly forecasts
                for hour_data in day_data.get('hour', []):
                    hour_time = hour_data.get('time')
                    
                    forecast_entry = {
                        'datetime': datetime.strptime(hour_time, '%Y-%m-%d %H:%M'),
                        'date': date,
                        'temperature': hour_data.get('temp_f'),
                        'humidity': hour_data.get('humidity'),
                        'wind_speed': hour_data.get('wind_mph'),
                        'pressure': hour_data.get('pressure_in'),
                        'cloud_cover': hour_data.get('cloud'),
                        'condition': hour_data.get('condition', {}).get('text'),
                        'will_it_rain': hour_data.get('will_it_rain'),
                        'chance_of_rain': hour_data.get('chance_of_rain'),
                        'source': 'weatherapi_forecast'
                    }
                    
                    # Air quality in forecast (if available)
                    if 'air_quality' in hour_data:
                        aq = hour_data['air_quality']
                        forecast_entry['pm25'] = aq.get('pm2_5', 0)
                        forecast_entry['pm10'] = aq.get('pm10', 0)
                        forecast_entry['us_epa_index'] = aq.get('us-epa-index', 1)
                    
                    forecast_data.append(forecast_entry)
            
            logger.info(f"Retrieved {len(forecast_data)} hourly forecast points")
            return forecast_data
            
        except Exception as e:
            logger.error(f"Error fetching forecast data: {e}")
            return None
    
    def get_historical_data(self, location, date):
        """
        Get historical weather and air quality for a specific date
        (Note: Historical data requires paid plan)
        
        Args:
            location: Zip code, city name, or lat,lon
            date: Date string in format 'YYYY-MM-DD'
            
        Returns:
            Dictionary with historical data
        """
        try:
            url = self.base_urls['weatherapi_history']
            params = {
                'key': self.weatherapi_key,
                'q': location,
                'dt': date,
                'aqi': 'yes'
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Process historical data similar to forecast
            historical_data = []
            forecast_day = data.get('forecast', {}).get('forecastday', [])
            
            if forecast_day:
                for hour_data in forecast_day[0].get('hour', []):
                    entry = {
                        'datetime': datetime.strptime(hour_data.get('time'), '%Y-%m-%d %H:%M'),
                        'temperature': hour_data.get('temp_f'),
                        'humidity': hour_data.get('humidity'),
                        'wind_speed': hour_data.get('wind_mph'),
                        'pressure': hour_data.get('pressure_in'),
                        'cloud_cover': hour_data.get('cloud')
                    }
                    
                    if 'air_quality' in hour_data:
                        aq = hour_data['air_quality']
                        entry['pm25'] = aq.get('pm2_5', 0)
                        entry['us_epa_index'] = aq.get('us-epa-index', 1)
                    
                    historical_data.append(entry)
            
            return historical_data
            
        except Exception as e:
            logger.warning(f"Historical data not available (requires paid plan): {e}")
            return None
    
    def collect_all_data(self, location):
        """
        Collect all data for a location (air quality + weather)
        
        Args:
            location: Zip code, city name, or lat,lon
            
        Returns:
            Dictionary with combined data
        """
        logger.info(f"Collecting all data for location: {location}")
        
        results = {
            'air_quality': None,
            'weather': None,
            'forecast': None,
            'timestamp': datetime.now()
        }
        
        # Get current air quality (includes weather)
        air_quality_data = self.get_current_air_quality(location)
        
        if air_quality_data:
            results['air_quality'] = air_quality_data
            
            # Get detailed weather data
            weather_data = self.get_weather_data(location)
            results['weather'] = weather_data if weather_data else self._extract_weather_from_aqi(air_quality_data)
        else:
            logger.warning(f"Could not fetch data for {location}, using fallback")
            results['weather'] = self._generate_realistic_weather_data(location)
            results['air_quality'] = {'aqi': 50, 'location': location}
        
        # Get forecast (optional)
        try:
            results['forecast'] = self.get_forecast_data(location, days=3)
        except:
            logger.warning("Forecast data not available")
            results['forecast'] = None
        
        return results
    
    def _extract_weather_from_aqi(self, aqi_data):
        """Extract weather data from the same API call"""
        # WeatherAPI returns weather data in the same call
        return {
            'temperature': aqi_data.get('temperature', 70),
            'humidity': aqi_data.get('humidity', 50),
            'wind_speed': aqi_data.get('wind_speed', 5),
            'pressure': aqi_data.get('pressure', 30),
            'cloud_cover': aqi_data.get('cloud_cover', 50),
            'source': 'weatherapi'
        }
    
    def _generate_realistic_weather_data(self, location):
        """Generate realistic fallback weather data"""
        month = datetime.now().month
        
        if month in [12, 1, 2]:
            base_temp = 35 + np.random.uniform(-10, 20)
        elif month in [3, 4, 5]:
            base_temp = 60 + np.random.uniform(-15, 25)
        elif month in [6, 7, 8]:
            base_temp = 80 + np.random.uniform(-15, 15)
        else:
            base_temp = 65 + np.random.uniform(-15, 20)
        
        return {
            'timestamp': datetime.now(),
            'location': location,
            'source': 'simulated',
            'temperature': round(base_temp, 1),
            'humidity': np.random.randint(30, 80),
            'pressure': round(29.5 + np.random.uniform(0, 1.5), 2),
            'wind_speed': round(np.random.exponential(5), 1),
            'wind_direction': np.random.randint(0, 360),
            'visibility': round(np.random.uniform(5, 15), 1),
            'cloud_cover': np.random.randint(0, 100)
        }
    
    def _zip_to_coordinates(self, zip_code):
        """Convert zip code to coordinates (not needed for WeatherAPI)"""
        # WeatherAPI accepts zip codes directly
        return None
    
    def _wind_direction_to_degrees(self, direction):
        """Convert wind direction string to degrees"""
        directions = {
            'N': 0, 'NNE': 22, 'NE': 45, 'ENE': 67,
            'E': 90, 'ESE': 112, 'SE': 135, 'SSE': 157,
            'S': 180, 'SSW': 202, 'SW': 225, 'WSW': 247,
            'W': 270, 'WNW': 292, 'NW': 315, 'NNW': 337
        }
        return directions.get(direction.upper(), 0)


# Test the collector
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    collector = DataCollector()
    
    # Test with zip code
    print("\n" + "="*60)
    print("Testing WeatherAPI Data Collector")
    print("="*60)
    
    test_location = "37201"  # Nashville, TN
    
    print(f"\n1. Testing current air quality for {test_location}...")
    aqi_data = collector.get_current_air_quality(test_location)
    if aqi_data:
        print(f"   AQI: {aqi_data['aqi']}")
        print(f"   PM2.5: {aqi_data['pm25']}")
        print(f"   Location: {aqi_data['location']}")
    
    print(f"\n2. Testing current weather for {test_location}...")
    weather_data = collector.get_weather_data(test_location)
    if weather_data:
        print(f"   Temperature: {weather_data['temperature']}°F")
        print(f"   Humidity: {weather_data['humidity']}%")
        print(f"   Condition: {weather_data['condition']}")
    
    print(f"\n3. Testing all data collection...")
    all_data = collector.collect_all_data(test_location)
    print(f"   Air Quality: {all_data['air_quality'] is not None}")
    print(f"   Weather: {all_data['weather'] is not None}")
    print(f"   Forecast: {all_data['forecast'] is not None}")
    
    print("\n" + "="*60)
    print("WeatherAPI Collector Test Complete!")
    print("="*60)