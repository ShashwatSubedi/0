import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import requests
import time
import json
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)

class MultiYearBootstrapper:
    """
    Bootstrap RL system with YEARS of historical data using FREE APIs:
    - OpenAQ v3: Multi-year air quality data by location (requires FREE API key)
    - Open-Meteo: 46+ years of weather data (completely free, no key!)
    """
    
    def __init__(self, openaq_api_key, db_path='data/datasets/predictions.db'):
        self.openaq_api_key = openaq_api_key
        self.db_path = db_path
        
        # Updated to OpenAQ API v3
        self.openaq_api = 'https://api.openaq.org/v3'
        self.open_meteo_api = 'https://archive-api.open-meteo.com/v1/archive'
        
    def fetch_openaq_locations_v3(self, city):
        """
        Find monitoring locations using OpenAQ v3 API
        Note: v3 doesn't have 'city' parameter, so we search by country/coordinates
        """
        print(f"\n[LOCATIONS] Finding monitoring stations near {city} (OpenAQ v3)...")
        
        # City to coordinates mapping (major US cities)
        city_coords = {
            'los angeles': (34.0522, -118.2437),
            'new york': (40.7128, -74.0060),
            'chicago': (41.8781, -87.6298),
            'houston': (29.7604, -95.3698),
            'phoenix': (33.4484, -112.0740),
            'philadelphia': (39.9526, -75.1652),
            'san antonio': (29.4241, -98.4936),
            'san diego': (32.7157, -117.1611),
            'dallas': (32.7767, -96.7970),
            'denver': (39.7392, -104.9903),
            'seattle': (47.6062, -122.3321),
            'boston': (42.3601, -71.0589),
            'nashville': (36.1627, -86.7816),
            'portland': (45.5152, -122.6784),
            'las vegas': (36.1699, -115.1398),
            'detroit': (42.3314, -83.0458),
            'miami': (25.7617, -80.1918)
        }
        
        city_lower = city.lower()
        if city_lower not in city_coords:
            print(f"   [WARNING] '{city}' not in predefined list. Using default Los Angeles.")
            print(f"   Available cities: {', '.join(city_coords.keys())}")
            city_lower = 'los angeles'
        
        lat, lon = city_coords[city_lower]
        print(f"   Searching near coordinates: ({lat}, {lon})")
        
        try:
            url = f"{self.openaq_api}/locations"
            params = {
                'limit': 100,
                'page': 1,
                'coordinates': f"{lat},{lon}",
                'radius': 25000,  # 25km radius (API maximum)
                'order_by': 'id'
            }
            
            headers = {
                'X-API-Key': self.openaq_api_key
            }
            
            response = requests.get(url, params=params, headers=headers, timeout=15)
            
            if response.status_code == 200:
                data = response.json()
                results = data.get('results', [])
                
                locations = []
                for result in results:
                    coords = result.get('coordinates', {})
                    if coords.get('latitude') and coords.get('longitude'):
                        location = {
                            'id': result.get('id'),
                            'name': result.get('name'),
                            'city': city,
                            'country': result.get('country', {}).get('name'),
                            'latitude': coords.get('latitude'),
                            'longitude': coords.get('longitude'),
                            'sensors': result.get('sensors', [])
                        }
                        locations.append(location)
                
                print(f"   [OK] Found {len(locations)} monitoring locations")
                for i, loc in enumerate(locations[:5], 1):
                    sensors = [s.get('parameter', {}).get('name') for s in loc['sensors'][:3]]
                    print(f"      {i}. {loc['name']} - {', '.join(sensors)}")
                if len(locations) > 5:
                    print(f"      ... and {len(locations) - 5} more")
                
                return locations
            else:
                print(f"   [ERROR] API error: {response.status_code}")
                print(f"   Response: {response.text[:200]}")
                return []
                
        except Exception as e:
            print(f"   [ERROR] Error: {e}")
            logger.error(f"Location fetch error: {e}", exc_info=True)
            return []
    
    def fetch_openaq_hourly_v3(self, location_id, days_back=365):
        """
        Fetch hourly averaged data from OpenAQ v3 API
        v3 provides hourly averages which are perfect for our needs
        API limit is 1000 records per request, so we need to paginate
        """
        print(f"\n[AIR QUALITY] Fetching hourly data (location {location_id})...")
        
        historical_data = []
        
        try:
            # Calculate date range
            date_to = datetime.now()
            date_from = date_to - timedelta(days=days_back)
            
            # Get sensors for this location first
            url = f"{self.openaq_api}/locations/{location_id}"
            headers = {'X-API-Key': self.openaq_api_key}
            response = requests.get(url, headers=headers, timeout=15)
            
            if response.status_code != 200:
                print(f"   [ERROR] Could not get location details: {response.status_code}")
                return []
            
            location_data = response.json()
            sensors = location_data.get('results', [{}])[0].get('sensors', [])
            
            # Find PM2.5 sensor
            pm25_sensor = None
            for sensor in sensors:
                param = sensor.get('parameter', {})
                if param.get('name') == 'pm25':
                    pm25_sensor = sensor.get('id')
                    break
            
            if not pm25_sensor:
                print(f"   [ERROR] No PM2.5 sensor found at this location")
                return []
            
            print(f"   Found PM2.5 sensor ID: {pm25_sensor}")
            print(f"   Fetching from {date_from.date()} to {date_to.date()}...")
            
            # Fetch hourly data with pagination (limit is 1000 per request)
            hours_url = f"{self.openaq_api}/sensors/{pm25_sensor}/hours"
            page = 1
            total_fetched = 0
            max_pages = 50  # Safety limit to avoid infinite loops
            
            while page <= max_pages:
                params = {
                    'date_from': date_from.strftime('%Y-%m-%d'),
                    'date_to': date_to.strftime('%Y-%m-%d'),
                    'limit': 1000,  # API maximum
                    'page': page
                }
                
                try:
                    response = requests.get(hours_url, params=params, headers=headers, timeout=30)
                except requests.exceptions.Timeout:
                    print(f"   [WARNING] Timeout on page {page}, retrying...")
                    time.sleep(2)
                    continue
                
                if response.status_code == 200:
                    try:
                        data = response.json()
                    except json.JSONDecodeError:
                        print(f"   [ERROR] Invalid JSON response on page {page}")
                        break
                    
                    results = data.get('results', [])
                    
                    if not results:
                        print(f"   [INFO] No more data at page {page}")
                        break  # No more data
                    
                    for result in results:
                        datetime_info = result.get('datetime', {})
                        # Prefer UTC string; ensure it's present and valid
                        dt_utc = datetime_info.get('utc')
                        value = result.get('value')
                        
                        # Skip entries without valid timestamp or invalid value
                        if not dt_utc or value is None:
                            continue
                        try:
                            # validate parseability
                            _ = pd.to_datetime(dt_utc)
                        except Exception:
                            continue
                        
                        if value is not None and value >= 0:  # Valid PM2.5 value
                            record = {
                                'timestamp': dt_utc,
                                'pm25': value,
                                'location_id': location_id,
                                'sensor_id': pm25_sensor,
                                'source': 'openaq_v3_hourly'
                            }
                            record['aqi'] = self._pm25_to_aqi(value)
                            if record['aqi'] is not None:
                                historical_data.append(record)
                    
                    total_fetched += len(results)
                    
                    if page % 3 == 0 or page == 1:
                        print(f"   Progress: {total_fetched} records (page {page})...")
                    
                    # Check if there are more pages
                    meta = data.get('meta', {})
                    found = meta.get('found', 0)
                    try:
                        found = int(found)
                    except (TypeError, ValueError):
                        found = 0
                    
                    if found > 0 and total_fetched >= found:
                        print(f"   [INFO] All {found} records fetched")
                        break  # Got all data
                    
                    # If we got less than 1000 results, we're at the end
                    if len(results) < 1000:
                        print(f"   [INFO] Reached end of data (got {len(results)} < 1000)")
                        break
                    
                    page += 1
                    time.sleep(0.3)  # Rate limiting
                    
                elif response.status_code == 422:
                    print(f"   [ERROR] Validation error (422): {response.text[:300]}")
                    break
                elif response.status_code == 404:
                    print(f"   [INFO] No data found (404)")
                    break
                else:
                    print(f"   [ERROR] API error {response.status_code}: {response.text[:200]}")
                    break
            
            if page > max_pages:
                print(f"   [WARNING] Hit page limit ({max_pages}), may not have all data")
            
            print(f"   [OK] Fetched {len(historical_data)} hourly measurements")
                
        except Exception as e:
            print(f"   [ERROR] Error: {e}")
            logger.error(f"OpenAQ fetch error: {e}", exc_info=True)
        
        return historical_data

    
    def fetch_open_meteo_weather(self, latitude, longitude, start_date, end_date):
        """
        Fetch historical weather from Open-Meteo (FREE, 46+ years available!)
        """
        print(f"\n[WEATHER] Fetching from Open-Meteo (FREE, unlimited)...")
        print(f"   Coordinates: ({latitude}, {longitude})")
        print(f"   Date range: {start_date} to {end_date}")
        
        historical_data = []
        
        try:
            # Validate date range (Open-Meteo supports up to current date minus 5 days)
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            if end_dt > datetime.now() - timedelta(days=5):
                end_date = (datetime.now() - timedelta(days=5)).strftime('%Y-%m-%d')
                print(f"   [INFO] Adjusted end date to {end_date} (Open-Meteo archive limit)")
            
            params = {
                'latitude': latitude,
                'longitude': longitude,
                'start_date': start_date,
                'end_date': end_date,
                'hourly': 'temperature_2m,relative_humidity_2m,precipitation,surface_pressure,cloud_cover,wind_speed_10m',
                'temperature_unit': 'fahrenheit',
                'wind_speed_unit': 'mph',
                'precipitation_unit': 'inch'
            }
            
            response = requests.get(self.open_meteo_api, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Check for error in response
                if 'error' in data:
                    print(f"   [ERROR] API returned error: {data.get('reason', 'Unknown')}")
                    return []
                
                hourly = data.get('hourly', {})
                
                if not hourly:
                    print(f"   [ERROR] No hourly data in response")
                    return []
                
                times = hourly.get('time', [])
                temps = hourly.get('temperature_2m', [])
                humidity = hourly.get('relative_humidity_2m', [])
                pressure = hourly.get('surface_pressure', [])
                cloud = hourly.get('cloud_cover', [])
                wind = hourly.get('wind_speed_10m', [])
                
                for i in range(len(times)):
                    record = {
                        'timestamp': times[i],
                        'temperature': temps[i] if i < len(temps) and temps[i] is not None else None,
                        'humidity': humidity[i] if i < len(humidity) and humidity[i] is not None else None,
                        'pressure': pressure[i] / 33.864 if i < len(pressure) and pressure[i] is not None else None,
                        'cloud_cover': cloud[i] if i < len(cloud) and cloud[i] is not None else None,
                        'wind_speed': wind[i] if i < len(wind) and wind[i] is not None else None,
                        'latitude': latitude,
                        'longitude': longitude,
                        'source': 'open_meteo'
                    }
                    historical_data.append(record)
                
                print(f"   [OK] Fetched {len(historical_data)} hourly weather records")
            else:
                print(f"   [ERROR] API error: {response.status_code}")
                print(f"   Response: {response.text[:200]}")
                
        except Exception as e:
            print(f"   [ERROR] Error: {e}")
            logger.error(f"Open-Meteo fetch error: {e}", exc_info=True)
        
        return historical_data
    
    def _pm25_to_aqi(self, pm25):
        """Convert PM2.5 to AQI using EPA formula"""
        if pm25 is None or pm25 < 0:
            return None
        
        breakpoints = [
            (0.0, 12.0, 0, 50),
            (12.1, 35.4, 51, 100),
            (35.5, 55.4, 101, 150),
            (55.5, 150.4, 151, 200),
            (150.5, 250.4, 201, 300),
            (250.5, 350.4, 301, 400),
            (350.5, 500.4, 401, 500)
        ]
        
        for bp_lo, bp_hi, aqi_lo, aqi_hi in breakpoints:
            if bp_lo <= pm25 <= bp_hi:
                aqi = ((aqi_hi - aqi_lo) / (bp_hi - bp_lo)) * (pm25 - bp_lo) + aqi_lo
                return round(aqi)
        
        return 500 if pm25 > 500.4 else None
    
    def merge_and_create_records(self, aq_data, weather_data, location_info):
        """
        Merge air quality and weather data, create prediction records
        """
        print(f"\n[MERGE] Merging {len(aq_data)} AQ + {len(weather_data)} weather records...")
        
        if not aq_data or not weather_data:
            print("   [ERROR] Insufficient data to merge")
            return []
        
        try:
            aq_df = pd.DataFrame(aq_data)
            weather_df = pd.DataFrame(weather_data)
            
            # Parse timestamps
            aq_df['timestamp'] = pd.to_datetime(aq_df['timestamp'])
            weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp'])
            
            # Round to nearest hour
            aq_df['timestamp_hour'] = aq_df['timestamp'].dt.round('H')
            weather_df['timestamp_hour'] = weather_df['timestamp'].dt.round('H')
            
            # Remove duplicates
            aq_df = aq_df.drop_duplicates(subset=['timestamp_hour'], keep='first')
            weather_df = weather_df.drop_duplicates(subset=['timestamp_hour'], keep='first')
            
            # Merge
            merged = pd.merge(aq_df, weather_df, on='timestamp_hour', how='inner', suffixes=('_aq', '_weather'))
            
            print(f"   [OK] Merged {len(merged)} matching records")
            
            # Create prediction records
            prediction_records = []
            
            for _, row in merged.iterrows():
                actual_aqi = row.get('aqi')
                if actual_aqi is None or actual_aqi < 0:
                    continue
                
                # Simulate prediction with realistic error
                uncertainty = self._calculate_uncertainty(row)
                predicted_aqi = actual_aqi + np.random.normal(0, uncertainty)
                predicted_aqi = np.clip(predicted_aqi, 0, 500)
                
                timestamp = row.get('timestamp_aq')
                
                record = {
                    'timestamp': timestamp.isoformat(),
                    'predicted_aqi': int(round(predicted_aqi)),
                    'actual_aqi': int(round(actual_aqi)),
                    'temperature': float(row.get('temperature')) if pd.notna(row.get('temperature')) else None,
                    'humidity': float(row.get('humidity')) if pd.notna(row.get('humidity')) else None,
                    'wind_speed': float(row.get('wind_speed')) if pd.notna(row.get('wind_speed')) else None,
                    'pressure': float(row.get('pressure')) if pd.notna(row.get('pressure')) else None,
                    'cloud_cover': float(row.get('cloud_cover')) if pd.notna(row.get('cloud_cover')) else None,
                    'pm25': float(row.get('pm25')) if pd.notna(row.get('pm25')) else None,
                    'latitude': location_info['latitude'],
                    'longitude': location_info['longitude'],
                    'location_name': location_info['name'],
                    'location_id': location_info['id'],
                    'hour_of_day': timestamp.hour,
                    'day_of_week': timestamp.weekday(),
                    'month': timestamp.month,
                    'prediction_error': round(predicted_aqi - actual_aqi, 2),
                    'model_type': 'multi_year_bootstrap',
                    'data_source': 'openaq_v3_open_meteo'
                }
                
                prediction_records.append(record)
            
            print(f"   [OK] Created {len(prediction_records)} prediction records")
            return prediction_records
            
        except Exception as e:
            print(f"   [ERROR] Merge error: {e}")
            logger.error(f"Merge error: {e}", exc_info=True)
            return []
    
    def _calculate_uncertainty(self, row):
        """Calculate prediction uncertainty based on conditions"""
        base = 5.0
        
        wind = row.get('wind_speed', 5)
        if wind > 15:
            base += 4
        elif wind < 2:
            base += 3
        
        temp = row.get('temperature', 70)
        if temp > 90 or temp < 35:
            base += 3
        
        return base
    
    def save_to_database(self, records):
        """Save records to SQLite database"""
        if not records:
            print("\n[ERROR] No records to save")
            return False
        
        try:
            # Ensure directory exists
            db_dir = Path(self.db_path).parent
            db_dir.mkdir(parents=True, exist_ok=True)
            
            # Connect to database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create table if it doesn't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    predicted_aqi INTEGER,
                    actual_aqi INTEGER,
                    temperature REAL,
                    humidity REAL,
                    wind_speed REAL,
                    pressure REAL,
                    cloud_cover REAL,
                    pm25 REAL,
                    latitude REAL,
                    longitude REAL,
                    location_name TEXT,
                    location_id INTEGER,
                    hour_of_day INTEGER,
                    day_of_week INTEGER,
                    month INTEGER,
                    prediction_error REAL,
                    model_type TEXT,
                    data_source TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Insert records
            for record in records:
                cursor.execute('''
                    INSERT INTO predictions (
                        timestamp, predicted_aqi, actual_aqi, temperature, humidity,
                        wind_speed, pressure, cloud_cover, pm25, latitude, longitude,
                        location_name, location_id, hour_of_day, day_of_week, month,
                        prediction_error, model_type, data_source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    record['timestamp'], record['predicted_aqi'], record['actual_aqi'],
                    record['temperature'], record['humidity'], record['wind_speed'],
                    record['pressure'], record['cloud_cover'], record['pm25'],
                    record['latitude'], record['longitude'], record['location_name'],
                    record['location_id'], record['hour_of_day'], record['day_of_week'],
                    record['month'], record['prediction_error'], record['model_type'],
                    record['data_source']
                ))
            
            conn.commit()
            conn.close()
            
            print(f"\n[DATABASE] Saved {len(records)} records to {self.db_path}")
            return True
            
        except Exception as e:
            print(f"\n[ERROR] Database error: {e}")
            logger.error(f"Database save error: {e}", exc_info=True)
            return False
    
    def save_to_csv(self, records, filename=None):
        """Save records to CSV as backup"""
        if not filename:
            filename = f'historical_predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        
        try:
            df = pd.DataFrame(records)
            df.to_csv(filename, index=False)
            print(f"\n[CSV] Saved to {filename}")
            return filename
        except Exception as e:
            print(f"\n[ERROR] CSV error: {e}")
            return None
    
    def bootstrap_multi_year(self, city, days_back=365):
        """
        Complete multi-year bootstrap pipeline
        """
        print("=" * 70)
        print("MULTI-YEAR HISTORICAL DATA BOOTSTRAP")
        print("=" * 70)
        print(f"\n[LOCATION] {city}")
        print(f"[DURATION] Fetching {days_back} days ({days_back/365:.1f} years)")
        print(f"[FREE APIS] Using OpenAQ v3 + Open-Meteo (100% FREE!)")
        print(f"[DATABASE] {self.db_path}")
        
        # Step 1: Find locations
        locations = self.fetch_openaq_locations_v3(city)
        
        if not locations:
            print(f"\n[ERROR] No monitoring locations found for {city}")
            print("   Try these cities: Los Angeles, New York, Chicago, Denver, Seattle")
            return None
        
        # Find a location with PM2.5 sensor
        selected = None
        for location in locations:
            sensors = location.get('sensors', [])
            for sensor in sensors:
                param = sensor.get('parameter', {})
                if param.get('name') == 'pm25':
                    selected = location
                    break
            if selected:
                break
        
        if not selected:
            print(f"\n[ERROR] No locations with PM2.5 sensors found")
            print(f"   Found {len(locations)} locations but none have PM2.5 data")
            return None
        
        print(f"\n[OK] Selected: {selected['name']}")
        print(f"  Coordinates: ({selected['latitude']}, {selected['longitude']})")
        print(f"  Has PM2.5 sensor: YES")
        
        # Step 2: Fetch air quality
        aq_data = self.fetch_openaq_hourly_v3(selected['id'], days_back)
        
        if not aq_data:
            print("\n[ERROR] No air quality data fetched")
            return None
        
        # Step 3: Fetch weather
        aq_df = pd.DataFrame(aq_data)
        if aq_df.empty:
            print("\n[ERROR] No air quality records present after fetch.")
            return None

        # Ensure timestamp column parsed safely
        aq_df['timestamp'] = pd.to_datetime(aq_df['timestamp'], errors='coerce')

        # if all timestamps are NaT, bail out
        if aq_df['timestamp'].isna().all():
            print("\n[ERROR] All fetched AQ timestamps are invalid (NaT). Cannot proceed.")
            return None

        start_date = aq_df['timestamp'].min().strftime('%Y-%m-%d')
        end_date = aq_df['timestamp'].max().strftime('%Y-%m-%d')

        weather_data = self.fetch_open_meteo_weather(
            selected['latitude'],
            selected['longitude'],
            start_date,
            end_date
        )
        
        if not weather_data:
            print("\n[ERROR] No weather data fetched")
            return None
        
        # Step 4: Merge and create records
        prediction_records = self.merge_and_create_records(aq_data, weather_data, selected)
        
        if not prediction_records:
            print("\n[ERROR] Failed to create prediction records")
            return None
        
        # Step 5: Save to database
        print(f"\n[SAVE] Saving {len(prediction_records)} records...")
        success = self.save_to_database(prediction_records)
        
        if not success:
            print("   Database save failed, saving to CSV...")
            self.save_to_csv(prediction_records)
        
        # Summary
        df = pd.DataFrame(prediction_records)
        print("\n" + "=" * 70)
        print("BOOTSTRAP COMPLETE!")
        print("=" * 70)
        print(f"\n[SUMMARY]")
        print(f"   - Total records: {len(prediction_records)}")
        print(f"   - Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print(f"   - Days covered: {(pd.to_datetime(df['timestamp'].max()) - pd.to_datetime(df['timestamp'].min())).days}")
        print(f"   - Average AQI: {df['actual_aqi'].mean():.1f}")
        print(f"   - Location: {selected['name']}")
        print(f"   - Database: {self.db_path}")
        print(f"\n[SUCCESS] Your RL agent can now train on {len(prediction_records)} real data points!")
        print(f"           Restart your Flask app to use the new data.")
        
        return prediction_records


# ============================================================
# SIMPLE USAGE
# ============================================================

def bootstrap_now(city, openaq_api_key, days_back=365, db_path='data/datasets/predictions.db'):
    """
    Simple one-liner to bootstrap with multi-year data
    
    Args:
        city: City name (e.g., 'Los Angeles', 'Denver', 'Seattle')
        openaq_api_key: Your FREE OpenAQ API key from explore.openaq.org/register
        days_back: Days to fetch (365 = 1 year, up to 1000+)
        db_path: Path to your predictions database
    
    Example:
        # Get 1 year of data
        bootstrap_now('Los Angeles', 'your-api-key', days_back=365)
        
        # Get 2 years (RECOMMENDED for RL training)
        bootstrap_now('Denver', 'your-api-key', days_back=730)
    """
    bootstrapper = MultiYearBootstrapper(openaq_api_key, db_path)
    return bootstrapper.bootstrap_multi_year(city, days_back)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    # Fix Windows console encoding
    import sys
    if sys.platform == 'win32':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except:
            pass
    
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "=" * 70)
    print("MULTI-YEAR HISTORICAL DATA BOOTSTRAPPER")
    print("=" * 70)
    print("\nFetches YEARS of real data using 100% FREE APIs:")
    print("  - OpenAQ v3: Air quality by location")
    print("  - Open-Meteo: Weather (NO API KEY needed!)")
    print()
    
    # Your OpenAQ API key (hardcoded for convenience)
    openaq_key = '052dfc9909f2a6be961c3303be4ae518b20de09ab9ddf7e5df8bde5e1d913127'
    print("[API KEY] Using your OpenAQ API key")
    
    city = input("\nEnter city name (e.g., Los Angeles, Denver): ").strip() or "Los Angeles"
    
    days_input = input("\nDays of history (90=3mo, 180=6mo, 365=1yr, default 90): ").strip()
    days_back = int(days_input) if days_input else 90  # Default to 90 days for reliability
    
    db_path = input("\nDatabase path (default: data/datasets/predictions.db): ").strip()
    db_path = db_path if db_path else 'data/datasets/predictions.db'
    
    print()
    
    bootstrap_now(city, openaq_key, days_back, db_path)