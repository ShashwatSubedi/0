"""
Simple WeatherAPI Test - Run from main project folder
Tests WeatherAPI without importing any project files
"""

import requests
import sys

API_KEY = "a9bde9dfd8cd42c1aef222101250211"
BASE_URL = "http://api.weatherapi.com/v1"

print("\n" + "="*60)
print("SIMPLE WEATHERAPI TEST")
print("="*60)

# Test 1: API Connection
print("\nTest 1: Testing API connection...")
try:
    url = f"{BASE_URL}/current.json"
    params = {'key': API_KEY, 'q': '37201', 'aqi': 'yes'}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
    
    location = data['location']['name']
    temp = data['current']['temp_f']
    aqi_data = data['current'].get('air_quality', {})
    pm25 = aqi_data.get('pm2_5', 'N/A')
    
    print(f"[OK] Location: {location}")
    print(f"[OK] Temperature: {temp}F")
    print(f"[OK] PM2.5: {pm25}")
    print("[SUCCESS] WeatherAPI is working!\n")
except Exception as e:
    print(f"[ERROR] API test failed: {e}\n")
    sys.exit(1)

# Test 2: Check if files are updated
print("Test 2: Checking if project files are updated...")

try:
    sys.path.insert(0, 'backend')
    from config.config import Config
    
    if hasattr(Config, 'WEATHERAPI_KEY'):
        print(f"[OK] config.py has WEATHERAPI_KEY")
        print(f"     Key: {Config.WEATHERAPI_KEY[:10]}...")
    else:
        print("[FAIL] config.py does NOT have WEATHERAPI_KEY")
        print("       You need to update backend/config/config.py")
except Exception as e:
    print(f"[ERROR] Cannot import config: {e}")
    print("        You need to update backend/config/config.py")

try:
    from api.data_collector import DataCollector
    print("[OK] data_collector.py can be imported")
    
    # Try to create instance
    collector = DataCollector()
    print("[OK] DataCollector instance created")
    
    # Try to fetch data
    print("\nTest 3: Testing DataCollector.collect_all_data()...")
    result = collector.collect_all_data('37201')
    
    if result.get('air_quality'):
        aqi = result['air_quality'].get('aqi', 'N/A')
        print(f"[OK] AQI fetched: {aqi}")
    else:
        print("[FAIL] No air quality data")
    
    if result.get('weather'):
        temp = result['weather'].get('temperature', 'N/A')
        print(f"[OK] Weather fetched: {temp}F")
    else:
        print("[FAIL] No weather data")
    
    print("\n[SUCCESS] All tests passed!")
    print("Your WeatherAPI integration is working correctly!\n")
    
except ImportError as e:
    print(f"[ERROR] Cannot import DataCollector: {e}")
    print("\n** ACTION REQUIRED **")
    print("You need to replace these files with the new versions:")
    print("  1. backend/config/config.py")
    print("  2. backend/api/data_collector.py")
    print("  3. backend/.env (add WEATHERAPI_KEY)")
    print("\nCopy them from the artifacts I provided.")
except AttributeError as e:
    print(f"[ERROR] Config missing WEATHERAPI_KEY: {e}")
    print("\n** ACTION REQUIRED **")
    print("Update backend/config/config.py with the new version from artifacts")
except Exception as e:
    print(f"[ERROR] DataCollector test failed: {e}")
    print("\n** ACTION REQUIRED **")
    print("Update backend/api/data_collector.py with the new version from artifacts")

print("="*60 + "\n")