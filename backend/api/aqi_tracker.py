import time
import schedule
import logging
from datetime import datetime
from threading import Thread
from api.data_collector import DataCollector
from models.dataset_manager import DatasetManager

logger = logging.getLogger(__name__)

class AQITrackerService:
    """
    Background service to periodically fetch actual AQI data using WeatherAPI
    for comparison with predictions
    """
    
    def __init__(self, location='37201', interval_minutes=60):
        """
        Initialize the tracker
        
        Args:
            location: Zip code, city name, or lat,lon for WeatherAPI
            interval_minutes: How often to fetch data (default: 60 minutes)
        """
        self.location = location
        self.interval_minutes = interval_minutes
        self.data_collector = DataCollector()
        self.dataset_manager = DatasetManager()
        self.is_running = False
        self.thread = None
        
        logger.info(f"AQI Tracker initialized for location: {location}")
        logger.info(f"Using WeatherAPI.com for data collection")
    
    def fetch_and_store_aqi(self):
        """Fetch current AQI and weather data, store in database"""
        try:
            logger.info(f"Fetching actual AQI for {self.location}...")
            
            # Get all data (AQI + weather) from WeatherAPI
            all_data = self.data_collector.collect_all_data(self.location)
            
            if not all_data.get('air_quality'):
                logger.warning("No AQI data retrieved")
                return
            
            # Store AQI data
            aqi_data = all_data['air_quality']
            self.dataset_manager.store_actual_aqi(aqi_data)
            
            logger.info(f"✅ Stored actual AQI: {aqi_data.get('aqi')} (PM2.5: {aqi_data.get('pm25')})")
            logger.info(f"   Location: {aqi_data.get('location')}")
            logger.info(f"   US EPA Index: {aqi_data.get('us_epa_index')}")
            
            # Also log weather conditions
            if all_data.get('weather'):
                weather = all_data['weather']
                logger.info(f"   Weather: {weather.get('temperature')}°F, "
                          f"Humidity: {weather.get('humidity')}%, "
                          f"Condition: {weather.get('condition', 'N/A')}")
                
        except Exception as e:
            logger.error(f"Error fetching/storing actual AQI: {e}", exc_info=True)
    
    def start(self):
        """Start the background service"""
        if self.is_running:
            logger.warning("AQI Tracker already running")
            return
        
        logger.info("=" * 60)
        logger.info("STARTING AQI TRACKER SERVICE")
        logger.info("=" * 60)
        logger.info(f"Location: {self.location}")
        logger.info(f"Interval: {self.interval_minutes} minutes")
        logger.info(f"Data Source: WeatherAPI.com")
        logger.info("=" * 60)
        
        # Schedule the job
        schedule.every(self.interval_minutes).minutes.do(self.fetch_and_store_aqi)
        
        # Run immediately on start
        self.fetch_and_store_aqi()
        
        # Start the scheduler in a background thread
        self.is_running = True
        self.thread = Thread(target=self._run_scheduler, daemon=True)
        self.thread.start()
        
        logger.info("✅ AQI Tracker started successfully")
    
    def _run_scheduler(self):
        """Run the scheduler loop"""
        while self.is_running:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    
    def stop(self):
        """Stop the background service"""
        logger.info("Stopping AQI Tracker...")
        self.is_running = False
        schedule.clear()
        
        if self.thread:
            self.thread.join(timeout=5)
        
        logger.info("AQI Tracker stopped")
    
    def get_status(self):
        """Get current status of the tracker"""
        next_run = schedule.next_run() if self.is_running else None
        
        return {
            'is_running': self.is_running,
            'location': self.location,
            'interval_minutes': self.interval_minutes,
            'next_run': next_run.isoformat() if next_run else None,
            'data_source': 'WeatherAPI.com'
        }
    
    def force_fetch(self):
        """Manually trigger a fetch"""
        logger.info("Manual fetch triggered...")
        self.fetch_and_store_aqi()


# Global tracker instance
tracker = None

def initialize_tracker(location='37201', interval_minutes=60):
    """
    Initialize the global tracker
    
    Args:
        location: Zip code, city name, or coordinates (e.g., '37201', 'Nashville', '36.16,-86.78')
        interval_minutes: How often to fetch data
    """
    global tracker
    tracker = AQITrackerService(location=location, interval_minutes=interval_minutes)
    return tracker

def start_tracker():
    """Start the global tracker"""
    global tracker
    if tracker:
        tracker.start()
    else:
        logger.warning("Tracker not initialized. Call initialize_tracker() first.")

def stop_tracker():
    """Stop the global tracker"""
    global tracker
    if tracker:
        tracker.stop()

def get_tracker_status():
    """Get status of global tracker"""
    global tracker
    if tracker:
        return tracker.get_status()
    return {'is_running': False, 'message': 'Tracker not initialized'}

def force_fetch():
    """Force an immediate fetch"""
    global tracker
    if tracker:
        tracker.force_fetch()
    else:
        logger.warning("Tracker not initialized")


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("\n" + "=" * 60)
    print("AQI TRACKER SERVICE - WeatherAPI.com")
    print("=" * 60 + "\n")
    
    # Test different location formats
    test_locations = [
        '37201',  # Zip code
        'Nashville',  # City name
        'New York',  # City name
        '36.16,-86.78'  # Coordinates
    ]
    
    print("Testing location formats supported by WeatherAPI:\n")
    
    for location in test_locations:
        print(f"Testing: {location}")
        tracker_test = AQITrackerService(location=location, interval_minutes=5)
        
        try:
            tracker_test.fetch_and_store_aqi()
            print(f"✅ Success for {location}\n")
        except Exception as e:
            print(f"❌ Failed for {location}: {e}\n")
    
    # Start actual tracker
    print("\n" + "=" * 60)
    print("Starting production tracker...")
    print("=" * 60 + "\n")
    
    tracker = initialize_tracker(location='37201', interval_minutes=1)  # 1 minute for testing
    start_tracker()
    
    print("AQI Tracker running. Press Ctrl+C to stop...\n")
    
    try:
        # Run for 3 cycles
        for i in range(3):
            time.sleep(70)
            status = get_tracker_status()
            print(f"\nStatus check {i+1}:")
            print(f"  Running: {status['is_running']}")
            print(f"  Location: {status['location']}")
            print(f"  Next run: {status.get('next_run', 'N/A')}")
    except KeyboardInterrupt:
        print("\n\nStopping tracker...")
        stop_tracker()
        print("Tracker stopped.")
    
    print("\n" + "=" * 60)
    print("AQI Tracker test complete!")
    print("=" * 60)