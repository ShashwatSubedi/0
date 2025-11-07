"""
RL Comparison and Continuous Learning System
Fetches actual AQI data, compares with predictions, and continuously improves the model
"""

import time
import schedule
import logging
from datetime import datetime, timedelta
from threading import Thread
from models.rl_predictor import RLAQIPredictor
from models.dataset_manager import DatasetManager
from api.data_collector import DataCollector
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class RLComparisonSystem:
    """
    Continuously compares predictions with actual data and trains the RL model
    """
    
    def __init__(self, zip_code='37201', comparison_interval_hours=1):
        self.zip_code = zip_code
        self.comparison_interval_hours = comparison_interval_hours
        
        # Initialize components
        self.rl_predictor = RLAQIPredictor()
        self.dataset_manager = DatasetManager()
        self.data_collector = DataCollector()
        
        # Try to load existing RL model
        self.rl_predictor.load_model()
        
        # Training settings
        self.auto_train_threshold = 50  # Train after this many new experiences
        self.experiences_since_training = 0
        
        # Statistics
        self.comparison_count = 0
        self.successful_comparisons = 0
        self.failed_comparisons = 0
        
        self.is_running = False
        self.thread = None
        
        logger.info(f"RL Comparison System initialized for zip code: {zip_code}")
    
    def compare_and_learn(self):
        """
        Main comparison loop:
        1. Get predictions from database
        2. Fetch actual AQI
        3. Calculate rewards
        4. Update RL model
        5. Trigger training if needed
        """
        try:
            logger.info("=" * 60)
            logger.info(f"Running comparison cycle - {datetime.now()}")
            logger.info("=" * 60)
            
            # Get recent predictions that need comparison
            comparison_data = self.dataset_manager.get_comparison_data(
                hours_back=self.comparison_interval_hours + 1
            )
            
            if comparison_data['status'] != 'success' or not comparison_data['data']:
                logger.warning("No predictions available for comparison")
                return
            
            # Fetch current actual AQI
            actual_data = self.data_collector.get_current_air_quality(self.zip_code)
            
            if not actual_data:
                logger.warning(f"Could not fetch actual AQI for {self.zip_code}")
                self.failed_comparisons += 1
                return
            
            # Store actual AQI in database
            self.dataset_manager.store_actual_aqi(actual_data)
            logger.info(f"Actual AQI fetched: {actual_data['aqi']}")
            
            # Process each prediction
            processed_count = 0
            total_reward = 0
            
            for pred_data in comparison_data['data']:
                # Check if this prediction is within 1 hour of actual data
                pred_time = pd.to_datetime(pred_data['timestamp'])
                time_diff = abs((datetime.now() - pred_time).total_seconds() / 3600)
                
                if time_diff <= 1.5:  # Within 1.5 hours
                    # Prepare prediction data for RL update
                    prediction_info = {
                        'predicted_aqi': pred_data['predicted_aqi'],
                        'features': {
                            'temperature': pred_data.get('temperature', 70),
                            'humidity': pred_data.get('humidity', 50),
                            'wind_speed': pred_data.get('wind_speed', 5),
                            'pressure': pred_data.get('pressure', 30),
                            'cloud_cover': pred_data.get('cloud_cover', 50),
                            'current_aqi': pred_data['predicted_aqi'],
                            'timestamp': pred_time
                        }
                    }
                    
                    # Update RL model with actual outcome
                    reward = self.rl_predictor.update_with_actual(
                        prediction_data=prediction_info,
                        actual_data=actual_data
                    )
                    
                    total_reward += reward
                    processed_count += 1
                    
                    logger.info(f"Prediction comparison - Error: {abs(pred_data['predicted_aqi'] - actual_data['aqi']):.1f}, Reward: {reward:.2f}")
                    
                    self.experiences_since_training += 1
            
            if processed_count > 0:
                avg_reward = total_reward / processed_count
                logger.info(f"Processed {processed_count} predictions - Avg Reward: {avg_reward:.2f}")
                self.successful_comparisons += 1
                self.comparison_count += 1
                
                # Check if we should trigger training
                if self.experiences_since_training >= self.auto_train_threshold:
                    logger.info(f"Triggering auto-training ({self.experiences_since_training} new experiences)...")
                    self.train_rl_model()
                    self.experiences_since_training = 0
            
            # Display performance summary
            performance = self.rl_predictor.get_performance_summary()
            logger.info("=" * 60)
            logger.info("PERFORMANCE SUMMARY")
            logger.info("=" * 60)
            for key, value in performance.items():
                logger.info(f"{key}: {value}")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error in comparison cycle: {e}", exc_info=True)
            self.failed_comparisons += 1
    
    def train_rl_model(self, epochs=5):
        """
        Train the RL model using accumulated experiences
        
        Args:
            epochs: Number of training epochs
        """
        try:
            logger.info("=" * 60)
            logger.info("TRAINING RL MODEL")
            logger.info("=" * 60)
            
            results = self.rl_predictor.train_from_experiences(
                min_experiences=20,
                epochs=epochs
            )
            
            if results:
                logger.info(f"Training complete:")
                logger.info(f"  - Samples used: {results['samples_used']}")
                logger.info(f"  - Best reward: {results['best_reward']:.2f}")
                logger.info(f"  - Average error: {results['average_error']:.2f}")
                logger.info(f"  - Total experiences: {results['total_experiences']}")
                
                # Save the improved model
                self.rl_predictor.save_model()
                logger.info("✅ Improved model saved!")
            else:
                logger.warning("Not enough experiences for training yet")
            
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error training RL model: {e}", exc_info=True)
    
    def initial_training_from_database(self, days_back=7):
        """
        Initial training using historical data from database
        Bootstraps the RL model with past predictions
        
        Args:
            days_back: How many days of history to use
        """
        logger.info("=" * 60)
        logger.info(f"INITIAL TRAINING FROM DATABASE (Last {days_back} days)")
        logger.info("=" * 60)
        
        try:
            # Get all predictions with actual data
            comparison_data = self.dataset_manager.get_comparison_data(
                hours_back=days_back * 24
            )
            
            if comparison_data['status'] != 'success' or not comparison_data['data']:
                logger.warning("No historical data available for training")
                return
            
            logger.info(f"Found {len(comparison_data['data'])} historical comparisons")
            
            # Process each historical comparison
            experiences_added = 0
            
            for data_point in comparison_data['data']:
                if data_point.get('actual_aqi') is not None:
                    # Reconstruct prediction and actual data
                    prediction_info = {
                        'predicted_aqi': data_point['predicted_aqi'],
                        'features': {
                            'temperature': data_point.get('temperature', 70),
                            'humidity': data_point.get('humidity', 50),
                            'wind_speed': data_point.get('wind_speed', 5),
                            'pressure': data_point.get('pressure', 30),
                            'cloud_cover': data_point.get('cloud_cover', 50),
                            'current_aqi': data_point.get('confidence_lower', data_point['predicted_aqi']),
                            'timestamp': pd.to_datetime(data_point['timestamp'])
                        }
                    }
                    
                    actual_data = {
                        'aqi': data_point['actual_aqi']
                    }
                    
                    # Add to experience buffer
                    self.rl_predictor.update_with_actual(prediction_info, actual_data)
                    experiences_added += 1
            
            logger.info(f"Added {experiences_added} experiences from historical data")
            
            # Train on historical data
            if experiences_added >= 20:
                logger.info("Training on historical experiences...")
                self.train_rl_model(epochs=10)
            else:
                logger.warning("Not enough historical data for training")
            
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error in initial training: {e}", exc_info=True)
    
    def start(self):
        """Start the continuous comparison and learning system"""
        if self.is_running:
            logger.warning("Comparison system already running")
            return
        
        logger.info("=" * 60)
        logger.info("STARTING RL COMPARISON SYSTEM")
        logger.info("=" * 60)
        logger.info(f"Zip Code: {self.zip_code}")
        logger.info(f"Comparison Interval: {self.comparison_interval_hours} hour(s)")
        logger.info(f"Auto-train Threshold: {self.auto_train_threshold} experiences")
        logger.info("=" * 60)
        
        # Do initial training from database
        self.initial_training_from_database(days_back=7)
        
        # Schedule regular comparisons
        schedule.every(self.comparison_interval_hours).hours.do(self.compare_and_learn)
        
        # Run first comparison immediately
        self.compare_and_learn()
        
        # Start scheduler thread
        self.is_running = True
        self.thread = Thread(target=self._run_scheduler, daemon=True)
        self.thread.start()
        
        logger.info("✅ RL Comparison System started successfully")
    
    def _run_scheduler(self):
        """Background scheduler thread"""
        while self.is_running:
            schedule.run_pending()
            time.sleep(60)  # Check every minute
    
    def stop(self):
        """Stop the comparison system"""
        logger.info("Stopping RL Comparison System...")
        self.is_running = False
        schedule.clear()
        
        if self.thread:
            self.thread.join(timeout=5)
        
        # Save final model state
        self.rl_predictor.save_model()
        
        logger.info("RL Comparison System stopped")
    
    def get_status(self):
        """Get current status of the system"""
        performance = self.rl_predictor.get_performance_summary()
        
        return {
            'is_running': self.is_running,
            'zip_code': self.zip_code,
            'comparison_interval_hours': self.comparison_interval_hours,
            'comparison_count': self.comparison_count,
            'successful_comparisons': self.successful_comparisons,
            'failed_comparisons': self.failed_comparisons,
            'experiences_since_training': self.experiences_since_training,
            'performance': performance,
            'next_comparison': schedule.next_run() if self.is_running else None
        }
    
    def force_training(self, epochs=10):
        """Manually trigger training"""
        logger.info("Manual training triggered...")
        self.train_rl_model(epochs=epochs)
        self.experiences_since_training = 0


# Global instance
rl_system = None

def initialize_rl_system(zip_code='37201', comparison_interval_hours=1):
    """Initialize the global RL system"""
    global rl_system
    rl_system = RLComparisonSystem(
        zip_code=zip_code,
        comparison_interval_hours=comparison_interval_hours
    )
    return rl_system

def start_rl_system():
    """Start the global RL system"""
    global rl_system
    if rl_system:
        rl_system.start()
    else:
        logger.warning("RL system not initialized")

def stop_rl_system():
    """Stop the global RL system"""
    global rl_system
    if rl_system:
        rl_system.stop()

def get_rl_system_status():
    """Get status of global RL system"""
    global rl_system
    if rl_system:
        return rl_system.get_status()
    return {'is_running': False, 'message': 'RL system not initialized'}


# CLI for testing
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("\n" + "=" * 60)
    print("RL COMPARISON SYSTEM - DEMONSTRATION")
    print("=" * 60 + "\n")
    
    # Initialize system
    system = initialize_rl_system(zip_code='37201', comparison_interval_hours=1)
    
    # Start the system
    start_rl_system()
    
    print("\nRL Comparison System is now running...")
    print("It will:")
    print("1. Check predictions vs actual AQI every hour")
    print("2. Calculate rewards for accuracy")
    print("3. Auto-train after 50 new experiences")
    print("4. Continuously improve predictions")
    print("\nPress Ctrl+C to stop...\n")
    
    try:
        while True:
            time.sleep(30)
            status = get_rl_system_status()
            print(f"\n[Status] Comparisons: {status['comparison_count']}, "
                  f"Experiences since training: {status['experiences_since_training']}")
    except KeyboardInterrupt:
        print("\n\nStopping RL Comparison System...")
        stop_rl_system()
        print("System stopped.")