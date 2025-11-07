import json
import sqlite3
from datetime import datetime, timedelta
import logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

class DatasetManager:
    """
    Manages storage and retrieval of predictions and actual AQI data
    for comparison and analysis
    """
    
    def __init__(self, db_path='data/datasets/predictions.db'):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize_database()
    
    def _initialize_database(self):
        """Create tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_time TIMESTAMP NOT NULL,
                target_time TIMESTAMP NOT NULL,
                predicted_aqi REAL NOT NULL,
                confidence_lower REAL,
                confidence_upper REAL,
                health_risk TEXT,
                model_type TEXT,
                weather_temp REAL,
                weather_humidity REAL,
                weather_wind_speed REAL,
                weather_pressure REAL,
                weather_cloud_cover REAL,
                input_aqi REAL,
                forecast_hours INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Actual AQI table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS actual_aqi (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP NOT NULL UNIQUE,
                aqi REAL NOT NULL,
                pm25 REAL,
                ozone REAL,
                pm10 REAL,
                location TEXT,
                source TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Prediction batches (for tracking multi-hour predictions)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS prediction_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT UNIQUE NOT NULL,
                prediction_time TIMESTAMP NOT NULL,
                forecast_hours INTEGER NOT NULL,
                num_predictions INTEGER NOT NULL,
                input_conditions TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")
    
    def store_prediction_batch(self, predictions, input_data, batch_id=None):
        """
        Store a batch of hourly predictions
        """
        # Ensure input_data is a dictionary
        if isinstance(input_data, str):
            try:
                # First replace single quotes with double quotes (common in Python dict string)
                input_data = input_data.replace("'", '"')
                input_data = json.loads(input_data)
            except Exception:
                logger.warning("input_data is a string but not valid JSON, wrapping in dict")
                input_data = {"raw_input": input_data}

        if batch_id is None:
            batch_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            prediction_time = datetime.now()

            # Store batch metadata
            cursor.execute('''
                INSERT INTO prediction_batches 
                (batch_id, prediction_time, forecast_hours, num_predictions, input_conditions)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                batch_id,
                prediction_time,
                len(predictions),
                len(predictions),
                json.dumps(input_data)
            ))

            # Store individual predictions
            for pred in predictions:
                hour_offset = pred.get('hour_offset', 1)
                target_time = prediction_time + timedelta(hours=hour_offset)

                weather = pred.get('weather_conditions', {})
                health_risk = pred.get('health_risk', {})
                confidence = pred.get('confidence_interval', [0, 0])

                # Use safe fallback for AQI
                input_aqi = (
                    input_data.get('air_quality', {}).get('aqi')
                    if isinstance(input_data, dict)
                    else None
                )
                if input_aqi is None:
                    input_aqi = input_data.get('aqi_lagged', 0)

                cursor.execute('''
                    INSERT INTO predictions 
                    (prediction_time, target_time, predicted_aqi, confidence_lower, 
                    confidence_upper, health_risk, model_type, weather_temp, 
                    weather_humidity, weather_wind_speed, weather_pressure, 
                    weather_cloud_cover, input_aqi, forecast_hours)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    prediction_time,
                    target_time,
                    pred['predicted_aqi'],
                    confidence[0],
                    confidence[1],
                    health_risk.get('level', 'Unknown'),
                    pred.get('model_type', 'unknown'),
                    weather.get('temperature'),
                    weather.get('humidity'),
                    weather.get('wind_speed'),
                    weather.get('pressure'),
                    weather.get('cloud_cover'),
                    input_aqi,
                    hour_offset
                ))

            conn.commit()
            logger.info(f"Stored prediction batch {batch_id} with {len(predictions)} predictions")
            return batch_id

        except Exception as e:
            logger.error(f"Error storing prediction batch: {e}")
            conn.rollback()
            raise
        finally:
            conn.close()

        
        def store_actual_aqi(self, aqi_data):
            """
            Store actual AQI readings
            
            Args:
                aqi_data: Dictionary with AQI information
            """
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            try:
                timestamp = aqi_data.get('timestamp', datetime.now())
                
                cursor.execute('''
                    INSERT OR REPLACE INTO actual_aqi 
                    (timestamp, aqi, pm25, ozone, pm10, location, source)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    timestamp,
                    aqi_data.get('aqi'),
                    aqi_data.get('pm25'),
                    aqi_data.get('ozone'),
                    aqi_data.get('pm10'),
                    aqi_data.get('location'),
                    aqi_data.get('source', 'manual')
                ))
                
                conn.commit()
                logger.info(f"Stored actual AQI: {aqi_data.get('aqi')} at {timestamp}")
                
            except Exception as e:
                logger.error(f"Error storing actual AQI: {e}")
                conn.rollback()
                raise
            finally:
                conn.close()
        
    def get_prediction_accuracy(self, batch_id=None, hours_back=24):
        """
        Compare predictions with actual AQI values
        
        Args:
            batch_id: Specific batch to analyze (optional)
            hours_back: How many hours back to analyze
            
        Returns:
            Dictionary with accuracy metrics
        """
        conn = sqlite3.connect(self.db_path)
        
        try:
            if batch_id:
                query = '''
                    SELECT p.predicted_aqi, a.aqi, p.target_time,
                           p.confidence_lower, p.confidence_upper,
                           ABS(p.predicted_aqi - a.aqi) as error
                    FROM predictions p
                    LEFT JOIN actual_aqi a ON DATE(p.target_time) = DATE(a.timestamp)
                    WHERE p.prediction_time IN (
                        SELECT prediction_time FROM prediction_batches WHERE batch_id = ?
                    )
                    AND a.aqi IS NOT NULL
                '''
                df = pd.read_sql_query(query, conn, params=(batch_id,))
            else:
                cutoff_time = datetime.now() - timedelta(hours=hours_back)
                query = '''
                    SELECT p.predicted_aqi, a.aqi, p.target_time,
                           p.confidence_lower, p.confidence_upper,
                           ABS(p.predicted_aqi - a.aqi) as error
                    FROM predictions p
                    LEFT JOIN actual_aqi a ON DATE(p.target_time) = DATE(a.timestamp)
                    WHERE p.prediction_time > ?
                    AND a.aqi IS NOT NULL
                '''
                df = pd.read_sql_query(query, conn, params=(cutoff_time,))
            
            if df.empty:
                return {
                    'status': 'no_data',
                    'message': 'No matching predictions and actual values found'
                }
            
            # Calculate metrics
            mae = df['error'].mean()
            rmse = (df['error'] ** 2).mean() ** 0.5
            within_confidence = ((df['aqi'] >= df['confidence_lower']) & 
                                (df['aqi'] <= df['confidence_upper'])).mean() * 100
            
            return {
                'status': 'success',
                'num_comparisons': len(df),
                'mae': round(mae, 2),
                'rmse': round(rmse, 2),
                'within_confidence_pct': round(within_confidence, 1),
                'predictions': df.to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"Error calculating accuracy: {e}")
            return {'status': 'error', 'message': str(e)}
        finally:
            conn.close()
    
    def get_comparison_data(self, hours_back=24):
        """
        Get prediction vs actual data for graphing
        
        Returns:
            Dictionary with timestamps, predicted, and actual arrays
        """
        conn = sqlite3.connect(self.db_path)
        
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours_back)
            
            query = '''
                SELECT 
                    p.target_time as timestamp,
                    p.predicted_aqi,
                    a.aqi as actual_aqi,
                    p.confidence_lower,
                    p.confidence_upper,
                    p.health_risk
                FROM predictions p
                LEFT JOIN actual_aqi a ON 
                    datetime(p.target_time, 'localtime') = datetime(a.timestamp, 'localtime')
                WHERE p.prediction_time > ?
                ORDER BY p.target_time ASC
            '''
            
            df = pd.read_sql_query(query, conn, params=(cutoff_time,))
            
            if df.empty:
                return {'status': 'no_data', 'data': []}
            
            return {
                'status': 'success',
                'data': df.to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"Error getting comparison data: {e}")
            return {'status': 'error', 'message': str(e)}
        finally:
            conn.close()
    
    def get_recent_batches(self, limit=10):
        """Get recent prediction batches"""
        conn = sqlite3.connect(self.db_path)
        
        try:
            query = '''
                SELECT batch_id, prediction_time, forecast_hours, 
                       num_predictions, input_conditions
                FROM prediction_batches
                ORDER BY prediction_time DESC
                LIMIT ?
            '''
            
            cursor = conn.cursor()
            cursor.execute(query, (limit,))
            
            batches = []
            for row in cursor.fetchall():
                batches.append({
                    'batch_id': row[0],
                    'prediction_time': row[1],
                    'forecast_hours': row[2],
                    'num_predictions': row[3],
                    'input_conditions': json.loads(row[4])
                })
            
            return batches
            
        except Exception as e:
            logger.error(f"Error getting recent batches: {e}")
            return []
        finally:
            conn.close()


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Initialize manager
    manager = DatasetManager()
    
    # Store a sample prediction batch
    sample_predictions = [
        {
            'hour_offset': 1,
            'predicted_aqi': 55,
            'confidence_interval': [45, 65],
            'health_risk': {'level': 'Good'},
            'model_type': 'heuristic',
            'weather_conditions': {
                'temperature': 72,
                'humidity': 60,
                'wind_speed': 5,
                'pressure': 30.0,
                'cloud_cover': 40
            }
        }
    ]
    
    input_data = {
        'air_quality': {'aqi': 50},
        'weather': {'temperature': 70, 'humidity': 55}
    }
    
    batch_id = manager.store_prediction_batch(sample_predictions, input_data)
    print(f"Stored batch: {batch_id}")
    
    # Store actual AQI
    actual_data = {
        'timestamp': datetime.now(),
        'aqi': 52,
        'pm25': 20,
        'location': '10001'
    }
    manager.store_actual_aqi(actual_data)
    
    # Get recent batches
    batches = manager.get_recent_batches(5)
    print(f"Recent batches: {len(batches)}")
    
    print("Dataset manager test complete!")