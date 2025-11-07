from flask import Blueprint, request, jsonify
import logging
from models.predictor import AirQualityPredictor
from models.dataset_manager import DatasetManager
from api.data_collector import DataCollector
from datetime import datetime

logger = logging.getLogger(__name__)

# Initialize the Blueprint
api_bp = Blueprint('api', __name__)

# --- Global Initialization ---
try:
    predictor = AirQualityPredictor(use_ensemble=False) 
    dataset_manager = DatasetManager()
    data_collector = DataCollector()
    
    if not predictor.is_loaded:
        logger.warning("Predictor initialized, but no ML model loaded. Using heuristic fallback.")
    else:
        logger.info("ML Predictor successfully loaded and ready.")
except Exception as e:
    logger.critical(f"FATAL ERROR: Could not initialize services: {e}")
    predictor = None
    dataset_manager = None
    data_collector = None


@api_bp.route('/predict/24hours', methods=['POST'])
def predict_24hours():
    """Generate hourly predictions with automatic weather fetching"""
    
    if predictor is None or data_collector is None:
        return jsonify({'error': 'Prediction service failed to initialize.'}), 503
        
    try:
        raw_input = request.get_json()
        if not raw_input:
            return jsonify({'error': 'No input data received.'}), 400

        logger.info(f"Received prediction request: {raw_input}")

        # Extract hours
        hours = int(raw_input.get('hours', 24))
        ALLOWED_HOURS = [1, 2, 4, 6, 12, 18, 24, 48]
        if hours not in ALLOWED_HOURS:
            hours = 24
        
        # Check if zip code is provided (for auto-fetch weather)
        zip_code = raw_input.get('zip_code')
        
        if zip_code:
            # AUTO-FETCH MODE: Get real weather and AQI from APIs
            logger.info(f"Auto-fetching weather and AQI for zip code: {zip_code}")
            
            # Collect all data for the location
            collected_data = data_collector.collect_all_data(zip_code)
            
            if not collected_data.get('air_quality') or not collected_data.get('weather'):
                return jsonify({
                    'error': 'Could not fetch data for the provided zip code. Please check the zip code or provide manual inputs.'
                }), 400
            
            current_data = {
                'air_quality': collected_data['air_quality'],
                'weather': collected_data['weather']
            }
            
            logger.info(f"Auto-fetched - AQI: {current_data['air_quality'].get('aqi')}, "
                       f"Temp: {current_data['weather'].get('temperature')}°F")
        
        else:
            # MANUAL MODE: Use provided weather data
            logger.info("Using manually provided weather conditions")
            
            current_data = {
                'air_quality': {
                    'aqi': float(raw_input.get('aqi_lagged', 50))
                },
                'weather': {
                    'temperature': float(raw_input.get('temperature', 70)),
                    'humidity': float(raw_input.get('humidity', 50)),
                    'wind_speed': float(raw_input.get('wind_speed', 5)),
                    'pressure': float(raw_input.get('pressure', 30)),
                    'cloud_cover': float(raw_input.get('cloud_cover', 50))
                }
            }
        
        # Generate hourly predictions
        predictions = predictor.predict_hourly_sequence(current_data, hours=hours)
        
        # Store predictions in database
        if dataset_manager:
            try:
                batch_id = dataset_manager.store_prediction_batch(predictions, current_data)
                logger.info(f"Stored prediction batch: {batch_id}")
            except Exception as e:
                logger.warning(f"Failed to store predictions: {e}")
        
        logger.info(f"Generated {len(predictions)} hourly predictions")

        return jsonify({
            'success': True,
            'predictions': predictions,
            'request_time': datetime.now().isoformat(),
            'forecast_hours': hours,
            'input_mode': 'auto' if zip_code else 'manual',
            'location': zip_code if zip_code else 'manual'
        })

    except ValueError as e:
        logger.error(f"ValueError: {e}")
        return jsonify({'error': f'Invalid data format: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error during 24-hour prediction: {e}", exc_info=True)
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500


@api_bp.route('/weather/current', methods=['POST'])
def get_current_weather():
    """Fetch current weather and AQI for a zip code"""
    
    if data_collector is None:
        return jsonify({'error': 'Data collector not available'}), 503
    
    try:
        data = request.get_json()
        zip_code = data.get('zip_code')
        
        if not zip_code:
            return jsonify({'error': 'Zip code is required'}), 400
        
        logger.info(f"Fetching current conditions for zip code: {zip_code}")
        
        # Collect data
        collected_data = data_collector.collect_all_data(zip_code)
        
        if not collected_data.get('air_quality') or not collected_data.get('weather'):
            return jsonify({
                'error': 'Could not fetch data for the provided zip code'
            }), 404
        
        return jsonify({
            'success': True,
            'air_quality': collected_data['air_quality'],
            'weather': collected_data['weather'],
            'location': zip_code
        })
        
    except Exception as e:
        logger.error(f"Error fetching current weather: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@api_bp.route('/predict', methods=['POST'])
def predict_aqi():
    """Single prediction endpoint (legacy support)"""
    
    if predictor is None:
        return jsonify({'error': 'The prediction service failed to initialize.'}), 503
        
    try:
        raw_input = request.get_json()
        if not raw_input:
            return jsonify({'error': 'No input data received.'}), 400

        logger.info(f"Received single prediction request: {raw_input}")

        aqi_lagged = raw_input.get('aqi_lagged')
        if aqi_lagged is None:
            return jsonify({'error': 'Missing required feature: aqi_lagged'}), 400

        current_data = {
            'air_quality': {
                'aqi': float(aqi_lagged) 
            },
            'weather': {
                'temperature': float(raw_input.get('temperature', 70)),
                'humidity': float(raw_input.get('humidity', 50)),
                'wind_speed': float(raw_input.get('wind_speed', 5)),
                'pressure': float(raw_input.get('pressure', 30)),
                'cloud_cover': float(raw_input.get('cloud_cover', 50))
            }
        }
        
        forecast_hours = int(raw_input.get('forecast_hours', 1))
        prediction_result = predictor.predict(current_data, forecast_hours=forecast_hours)
        
        logger.info(f"Single prediction result: {prediction_result}")

        return jsonify({
            'success': True,
            'prediction': prediction_result
        })

    except ValueError as e:
        return jsonify({'error': f'Invalid data format: {str(e)}'}), 400
    except Exception as e:
        logger.error(f"Error during prediction: {e}", exc_info=True)
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500


@api_bp.route('/comparison/data', methods=['GET'])
def get_comparison_data():
    """Get prediction vs actual AQI comparison data for graphing"""
    
    if dataset_manager is None:
        return jsonify({'error': 'Dataset manager not available'}), 503
    
    try:
        hours_back = int(request.args.get('hours_back', 24))
        comparison = dataset_manager.get_comparison_data(hours_back=hours_back)
        
        return jsonify(comparison)
        
    except Exception as e:
        logger.error(f"Error getting comparison data: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@api_bp.route('/actual-aqi', methods=['POST'])
def store_actual_aqi():
    """Store actual AQI reading for comparison"""
    
    if dataset_manager is None:
        return jsonify({'error': 'Dataset manager not available'}), 503
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        dataset_manager.store_actual_aqi(data)
        
        return jsonify({'success': True, 'message': 'Actual AQI stored successfully'})
        
    except Exception as e:
        logger.error(f"Error storing actual AQI: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@api_bp.route('/accuracy', methods=['GET'])
def get_prediction_accuracy():
    """Get prediction accuracy metrics"""
    
    if dataset_manager is None:
        return jsonify({'error': 'Dataset manager not available'}), 503
    
    try:
        batch_id = request.args.get('batch_id')
        hours_back = int(request.args.get('hours_back', 24))
        
        accuracy = dataset_manager.get_prediction_accuracy(
            batch_id=batch_id,
            hours_back=hours_back
        )
        
        return jsonify(accuracy)
        
    except Exception as e:
        logger.error(f"Error getting accuracy: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@api_bp.route('/batches/recent', methods=['GET'])
def get_recent_batches():
    """Get recent prediction batches"""
    
    if dataset_manager is None:
        return jsonify({'error': 'Dataset manager not available'}), 503
    
    try:
        limit = int(request.args.get('limit', 10))
        batches = dataset_manager.get_recent_batches(limit=limit)
        
        return jsonify({'success': True, 'batches': batches})
        
    except Exception as e:
        logger.error(f"Error getting recent batches: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500