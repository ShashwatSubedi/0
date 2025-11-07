"""
API Routes for RL Prediction System
"""

from flask import Blueprint, request, jsonify
import logging
from models.rl_predictor import RLAQIPredictor
from models.rl_comparison_system import rl_system
from datetime import datetime

logger = logging.getLogger(__name__)

# Create RL blueprint
rl_bp = Blueprint('rl', __name__)

# Initialize RL predictor
try:
    rl_predictor = RLAQIPredictor()
    rl_predictor.load_model()
    logger.info("RL Predictor loaded successfully")
except Exception as e:
    logger.error(f"Could not initialize RL Predictor: {e}")
    rl_predictor = None


@rl_bp.route('/predict', methods=['POST'])
def rl_predict():
    """
    Make prediction using RL model
    """
    if rl_predictor is None:
        return jsonify({'error': 'RL Predictor not available'}), 503
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Make prediction
        predicted_aqi = rl_predictor.predict(data)
        
        return jsonify({
            'success': True,
            'predicted_aqi': round(predicted_aqi, 1),
            'model_type': 'reinforcement_learning',
            'prediction_time': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Error in RL prediction: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/performance', methods=['GET'])
def get_rl_performance():
    """
    Get RL model performance metrics
    """
    if rl_predictor is None:
        return jsonify({'error': 'RL Predictor not available'}), 503
    
    try:
        performance = rl_predictor.get_performance_summary()
        return jsonify({
            'success': True,
            'performance': performance
        })
    except Exception as e:
        logger.error(f"Error getting performance: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/train', methods=['POST'])
def trigger_training():
    """
    Manually trigger RL model training
    """
    if rl_predictor is None:
        return jsonify({'error': 'RL Predictor not available'}), 503
    
    try:
        data = request.get_json() or {}
        epochs = int(data.get('epochs', 5))
        min_experiences = int(data.get('min_experiences', 50))
        
        # Train model
        results = rl_predictor.train_from_experiences(
            min_experiences=min_experiences,
            epochs=epochs
        )
        
        if results:
            return jsonify({
                'success': True,
                'results': results,
                'message': 'Training completed successfully'
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Not enough experiences for training'
            }), 400
            
    except Exception as e:
        logger.error(f"Error training RL model: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/system/status', methods=['GET'])
def get_system_status():
    """
    Get RL comparison system status
    """
    if rl_system is None:
        return jsonify({
            'success': False,
            'message': 'RL system not initialized'
        })
    
    try:
        status = rl_system.get_status()
        return jsonify({
            'success': True,
            'status': status
        })
    except Exception as e:
        logger.error(f"Error getting system status: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/system/train', methods=['POST'])
def force_system_training():
    """
    Force the RL system to train immediately
    """
    if rl_system is None:
        return jsonify({'error': 'RL system not initialized'}), 503
    
    try:
        data = request.get_json() or {}
        epochs = int(data.get('epochs', 10))
        
        rl_system.force_training(epochs=epochs)
        
        return jsonify({
            'success': True,
            'message': f'Training triggered with {epochs} epochs'
        })
        
    except Exception as e:
        logger.error(f"Error forcing training: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/experiences', methods=['GET'])
def get_experiences():
    """
    Get stored experiences from RL model
    """
    if rl_predictor is None:
        return jsonify({'error': 'RL Predictor not available'}), 503
    
    try:
        limit = int(request.args.get('limit', 50))
        
        # Get recent experiences
        experiences = list(rl_predictor.experience_buffer)[-limit:]
        
        # Format for JSON
        formatted_experiences = []
        for exp in experiences:
            formatted_experiences.append({
                'timestamp': exp['timestamp'],
                'reward': exp['reward'],
                'predicted_aqi': exp['action'],
                'actual_aqi': exp['actual_outcome']['aqi'],
                'error': abs(exp['action'] - exp['actual_outcome']['aqi'])
            })
        
        return jsonify({
            'success': True,
            'experiences': formatted_experiences,
            'total_count': len(rl_predictor.experience_buffer)
        })
        
    except Exception as e:
        logger.error(f"Error getting experiences: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/rewards/history', methods=['GET'])
def get_reward_history():
    """
    Get reward history for visualization
    """
    if rl_predictor is None:
        return jsonify({'error': 'RL Predictor not available'}), 503
    
    try:
        limit = int(request.args.get('limit', 100))
        
        rewards = rl_predictor.reward_history[-limit:]
        
        # Calculate moving average
        window_size = 10
        moving_avg = []
        for i in range(len(rewards)):
            start = max(0, i - window_size + 1)
            moving_avg.append(sum(rewards[start:i+1]) / (i - start + 1))
        
        return jsonify({
            'success': True,
            'rewards': rewards,
            'moving_average': moving_avg,
            'total_reward': rl_predictor.total_reward,
            'prediction_count': rl_predictor.prediction_count
        })
        
    except Exception as e:
        logger.error(f"Error getting reward history: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@rl_bp.route('/compare', methods=['POST'])
def compare_models():
    """
    Compare RL model with traditional models
    """
    if rl_predictor is None:
        return jsonify({'error': 'RL Predictor not available'}), 503
    
    try:
        data = request.get_json()
        if not data or 'test_data' not in data:
            return jsonify({'error': 'No test data provided'}), 400
        
        test_data = data['test_data']
        
        # Make predictions with RL model
        rl_predictions = []
        for sample in test_data:
            pred = rl_predictor.predict(sample)
            rl_predictions.append(pred)
        
        return jsonify({
            'success': True,
            'rl_predictions': rl_predictions,
            'model_info': {
                'type': 'reinforcement_learning',
                'experiences': len(rl_predictor.experience_buffer),
                'total_reward': rl_predictor.total_reward
            }
        })
        
    except Exception as e:
        logger.error(f"Error comparing models: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500