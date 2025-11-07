from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
from api.routes import api_bp
from api.rl_routes import rl_bp
from config.config import Config
import logging
import atexit
from datetime import datetime

app = Flask(__name__, 
           template_folder='../frontend/templates',
           static_folder='../frontend/static')
app.config.from_object(Config)
CORS(app)

# Register blueprints
app.register_blueprint(api_bp, url_prefix='/api')
app.register_blueprint(rl_bp, url_prefix='/api/rl')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration flags
ENABLE_AQI_TRACKER = True  # Background AQI fetching
ENABLE_RL_SYSTEM = True     # RL comparison and continuous learning

# Initialize AQI Tracker (optional)
if ENABLE_AQI_TRACKER:
    try:
        from api.aqi_tracker import initialize_tracker, start_tracker, stop_tracker
        
        tracker = initialize_tracker(zip_code='37201', interval_minutes=60)
        start_tracker()
        logger.info("✅ AQI Tracker service started")
        
        atexit.register(stop_tracker)
        
    except Exception as e:
        logger.warning(f"Failed to start AQI Tracker: {e}")
        logger.warning("App will run without automatic AQI tracking")

# Initialize RL Comparison System (optional)
if ENABLE_RL_SYSTEM:
    try:
        from models.rl_comparison_system import initialize_rl_system, start_rl_system, stop_rl_system
        
        rl_system = initialize_rl_system(
            zip_code='37201',
            comparison_interval_hours=1  # Compare every hour
        )
        start_rl_system()
        logger.info("✅ RL Comparison System started")
        
        atexit.register(stop_rl_system)
        
    except Exception as e:
        logger.warning(f"Failed to start RL System: {e}")
        logger.warning("App will run without RL learning")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/comparison')
def comparison():
    """Comparison viewer page"""
    return render_template('comparison.html')


@app.route('/rl-dashboard')
def rl_dashboard():
    """RL performance dashboard"""
    return render_template('rl_dashboard.html')


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'services': {
            'tracker_enabled': ENABLE_AQI_TRACKER,
            'rl_system_enabled': ENABLE_RL_SYSTEM
        }
    })


@app.route('/api/system/status')
def system_status():
    """Get overall system status"""
    status = {
        'timestamp': datetime.now().isoformat(),
        'services': {}
    }
    
    # AQI Tracker status
    if ENABLE_AQI_TRACKER:
        try:
            from api.aqi_tracker import get_tracker_status
            status['services']['aqi_tracker'] = get_tracker_status()
        except:
            status['services']['aqi_tracker'] = {'is_running': False}
    
    # RL System status
    if ENABLE_RL_SYSTEM:
        try:
            from models.rl_comparison_system import get_rl_system_status
            status['services']['rl_system'] = get_rl_system_status()
        except:
            status['services']['rl_system'] = {'is_running': False}
    
    return jsonify(status)


if __name__ == '__main__':
    logger.info("=" * 80)
    logger.info("🌍 AIR QUALITY PREDICTION SYSTEM - STARTING")
    logger.info("=" * 80)
    logger.info(f"Time: {datetime.now()}")
    logger.info(f"AQI Tracker: {'✅ Enabled' if ENABLE_AQI_TRACKER else '❌ Disabled'}")
    logger.info(f"RL System: {'✅ Enabled' if ENABLE_RL_SYSTEM else '❌ Disabled'}")
    logger.info("=" * 80)
    logger.info("\n📊 Available Pages:")
    logger.info("  • Main Predictor:    http://localhost:5000/")
    logger.info("  • Comparison:        http://localhost:5000/comparison")
    logger.info("  • RL Dashboard:      http://localhost:5000/rl-dashboard")
    logger.info("  • Health Check:      http://localhost:5000/health")
    logger.info("\n🔌 API Endpoints:")
    logger.info("  • Standard API:      /api/*")
    logger.info("  • RL API:            /api/rl/*")
    logger.info("  • System Status:     /api/system/status")
    logger.info("\n" + "=" * 80 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)