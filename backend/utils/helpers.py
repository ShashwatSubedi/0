import re
import logging

logger = logging.getLogger(__name__)

def validate_zip_code(zip_code):
    """Validate US zip code format"""
    pattern = r'^\d{5}(-\d{4})?$'
    return bool(re.match(pattern, str(zip_code)))

def get_location_info(zip_code):
    """Get state and county codes for zip code"""
    # Mapping of major zip codes to state/county codes
    # For production, use a proper database or API
    zip_mapping = {
        '37201': {'state_code': '47', 'county_code': '037', 'name': 'Nashville, TN'},
        '10001': {'state_code': '36', 'county_code': '061', 'name': 'New York, NY'},
        '90210': {'state_code': '06', 'county_code': '037', 'name': 'Beverly Hills, CA'},
        '60601': {'state_code': '17', 'county_code': '031', 'name': 'Chicago, IL'},
        '02101': {'state_code': '25', 'county_code': '025', 'name': 'Boston, MA'},
        '77001': {'state_code': '48', 'county_code': '201', 'name': 'Houston, TX'},
        '85001': {'state_code': '04', 'county_code': '013', 'name': 'Phoenix, AZ'},
        '94101': {'state_code': '06', 'county_code': '075', 'name': 'San Francisco, CA'},
    }
    
    return zip_mapping.get(zip_code[:5])