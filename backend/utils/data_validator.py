from pydantic import ValidationError
from typing import List, Dict, Any, NamedTuple
import numpy as np
import logging

logger = logging.getLogger("PhySimAI.validator")

class ValidationResult(NamedTuple):
    is_valid: bool
    errors: List[str]
    warnings: List[str]

def validate_physics_data(frame_data) -> ValidationResult:
    """Validate physics data for consistency and realism"""
    errors = []
    warnings = []
    
    try:
        # Energy conservation check
        total_energy = frame_data.total_system_energy
        kinetic = frame_data.total_kinetic_energy
        potential = frame_data.total_potential_energy
        
        calculated_total = kinetic + potential
        energy_diff = abs(total_energy - calculated_total)
        
        if energy_diff > (abs(total_energy) * 0.1):  # 10% tolerance
            warnings.append(f"Energy conservation violation: {energy_diff:.3f}")
        
        # Velocity sanity checks
        for obj_state in frame_data.object_states:
            linear_vel = obj_state.velocity_linear
            velocity_magnitude = (linear_vel.x**2 + linear_vel.y**2 + linear_vel.z**2)**0.5
            
            # Check for unrealistic velocities (>1000 m/s)
            if velocity_magnitude > 1000:
                warnings.append(f"High velocity detected for {obj_state.object_id}: {velocity_magnitude:.2f} m/s")
            
            # Check for NaN or infinite values
            if not all(np.isfinite([linear_vel.x, linear_vel.y, linear_vel.z])):
                errors.append(f"Invalid velocity values for {obj_state.object_id}")
            
            # Position sanity check
            pos = obj_state.position
            if not all(np.isfinite([pos.x, pos.y, pos.z])):
                errors.append(f"Invalid position values for {obj_state.object_id}")
            
            # Check if object is falling through the world (y < -1000)
            if pos.y < -1000:
                warnings.append(f"Object {obj_state.object_id} may have fallen through world")
        
        # Frame timing validation
        if frame_data.timestamp < 0:
            errors.append("Negative timestamp not allowed")
        
        # ML confidence validation
        if frame_data.ml_prediction_used and frame_data.ml_confidence_score is None:
            errors.append("ML confidence score required when ML prediction is used")
        
        is_valid = len(errors) == 0
        
        if warnings:
            logger.warning(f"Physics validation warnings for frame {frame_data.frame_number}: {warnings}")
        
        return ValidationResult(is_valid, errors, warnings)
        
    except Exception as e:
        logger.error(f"Physics validation error: {str(e)}")
        return ValidationResult(False, [f"Validation error: {str(e)}"], [])

def sanitize_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Clean and sanitize incoming data"""
    
    def clean_float(value):
        """Clean float values"""
        if isinstance(value, (int, float)):
            if np.isnan(value) or np.isinf(value):
                return 0.0
            return float(value)
        return value
    
    def clean_dict(d):
        """Recursively clean dictionary"""
        if isinstance(d, dict):
            return {k: clean_dict(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [clean_dict(item) for item in d]
        elif isinstance(d, (int, float)):
            return clean_float(d)
        else:
            return d
    
    return clean_dict(data)

def validate_batch_consistency(frames: List[Dict[str, Any]]) -> ValidationResult:
    """Validate consistency across a batch of frames"""
    errors = []
    warnings = []
    
    if not frames:
        return ValidationResult(False, ["Empty frame batch"], [])
    
    # Check frame number sequence
    frame_numbers = [f.get('frame_number', -1) for f in frames]
    if not all(isinstance(fn, int) and fn >= 0 for fn in frame_numbers):
        errors.append("Invalid frame numbers in batch")
    
    # Check for missing frames in sequence
    if len(set(frame_numbers)) != len(frame_numbers):
        errors.append("Duplicate frame numbers in batch")
    
    # Timestamp consistency
    timestamps = [f.get('timestamp', 0) for f in frames]
    if not all(t2 >= t1 for t1, t2 in zip(timestamps, timestamps[1:])):
        warnings.append("Non-monotonic timestamps detected")
    
    # Object consistency across frames
    first_frame_objects = set(obj['object_id'] for obj in frames[0].get('object_states', []))
    for i, frame in enumerate(frames[1:], 1):
        frame_objects = set(obj['object_id'] for obj in frame.get('object_states', []))
        if frame_objects != first_frame_objects:
            warnings.append(f"Object set changed between frames 0 and {i}")
    
    is_valid = len(errors) == 0
    return ValidationResult(is_valid, errors, warnings)
