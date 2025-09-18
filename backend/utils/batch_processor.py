from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import List, Dict, Any
import logging
from contextlib import contextmanager
import time

from database.models import SimulationRun, FrameData, ObjectFrameState
from utils.data_validator import validate_batch_consistency, sanitize_data

logger = logging.getLogger("PhySimAI.batch_processor")

class BatchProcessor:
    def __init__(self, batch_size: int = 50):
        self.batch_size = batch_size
    
    @contextmanager
    def timer(self, operation_name: str):
        """Context manager for timing operations"""
        start = time.time()
        try:
            yield
        finally:
            duration = time.time() - start
            logger.debug(f"{operation_name} took {duration:.3f} seconds")
    
    def process_frame_batch(self, batch_data: Dict[str, Any], db: Session) -> bool:
        """Process a batch of frames efficiently"""
        try:
            run_id = batch_data['run_id']
            frames = batch_data['frames']
            
            # Validate batch consistency
            validation_result = validate_batch_consistency(frames)
            if not validation_result.is_valid:
                logger.error(f"Batch validation failed: {validation_result.errors}")
                return False
            
            # Get simulation
            simulation = db.query(SimulationRun).filter(
                SimulationRun.run_id == run_id
            ).first()
            
            if not simulation:
                logger.error(f"Simulation {run_id} not found")
                return False
            
            with self.timer(f"Processing batch of {len(frames)} frames"):
                # Prepare bulk insert data
                frame_records = []
                object_state_records = []
                
                for frame_data in frames:
                    # Sanitize frame data
                    clean_frame = sanitize_data(frame_data)
                    
                    # Create frame record
                    frame_record = {
                        'simulation_id': simulation.id,
                        'frame_number': clean_frame['frame_number'],
                        'timestamp': clean_frame['timestamp'],
                        'total_kinetic_energy': clean_frame['total_kinetic_energy'],
                        'total_potential_energy': clean_frame['total_potential_energy'],
                        'total_system_energy': clean_frame['total_system_energy'],
                        'ml_prediction_used': clean_frame.get('ml_prediction_used', False),
                        'ml_confidence_score': clean_frame.get('ml_confidence_score'),
                        'prediction_accuracy': clean_frame.get('prediction_accuracy')
                    }
                    frame_records.append(frame_record)
                    
                    # Create object state records
                    for obj_state in clean_frame['object_states']:
                        state_record = {
                            'frame_number': clean_frame['frame_number'],  # Temporary reference
                            'object_id_ref': obj_state['object_id'],  # Temporary reference
                            'position_x': obj_state['position']['x'],
                            'position_y': obj_state['position']['y'],
                            'position_z': obj_state['position']['z'],
                            'rotation_x': obj_state['rotation']['x'],
                            'rotation_y': obj_state['rotation']['y'],
                            'rotation_z': obj_state['rotation']['z'],
                            'rotation_w': obj_state['rotation']['w'],
                            'velocity_linear_x': obj_state['velocity_linear']['x'],
                            'velocity_linear_y': obj_state['velocity_linear']['y'],
                            'velocity_linear_z': obj_state['velocity_linear']['z'],
                            'velocity_angular_x': obj_state['velocity_angular']['x'],
                            'velocity_angular_y': obj_state['velocity_angular']['y'],
                            'velocity_angular_z': obj_state['velocity_angular']['z'],
                            'force_applied_x': obj_state['force_applied']['x'],
                            'force_applied_y': obj_state['force_applied']['y'],
                            'force_applied_z': obj_state['force_applied']['z'],
                            'torque_applied_x': obj_state['torque_applied']['x'],
                            'torque_applied_y': obj_state['torque_applied']['y'],
                            'torque_applied_z': obj_state['torque_applied']['z'],
                            'is_colliding': obj_state.get('is_colliding', False),
                            'collision_normal_x': obj_state.get('collision_normal', {}).get('x'),
                            'collision_normal_y': obj_state.get('collision_normal', {}).get('y'),
                            'collision_normal_z': obj_state.get('collision_normal', {}).get('z'),
                            'collision_force_magnitude': obj_state.get('collision_force_magnitude')
                        }
                        object_state_records.append(state_record)
                
                # Bulk insert frames
                with self.timer("Bulk inserting frames"):
                    result = db.execute(
                        text("""
                        INSERT INTO frame_data (
                            simulation_id, frame_number, timestamp,
                            total_kinetic_energy, total_potential_energy, total_system_energy,
                            ml_prediction_used, ml_confidence_score, prediction_accuracy
                        ) VALUES (
                            :simulation_id, :frame_number, :timestamp,
                            :total_kinetic_energy, :total_potential_energy, :total_system_energy,
                            :ml_prediction_used, :ml_confidence_score, :prediction_accuracy
                        )
                        """), 
                        frame_records
                    )
                
                # Get frame IDs and object IDs for object states
                frame_id_map = {}
                for i, frame_data in enumerate(frames):
                    frame_result = db.execute(
                        text("""
                        SELECT id FROM frame_data 
                        WHERE simulation_id = :sim_id AND frame_number = :frame_num
                        """),
                        {'sim_id': simulation.id, 'frame_num': frame_data['frame_number']}
                    ).first()
                    if frame_result:
                        frame_id_map[frame_data['frame_number']] = frame_result[0]
                
                # Get object ID mappings
                object_id_map = {}
                objects = db.execute(
                    text("""
                    SELECT id, object_id FROM simulation_objects 
                    WHERE simulation_id = :sim_id
                    """),
                    {'sim_id': simulation.id}
                ).fetchall()
                
                for obj_db_id, obj_id in objects:
                    object_id_map[obj_id] = obj_db_id
                
                # Update object state records with proper IDs
                for state_record in object_state_records:
                    frame_num = state_record.pop('frame_number')
                    obj_id_ref = state_record.pop('object_id_ref')
                    
                    state_record['frame_id'] = frame_id_map[frame_num]
                    state_record['object_id'] = object_id_map[obj_id_ref]
                
                # Bulk insert object states
                with self.timer("Bulk inserting object states"):
                    db.execute(
                        text("""
                        INSERT INTO object_frame_states (
                            frame_id, object_id,
                            position_x, position_y, position_z,
                            rotation_x, rotation_y, rotation_z, rotation_w,
                            velocity_linear_x, velocity_linear_y, velocity_linear_z,
                            velocity_angular_x, velocity_angular_y, velocity_angular_z,
                            force_applied_x, force_applied_y, force_applied_z,
                            torque_applied_x, torque_applied_y, torque_applied_z,
                            is_colliding, collision_normal_x, collision_normal_y, collision_normal_z,
                            collision_force_magnitude
                        ) VALUES (
                            :frame_id, :object_id,
                            :position_x, :position_y, :position_z,
                            :rotation_x, :rotation_y, :rotation_z, :rotation_w,
                            :velocity_linear_x, :velocity_linear_y, :velocity_linear_z,
                            :velocity_angular_x, :velocity_angular_y, :velocity_angular_z,
                            :force_applied_x, :force_applied_y, :force_applied_z,
                            :torque_applied_x, :torque_applied_y, :torque_applied_z,
                            :is_colliding, :collision_normal_x, :collision_normal_y, :collision_normal_z,
                            :collision_force_magnitude
                        )
                        """),
                        object_state_records
                    )
                
                db.commit()
                logger.info(f"Successfully processed batch: {len(frames)} frames, {len(object_state_records)} object states")
                return True
                
        except Exception as e:
            db.rollback()
            logger.error(f"Batch processing failed: {str(e)}")
            return False

# Global processor instance
batch_processor = BatchProcessor()

async def process_frame_batch(batch_data: Dict[str, Any], db: Session):
    """Async wrapper for batch processing"""
    return batch_processor.process_frame_batch(batch_data, db)
