from sqlalchemy.orm import Session
from sqlalchemy import text, and_, or_
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

from database.models import (
    SimulationRun, SimulationObject, FrameData, 
    ObjectFrameState, ParameterChange, UserFeedback
)

logger = logging.getLogger("PhySimAI.data_extractor")

class MLDataExtractor:
    """Extract and format data for ML model training"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def get_parameter_optimizer_dataset(
        self, 
        scenario_types: Optional[List[str]] = None,
        min_frames: int = 100,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Extract dataset for Parameter Optimizer training
        
        Returns DataFrame with:
        - Input features: object properties, environmental context, user goals
        - Target labels: optimal physics parameters based on user satisfaction
        """
        
        query = """
        SELECT 
            sr.scenario_type,
            sr.user_goal,
            sr.gravity,
            sr.time_step,
            sr.avg_fps,
            sr.ml_accuracy_score,
            sr.duration_seconds,
            
            so.object_type,
            so.initial_mass,
            so.density,
            so.restitution,
            so.friction,
            so.damping_linear,
            so.damping_angular,
            so.initial_position_x,
            so.initial_position_y,
            so.initial_position_z,
            
            pc.parameter_name,
            pc.old_value,
            pc.new_value,
            pc.change_reason,
            pc.user_satisfaction,
            pc.simulation_improved,
            
            COUNT(fd.id) as total_frames
            
        FROM simulation_runs sr
        JOIN simulation_objects so ON sr.id = so.simulation_id
        LEFT JOIN parameter_changes pc ON sr.id = pc.simulation_id
        LEFT JOIN frame_data fd ON sr.id = fd.simulation_id
        
        WHERE sr.end_time IS NOT NULL
        AND sr.total_frames >= :min_frames
        """
        
        params = {"min_frames": min_frames}
        
        if scenario_types:
            query += " AND sr.scenario_type IN :scenario_types"
            params["scenario_types"] = tuple(scenario_types)
            
        query += " GROUP BY sr.id, so.id, pc.id"
        
        if limit:
            query += f" LIMIT {limit}"
        
        result = self.db.execute(text(query), params)
        columns = result.keys()
        data = result.fetchall()
        
        df = pd.DataFrame(data, columns=columns)
        
        logger.info(f"Extracted parameter optimizer dataset: {len(df)} records")
        return df
    
    def get_surrogate_model_sequences(
        self,
        sequence_length: int = 10,
        prediction_horizon: int = 3,
        scenario_types: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract time-series sequences for Surrogate Model training
        
        Returns:
        - X: Input sequences (batch_size, sequence_length, features)
        - y: Target sequences (batch_size, prediction_horizon, features)
        """
        
        query = """
        SELECT 
            sr.run_id,
            fd.frame_number,
            fd.timestamp,
            fd.total_kinetic_energy,
            fd.total_potential_energy,
            
            ofs.object_id,
            ofs.position_x, ofs.position_y, ofs.position_z,
            ofs.velocity_linear_x, ofs.velocity_linear_y, ofs.velocity_linear_z,
            ofs.velocity_angular_x, ofs.velocity_angular_y, ofs.velocity_angular_z,
            ofs.force_applied_x, ofs.force_applied_y, ofs.force_applied_z,
            ofs.is_colliding,
            ofs.collision_force_magnitude
            
        FROM simulation_runs sr
        JOIN frame_data fd ON sr.id = fd.simulation_id
        JOIN object_frame_states ofs ON fd.id = ofs.frame_id
        
        WHERE sr.end_time IS NOT NULL
        AND sr.total_frames >= :min_frames
        """
        
        params = {"min_frames": sequence_length + prediction_horizon}
        
        if scenario_types:
            query += " AND sr.scenario_type IN :scenario_types"
            params["scenario_types"] = tuple(scenario_types)
            
        query += " ORDER BY sr.run_id, fd.frame_number, ofs.object_id"
        
        if limit:
            query += f" LIMIT {limit}"
        
        result = self.db.execute(text(query), params)
        df = pd.DataFrame(result.fetchall(), columns=result.keys())
        
        # Process into sequences
        sequences_x = []
        sequences_y = []
        
        for run_id in df['run_id'].unique():
            run_data = df[df['run_id'] == run_id].sort_values('frame_number')
            
            # Group by frame to get all objects per frame
            frames = []
            for frame_num in run_data['frame_number'].unique():
                frame_data = run_data[run_data['frame_number'] == frame_num]
                
                # Flatten object states into single feature vector
                features = []
                for _, obj in frame_data.iterrows():
                    obj_features = [
                        obj['position_x'], obj['position_y'], obj['position_z'],
                        obj['velocity_linear_x'], obj['velocity_linear_y'], obj['velocity_linear_z'],
                        obj['velocity_angular_x'], obj['velocity_angular_y'], obj['velocity_angular_z'],
                        obj['force_applied_x'], obj['force_applied_y'], obj['force_applied_z'],
                        float(obj['is_colliding']),
                        obj['collision_force_magnitude'] or 0.0
                    ]
                    features.extend(obj_features)
                
                # Add global physics state
                features.extend([
                    frame_data.iloc[0]['total_kinetic_energy'],
                    frame_data.iloc[0]['total_potential_energy']
                ])
                
                frames.append(features)
            
            # Create sliding windows
            for i in range(len(frames) - sequence_length - prediction_horizon + 1):
                x_seq = frames[i:i + sequence_length]
                y_seq = frames[i + sequence_length:i + sequence_length + prediction_horizon]
                
                sequences_x.append(x_seq)
                sequences_y.append(y_seq)
        
        X = np.array(sequences_x)
        y = np.array(sequences_y)
        
        logger.info(f"Extracted surrogate model sequences: {X.shape[0]} sequences, {X.shape[1]} timesteps, {X.shape[2]} features")
        return X, y
    
    def get_user_feedback_dataset(
        self,
        feedback_types: Optional[List[str]] = None,
        min_confidence: float = 0.0
    ) -> pd.DataFrame:
        """Extract user feedback data for learning loop training"""
        
        query = """
        SELECT 
            uf.user_session_id,
            uf.feedback_type,
            uf.ml_suggestion_accepted,
            uf.satisfaction_rating,
            uf.feedback_text,
            uf.model_version,
            uf.prediction_confidence,
            
            sr.scenario_type,
            sr.user_goal,
            sr.avg_fps,
            sr.ml_accuracy_score,
            
            pc.parameter_name,
            pc.old_value,
            pc.new_value,
            pc.change_reason
            
        FROM user_feedback uf
        JOIN simulation_runs sr ON uf.simulation_run_id = sr.run_id  
        LEFT JOIN parameter_changes pc ON sr.id = pc.simulation_id
        
        WHERE uf.prediction_confidence >= :min_confidence
        """
        
        params = {"min_confidence": min_confidence}
        
        if feedback_types:
            query += " AND uf.feedback_type IN :feedback_types"
            params["feedback_types"] = tuple(feedback_types)
        
        result = self.db.execute(text(query), params)
        df = pd.DataFrame(result.fetchall(), columns=result.keys())
        
        logger.info(f"Extracted user feedback dataset: {len(df)} records")
        return df
    
    def get_simulation_statistics(self) -> Dict[str, Any]:
        """Get comprehensive dataset statistics"""
        
        stats = {}
        
        # Basic counts
        stats['total_simulations'] = self.db.query(SimulationRun).count()
        stats['total_frames'] = self.db.query(FrameData).count()
        stats['total_parameter_changes'] = self.db.query(ParameterChange).count()
        stats['total_feedback_entries'] = self.db.query(UserFeedback).count()
        
        # Scenario distribution
        scenario_dist = self.db.execute(text("""
            SELECT scenario_type, COUNT(*) as count 
            FROM simulation_runs 
            GROUP BY scenario_type
        """)).fetchall()
        stats['scenario_distribution'] = {row[0]: row[1] for row in scenario_dist}
        
        # Average simulation metrics
        avg_metrics = self.db.execute(text("""
            SELECT 
                AVG(duration_seconds) as avg_duration,
                AVG(avg_fps) as avg_fps,
                AVG(total_frames) as avg_frames,
                AVG(ml_predictions_used) as avg_ml_predictions,
                AVG(ml_accuracy_score) as avg_ml_accuracy
            FROM simulation_runs 
            WHERE end_time IS NOT NULL
        """)).fetchone()
        
        if avg_metrics:
            stats['average_metrics'] = {
                'duration_seconds': avg_metrics[0],
                'fps': avg_metrics[1], 
                'frames': avg_metrics[2],
                'ml_predictions': avg_metrics[3],
                'ml_accuracy': avg_metrics[4]
            }
        
        # Data quality metrics
        quality_metrics = self.db.execute(text("""
            SELECT 
                COUNT(CASE WHEN ml_prediction_used = 1 THEN 1 END) as frames_with_ml,
                COUNT(CASE WHEN ml_confidence_score > 0.8 THEN 1 END) as high_confidence_frames,
                AVG(total_system_energy) as avg_system_energy,
                COUNT(CASE WHEN ABS(total_system_energy - (total_kinetic_energy + total_potential_energy)) > 0.1 * ABS(total_system_energy) THEN 1 END) as energy_violations
            FROM frame_data
        """)).fetchone()
        
        if quality_metrics:
            stats['data_quality'] = {
                'frames_with_ml_predictions': quality_metrics[0],
                'high_confidence_predictions': quality_metrics[1],
                'average_system_energy': quality_metrics[2],
                'energy_conservation_violations': quality_metrics[3]
            }
        
        return stats

def get_ml_extractor(db: Session) -> MLDataExtractor:
    """Factory function to get ML data extractor"""
    return MLDataExtractor(db)
