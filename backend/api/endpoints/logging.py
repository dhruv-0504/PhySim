from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List
import logging
from datetime import datetime

from database.connection import get_db
from database.models import (
    SimulationRun, SimulationObject, FrameData, 
    ObjectFrameState, ParameterChange, UserFeedback
)
from schemas.simulation_schemas import (
    SimulationStart, SimulationEnd, FrameData as FrameSchema,
    FrameDataBatch, ParameterChange as ParameterSchema,
    UserFeedback as FeedbackSchema, APIResponse, LoggingStats
)
from utils.data_validator import validate_physics_data, sanitize_data
from utils.batch_processor import process_frame_batch

router = APIRouter(prefix="/api/v1/logging", tags=["logging"])
logger = logging.getLogger("PhySimAI.logging")

@router.post("/simulation/start", response_model=APIResponse)
async def start_simulation(
    simulation_data: SimulationStart,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Start a new simulation session"""
    try:
        # Check if simulation already exists
        existing = db.query(SimulationRun).filter(
            SimulationRun.run_id == simulation_data.run_id
        ).first()
        
        if existing:
            raise HTTPException(status_code=400, detail="Simulation run_id already exists")
        
        # Create simulation run record
        simulation = SimulationRun(
            run_id=simulation_data.run_id,
            scenario_type=simulation_data.scenario_type.value,
            start_time=datetime.utcnow(),
            user_session_id=simulation_data.user_session_id,
            user_goal=simulation_data.user_goal,
            gravity=simulation_data.gravity,
            time_step=simulation_data.time_step
        )
        
        db.add(simulation)
        db.flush()  # Get the ID without committing
        
        # Create object records
        for obj_data in simulation_data.objects:
            sim_object = SimulationObject(
                simulation_id=simulation.id,
                object_id=obj_data.object_id,
                object_type=obj_data.object_type.value,
                initial_mass=obj_data.mass,
                initial_position_x=obj_data.initial_position.x,
                initial_position_y=obj_data.initial_position.y,
                initial_position_z=obj_data.initial_position.z,
                density=obj_data.density,
                restitution=obj_data.restitution,
                friction=obj_data.friction,
                damping_linear=obj_data.damping_linear,
                damping_angular=obj_data.damping_angular
            )
            db.add(sim_object)
        
        db.commit()
        
        logger.info(f"Started simulation {simulation_data.run_id} with {len(simulation_data.objects)} objects")
        
        return APIResponse(
            success=True,
            message="Simulation started successfully",
            data={"simulation_id": simulation.id, "run_id": simulation_data.run_id}
        )
        
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to start simulation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to start simulation: {str(e)}")

@router.post("/frame", response_model=APIResponse)
async def log_frame_data(
    frame_data: FrameSchema,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Log single frame physics data"""
    try:
        # Validate physics data
        validation_result = validate_physics_data(frame_data)
        if not validation_result.is_valid:
            return APIResponse(
                success=False,
                message="Physics data validation failed",
                errors=validation_result.errors
            )
        
        # Process in background for performance
        background_tasks.add_task(
            process_single_frame, 
            frame_data.dict(), 
            db
        )
        
        return APIResponse(
            success=True,
            message="Frame data queued for processing"
        )
        
    except Exception as e:
        logger.error(f"Failed to log frame data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to log frame: {str(e)}")

@router.post("/frames/batch", response_model=APIResponse)
async def log_frame_batch(
    batch_data: FrameDataBatch,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Log multiple frames in batch for efficiency"""
    try:
        # Validate batch
        for frame in batch_data.frames:
            validation_result = validate_physics_data(frame)
            if not validation_result.is_valid:
                return APIResponse(
                    success=False,
                    message=f"Frame {frame.frame_number} validation failed",
                    errors=validation_result.errors
                )
        
        # Process batch in background
        background_tasks.add_task(
            process_frame_batch,
            batch_data.dict(),
            db
        )
        
        logger.info(f"Batch of {len(batch_data.frames)} frames queued for processing")
        
        return APIResponse(
            success=True,
            message=f"Batch of {len(batch_data.frames)} frames queued for processing"
        )
        
    except Exception as e:
        logger.error(f"Failed to process frame batch: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process batch: {str(e)}")

@router.post("/parameter-change", response_model=APIResponse)
async def log_parameter_change(
    parameter_data: ParameterSchema,
    db: Session = Depends(get_db)
):
    """Log user parameter changes"""
    try:
        # Verify simulation exists
        simulation = db.query(SimulationRun).filter(
            SimulationRun.run_id == parameter_data.run_id
        ).first()
        
        if not simulation:
            raise HTTPException(status_code=404, detail="Simulation not found")
        
        # Create parameter change record
        param_change = ParameterChange(
            simulation_id=simulation.id,
            timestamp=datetime.utcnow(),
            parameter_name=parameter_data.parameter_name,
            object_affected=parameter_data.object_affected,
            old_value=parameter_data.old_value,
            new_value=parameter_data.new_value,
            change_reason=parameter_data.change_reason,
            user_satisfaction=parameter_data.user_satisfaction,
            simulation_improved=parameter_data.simulation_improved
        )
        
        db.add(param_change)
        db.commit()
        
        logger.info(f"Logged parameter change for {parameter_data.run_id}: {parameter_data.parameter_name}")
        
        return APIResponse(
            success=True,
            message="Parameter change logged successfully"
        )
        
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to log parameter change: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to log parameter change: {str(e)}")

@router.post("/user-feedback", response_model=APIResponse)
async def log_user_feedback(
    feedback_data: FeedbackSchema,
    db: Session = Depends(get_db)
):
    """Log user feedback about ML suggestions"""
    try:
        feedback = UserFeedback(
            user_session_id=feedback_data.user_session_id,
            timestamp=datetime.utcnow(),
            simulation_run_id=feedback_data.simulation_run_id,
            feedback_type=feedback_data.feedback_type,
            ml_suggestion_accepted=feedback_data.ml_suggestion_accepted,
            satisfaction_rating=feedback_data.satisfaction_rating,
            feedback_text=feedback_data.feedback_text,
            model_version=feedback_data.model_version,
            prediction_confidence=feedback_data.prediction_confidence
        )
        
        db.add(feedback)
        db.commit()
        
        logger.info(f"Logged user feedback: {feedback_data.feedback_type}")
        
        return APIResponse(
            success=True,
            message="User feedback logged successfully"
        )
        
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to log user feedback: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to log feedback: {str(e)}")

@router.post("/simulation/end", response_model=APIResponse)
async def end_simulation(
    end_data: SimulationEnd,
    db: Session = Depends(get_db)
):
    """Mark simulation as completed"""
    try:
        simulation = db.query(SimulationRun).filter(
            SimulationRun.run_id == end_data.run_id
        ).first()
        
        if not simulation:
            raise HTTPException(status_code=404, detail="Simulation not found")
        
        # Update simulation with end data
        simulation.end_time = end_data.end_time
        simulation.duration_seconds = end_data.duration_seconds
        simulation.avg_fps = end_data.avg_fps
        simulation.total_frames = end_data.total_frames
        simulation.ml_predictions_used = end_data.ml_predictions_used
        simulation.ml_accuracy_score = end_data.ml_accuracy_score
        
        db.commit()
        
        logger.info(f"Simulation {end_data.run_id} completed: {end_data.total_frames} frames, {end_data.duration_seconds:.2f}s")
        
        return APIResponse(
            success=True,
            message="Simulation completed successfully"
        )
        
    except Exception as e:
        db.rollback()
        logger.error(f"Failed to end simulation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to end simulation: {str(e)}")

@router.get("/stats", response_model=LoggingStats)
async def get_logging_stats(db: Session = Depends(get_db)):
    """Get logging statistics"""
    try:
        total_sims = db.query(SimulationRun).count()
        total_frames = db.query(FrameData).count()
        total_changes = db.query(ParameterChange).count()
        
        avg_duration = db.query(SimulationRun.duration_seconds).filter(
            SimulationRun.duration_seconds.isnot(None)
        ).all()
        
        avg_duration_val = sum([d[0] for d in avg_duration]) / len(avg_duration) if avg_duration else 0
        
        latest_sim = db.query(SimulationRun.start_time).order_by(
            SimulationRun.start_time.desc()
        ).first()
        
        return LoggingStats(
            total_simulations=total_sims,
            total_frames_logged=total_frames,
            total_parameter_changes=total_changes,
            avg_simulation_duration=avg_duration_val,
            latest_simulation_time=latest_sim[0] if latest_sim else None
        )
        
    except Exception as e:
        logger.error(f"Failed to get stats: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")

# Helper function for background processing
async def process_single_frame(frame_data: dict, db: Session):
    """Process single frame data in background"""
    try:
        # This will be implemented in the batch processor
        pass
    except Exception as e:
        logger.error(f"Background frame processing failed: {str(e)}")
