from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum

class ObjectType(str, Enum):
    RIGID_BODY = "rigid_body"
    SOFT_BODY = "soft_body"
    FLUID_PARTICLE = "fluid_particle"
    RAGDOLL_PART = "ragdoll_part"

class ScenarioType(str, Enum):
    RAGDOLL = "ragdoll"
    FLUID = "fluid"
    BRIDGE = "bridge"
    CUSTOM = "custom"

class Vector3(BaseModel):
    x: float = Field(..., ge=-1000000, le=1000000)
    y: float = Field(..., ge=-1000000, le=1000000)
    z: float = Field(..., ge=-1000000, le=1000000)

class Quaternion(BaseModel):
    x: float = Field(..., ge=-1.0, le=1.0)
    y: float = Field(..., ge=-1.0, le=1.0)
    z: float = Field(..., ge=-1.0, le=1.0)
    w: float = Field(..., ge=-1.0, le=1.0)

class ObjectProperties(BaseModel):
    object_id: str = Field(..., min_length=1, max_length=100)
    object_type: ObjectType
    mass: float = Field(..., gt=0, le=10000)
    density: float = Field(..., gt=0, le=100000)
    restitution: float = Field(..., ge=0, le=2.0)
    friction: float = Field(..., ge=0, le=10.0)
    damping_linear: float = Field(..., ge=0, le=1.0)
    damping_angular: float = Field(..., ge=0, le=1.0)
    
    initial_position: Vector3
    initial_velocity: Optional[Vector3] = Vector3(x=0, y=0, z=0)

class ObjectFrameState(BaseModel):
    object_id: str
    position: Vector3
    rotation: Quaternion
    velocity_linear: Vector3
    velocity_angular: Vector3
    force_applied: Vector3
    torque_applied: Vector3
    
    # Collision data
    is_colliding: bool = False
    collision_normal: Optional[Vector3] = None
    collision_force_magnitude: Optional[float] = Field(None, ge=0)
    
    @validator('collision_normal')
    def validate_collision_normal(cls, v, values):
        if values.get('is_colliding', False) and v is None:
            raise ValueError('collision_normal required when is_colliding is True')
        return v

class FrameData(BaseModel):
    frame_number: int = Field(..., ge=0)
    timestamp: float = Field(..., ge=0)
    
    # Global physics state
    total_kinetic_energy: float = Field(..., ge=0)
    total_potential_energy: float
    total_system_energy: float
    
    # ML prediction info
    ml_prediction_used: bool = False
    ml_confidence_score: Optional[float] = Field(None, ge=0, le=1.0)
    prediction_accuracy: Optional[float] = Field(None, ge=0, le=1.0)
    
    # Object states for this frame
    object_states: List[ObjectFrameState]
    
    @validator('object_states')
    def validate_object_states(cls, v):
        if len(v) == 0:
            raise ValueError('At least one object state required per frame')
        return v

class SimulationStart(BaseModel):
    run_id: str = Field(..., min_length=1, max_length=100)
    scenario_type: ScenarioType
    user_session_id: str = Field(..., min_length=1, max_length=100)
    user_goal: Optional[str] = Field(None, max_length=200)
    
    # Physics settings
    gravity: float = Field(default=-9.81, ge=-50, le=50)
    time_step: float = Field(default=0.016, gt=0, le=1.0)
    
    # Objects in simulation
    objects: List[ObjectProperties]
    
    @validator('objects')
    def validate_objects(cls, v):
        if len(v) == 0:
            raise ValueError('At least one object required for simulation')
        
        # Check for duplicate object IDs
        object_ids = [obj.object_id for obj in v]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError('Duplicate object IDs not allowed')
        return v

class SimulationEnd(BaseModel):
    run_id: str
    end_time: datetime
    duration_seconds: float = Field(..., gt=0)
    avg_fps: float = Field(..., gt=0, le=300)
    total_frames: int = Field(..., ge=0)
    ml_predictions_used: int = Field(default=0, ge=0)
    ml_accuracy_score: Optional[float] = Field(None, ge=0, le=1.0)

class ParameterChange(BaseModel):
    run_id: str
    parameter_name: str = Field(..., min_length=1, max_length=50)
    object_affected: str = Field(..., min_length=1, max_length=100)
    old_value: float
    new_value: float
    change_reason: str = Field(..., max_length=100)  # user_manual, ml_suggestion, auto_optimization
    user_satisfaction: Optional[int] = Field(None, ge=1, le=5)
    simulation_improved: Optional[bool] = None

class UserFeedback(BaseModel):
    model_config = {"protected_namespaces": ()}

    user_session_id: str
    simulation_run_id: str
    feedback_type: str = Field(..., max_length=50)
    ml_suggestion_accepted: Optional[bool] = None
    satisfaction_rating: Optional[int] = Field(None, ge=1, le=5)
    feedback_text: Optional[str] = Field(None, max_length=1000)
    model_version: Optional[str] = Field(None, max_length=50)
    prediction_confidence: Optional[float] = Field(None, ge=0, le=1.0)

# Batch processing schemas
class FrameDataBatch(BaseModel):
    run_id: str
    frames: List[FrameData]
    
    @validator('frames')
    def validate_frames(cls, v):
        if len(v) == 0:
            raise ValueError('At least one frame required in batch')
        if len(v) > 100:  # Limit batch size
            raise ValueError('Maximum 100 frames per batch')
        return v

# Response schemas
class APIResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    errors: Optional[List[str]] = None

class LoggingStats(BaseModel):
    total_simulations: int
    total_frames_logged: int
    total_parameter_changes: int
    avg_simulation_duration: float
    latest_simulation_time: Optional[datetime]
