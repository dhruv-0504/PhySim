from sqlalchemy import Column, Integer, Float, String, DateTime, Text, ForeignKey, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()

class SimulationRun(Base):
    __tablename__ = "simulation_runs"
    
    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String, unique=True, index=True)  # UUID for each simulation
    scenario_type = Column(String, index=True)  # ragdoll, fluid, bridge
    start_time = Column(DateTime, default=datetime.utcnow)
    end_time = Column(DateTime)
    duration_seconds = Column(Float)
    
    # User context
    user_session_id = Column(String, index=True)
    user_goal = Column(String)  # realistic, fast, stable, etc.
    
    # Physics parameters used
    gravity = Column(Float, default=-9.81)
    time_step = Column(Float, default=0.016)  # 60 FPS
    
    # Performance metrics
    avg_fps = Column(Float)
    total_frames = Column(Integer)
    ml_predictions_used = Column(Integer, default=0)
    ml_accuracy_score = Column(Float)
    
    # Relationships
    objects = relationship("SimulationObject", back_populates="simulation")
    frame_data = relationship("FrameData", back_populates="simulation")
    parameter_changes = relationship("ParameterChange", back_populates="simulation")

class SimulationObject(Base):
    __tablename__ = "simulation_objects"
    
    id = Column(Integer, primary_key=True, index=True)
    simulation_id = Column(Integer, ForeignKey("simulation_runs.id"))
    object_id = Column(String, index=True)  # ragdoll_head, ball_001, etc.
    object_type = Column(String)  # rigid_body, soft_body, fluid_particle
    
    # Initial properties
    initial_mass = Column(Float)
    initial_position_x = Column(Float)
    initial_position_y = Column(Float)
    initial_position_z = Column(Float)
    
    # Material properties
    density = Column(Float)
    restitution = Column(Float)  # bounciness
    friction = Column(Float)
    damping_linear = Column(Float)
    damping_angular = Column(Float)
    
    # Final state
    final_position_x = Column(Float)
    final_position_y = Column(Float)
    final_position_z = Column(Float)
    energy_initial = Column(Float)
    energy_final = Column(Float)
    
    # Relationships
    simulation = relationship("SimulationRun", back_populates="objects")
    frame_states = relationship("ObjectFrameState", back_populates="object")

class FrameData(Base):
    __tablename__ = "frame_data"
    
    id = Column(Integer, primary_key=True, index=True)
    simulation_id = Column(Integer, ForeignKey("simulation_runs.id"))
    frame_number = Column(Integer, index=True)
    timestamp = Column(Float)  # Relative to simulation start
    
    # Global physics state
    total_kinetic_energy = Column(Float)
    total_potential_energy = Column(Float)
    total_system_energy = Column(Float)
    
    # ML predictions for this frame
    ml_prediction_used = Column(Boolean, default=False)
    ml_confidence_score = Column(Float)
    prediction_accuracy = Column(Float)  # Measured after true physics
    
    # Relationships
    simulation = relationship("SimulationRun", back_populates="frame_data")
    object_states = relationship("ObjectFrameState", back_populates="frame")

class ObjectFrameState(Base):
    __tablename__ = "object_frame_states"
    
    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(Integer, ForeignKey("frame_data.id"))
    object_id = Column(Integer, ForeignKey("simulation_objects.id"))
    
    # Position and rotation
    position_x = Column(Float)
    position_y = Column(Float)
    position_z = Column(Float)
    rotation_x = Column(Float)
    rotation_y = Column(Float)
    rotation_z = Column(Float)
    rotation_w = Column(Float)
    
    # Velocities
    velocity_linear_x = Column(Float)
    velocity_linear_y = Column(Float)
    velocity_linear_z = Column(Float)
    velocity_angular_x = Column(Float)
    velocity_angular_y = Column(Float)
    velocity_angular_z = Column(Float)
    
    # Forces applied this frame
    force_applied_x = Column(Float)
    force_applied_y = Column(Float)
    force_applied_z = Column(Float)
    torque_applied_x = Column(Float)
    torque_applied_y = Column(Float)
    torque_applied_z = Column(Float)
    
    # Collision data
    is_colliding = Column(Boolean, default=False)
    collision_normal_x = Column(Float)
    collision_normal_y = Column(Float)
    collision_normal_z = Column(Float)
    collision_force_magnitude = Column(Float)
    
    # Relationships
    frame = relationship("FrameData", back_populates="object_states")
    object = relationship("SimulationObject", back_populates="frame_states")

class ParameterChange(Base):
    __tablename__ = "parameter_changes"
    
    id = Column(Integer, primary_key=True, index=True)
    simulation_id = Column(Integer, ForeignKey("simulation_runs.id"))
    timestamp = Column(DateTime, default=datetime.utcnow)
    
    # What parameter was changed
    parameter_name = Column(String)  # mass, damping, restitution, etc.
    object_affected = Column(String)  # Which object was modified
    
    # Change details
    old_value = Column(Float)
    new_value = Column(Float)
    change_reason = Column(String)  # user_manual, ml_suggestion, auto_optimization
    
    # Outcome tracking
    user_satisfaction = Column(Integer)  # 1-5 rating, if provided
    simulation_improved = Column(Boolean)  # Measured metrics
    
    # Relationships
    simulation = relationship("SimulationRun", back_populates="parameter_changes")

class UserFeedback(Base):
    __tablename__ = "user_feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    user_session_id = Column(String, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    
    # Feedback context
    simulation_run_id = Column(String, ForeignKey("simulation_runs.run_id"))
    feedback_type = Column(String)  # parameter_suggestion, prediction_quality, overall
    
    # Feedback content
    ml_suggestion_accepted = Column(Boolean)
    satisfaction_rating = Column(Integer)  # 1-5
    feedback_text = Column(Text)
    
    # ML model context
    model_version = Column(String)
    prediction_confidence = Column(Float)

