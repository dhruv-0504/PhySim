import requests
import json
from datetime import datetime

# Test data
base_url = "http://localhost:8000"

# 1. Test simulation start
simulation_data = {
    "run_id": "test-ragdoll-001",
    "scenario_type": "ragdoll",
    "user_session_id": "user-123",
    "user_goal": "realistic fall",
    "gravity": -9.81,
    "time_step": 0.016,
    "objects": [
        {
            "object_id": "ragdoll_head",
            "object_type": "ragdoll_part",
            "mass": 4.5,
            "density": 1000,
            "restitution": 0.3,
            "friction": 0.7,
            "damping_linear": 0.1,
            "damping_angular": 0.1,
            "initial_position": {"x": 0, "y": 5, "z": 0},
            "initial_velocity": {"x": 0, "y": 0, "z": 0}
        }
    ]
}

# Test frame data
frame_data = {
    "frame_number": 1,
    "timestamp": 0.016,
    "total_kinetic_energy": 100.0,
    "total_potential_energy": 450.0,
    "total_system_energy": 550.0,
    "ml_prediction_used": False,
    "object_states": [
        {
            "object_id": "ragdoll_head",
            "position": {"x": 0, "y": 4.8, "z": 0},
            "rotation": {"x": 0, "y": 0, "z": 0, "w": 1},
            "velocity_linear": {"x": 0, "y": -1.96, "z": 0},
            "velocity_angular": {"x": 0, "y": 0, "z": 0},
            "force_applied": {"x": 0, "y": -44.145, "z": 0},
            "torque_applied": {"x": 0, "y": 0, "z": 0},
            "is_colliding": False
        }
    ]
}

def test_logging_pipeline():
    # Start simulation
    print("Testing simulation start...")
    response = requests.post(f"{base_url}/api/v1/logging/simulation/start", json=simulation_data)
    print(f"Start simulation: {response.status_code}, {response.json()}")
    
    # Log frame
    print("Testing frame logging...")
    response = requests.post(f"{base_url}/api/v1/logging/frame", json=frame_data)
    print(f"Log frame: {response.status_code}, {response.json()}")
    
    # Get stats
    print("Testing stats...")
    response = requests.get(f"{base_url}/api/v1/logging/stats")
    print(f"Stats: {response.status_code}, {response.json()}")

if __name__ == "__main__":
    test_logging_pipeline()
