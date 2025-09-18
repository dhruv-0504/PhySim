import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from database.models import Base, SimulationRun, SimulationObject
from database.connection import get_db

# Test database
TEST_DATABASE_URL = "sqlite:///./test.db"
engine = create_engine(TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def test_create_simulation_run():
    Base.metadata.create_all(bind=engine)
    db = TestSessionLocal()
    
    # Create test simulation
    simulation = SimulationRun(
        run_id="test-001",
        scenario_type="ragdoll",
        user_session_id="user-123",
        gravity=-9.81
    )
    
    db.add(simulation)
    db.commit()
    
    # Verify creation
    retrieved = db.query(SimulationRun).filter(SimulationRun.run_id == "test-001").first()
    assert retrieved is not None
    assert retrieved.scenario_type == "ragdoll"
    
    db.close()
