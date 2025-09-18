from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query
from sqlalchemy.orm import Session
from typing import List, Optional
import os
from pathlib import Path
import logging

from database.connection import get_db
from utils.data_extractor import get_ml_extractor
from utils.data_exporter import get_data_exporter
from utils.data_anonymizer import DataAnonymizer, anonymize_export_data
from schemas.simulation_schemas import APIResponse

router = APIRouter(prefix="/api/v1/export", tags=["export"])
logger = logging.getLogger("PhySimAI.export")

@router.post("/ml-training-data", response_model=APIResponse)
async def export_ml_training_data(
    data_type: str = Query(..., description="Type of ML data: parameter_optimizer, surrogate_sequences, user_feedback"),
    scenario_types: Optional[List[str]] = Query(None, description="Filter by scenario types"),
    anonymize: bool = Query(True, description="Anonymize exported data"),
    compress: bool = Query(False, description="Compress output file"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db)
):
    """Export ML training datasets"""
    
    try:
        extractor = get_ml_extractor(db)
        exporter = get_data_exporter()
        
        # Validate data_type
        valid_types = ["parameter_optimizer", "surrogate_sequences", "user_feedback"]
        if data_type not in valid_types:
            raise HTTPException(status_code=400, detail=f"Invalid data_type. Must be one of: {valid_types}")
        
        # Prepare export parameters
        export_params = {}
        if scenario_types:
            export_params["scenario_types"] = scenario_types
        
        # Add data_type specific parameters
        if data_type == "surrogate_sequences":
            export_params.update({
                "sequence_length": 10,
                "prediction_horizon": 3,
                "limit": 10000  # Reasonable limit for large datasets
            })
        elif data_type == "parameter_optimizer":
            export_params["limit"] = 5000
        
        # Export in background
        background_tasks.add_task(
            _export_ml_data_background,
            extractor, exporter, data_type, export_params, anonymize
        )
        
        logger.info(f"Started ML training data export: {data_type}")
        
        return APIResponse(
            success=True,
            message=f"ML training data export ({data_type}) started",
            data={"export_type": data_type, "anonymized": anonymize}
        )
        
    except Exception as e:
        logger.error(f"ML training data export failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")

@router.post("/simulation", response_model=APIResponse)
async def export_simulation(
    run_id: str = Query(..., description="Simulation run ID to export"),
    format: str = Query("json", description="Export format: json, csv"),
    include_frames: bool = Query(True, description="Include frame-by-frame data"),
    anonymize: bool = Query(True, description="Anonymize exported data"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db)
):
    """Export single simulation data"""
    
    try:
        extractor = get_ml_extractor(db)
        exporter = get_data_exporter()
        
        if format not in ["json", "csv"]:
            raise HTTPException(status_code=400, detail="Format must be 'json' or 'csv'")
        
        # Export in background
        background_tasks.add_task(
            _export_simulation_background,
            extractor, exporter, run_id, format, include_frames, anonymize
        )
        
        logger.info(f"Started simulation export: {run_id} ({format})")
        
        return APIResponse(
            success=True,
            message=f"Simulation export started for {run_id}",
            data={"run_id": run_id, "format": format, "anonymized": anonymize}
        )
        
    except Exception as e:
        logger.error(f"Simulation export failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")

@router.get("/statistics", response_model=APIResponse)
async def export_statistics(
    anonymize: bool = Query(True, description="Anonymize exported data"),
    db: Session = Depends(get_db)
):
    """Export system statistics and data quality report"""
    
    try:
        extractor = get_ml_extractor(db)
        exporter = get_data_exporter()
        
        # Get statistics
        stats = extractor.get_simulation_statistics()
        
        # Anonymize if requested
        if anonymize:
            anonymizer = DataAnonymizer()
            # Remove any potentially identifying information from stats
            if 'user_sessions' in stats:
                del stats['user_sessions']
        
        # Export statistics report
        filepath = exporter.export_statistics_report(extractor)
        
        logger.info("Statistics report exported")
        
        return APIResponse(
            success=True,
            message="Statistics report exported successfully",
            data={
                "filepath": filepath,
                "statistics": stats,
                "anonymized": anonymize
            }
        )
        
    except Exception as e:
        logger.error(f"Statistics export failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Statistics export failed: {str(e)}")

@router.get("/available-runs", response_model=APIResponse)
async def get_available_runs(
    scenario_type: Optional[str] = Query(None, description="Filter by scenario type"),
    min_frames: int = Query(100, description="Minimum frames required"),
    limit: int = Query(100, description="Maximum number of runs to return"),
    db: Session = Depends(get_db)
):
    """Get list of available simulation runs for export"""
    
    try:
        from database.models import SimulationRun
        
        query = db.query(SimulationRun).filter(
            SimulationRun.end_time.isnot(None),
            SimulationRun.total_frames >= min_frames
        )
        
        if scenario_type:
            query = query.filter(SimulationRun.scenario_type == scenario_type)
        
        runs = query.limit(limit).all()
        
        run_list = []
        for run in runs:
            run_list.append({
                "run_id": run.run_id,
                "scenario_type": run.scenario_type,
                "start_time": run.start_time.isoformat() if run.start_time else None,
                "duration_seconds": run.duration_seconds,
                "total_frames": run.total_frames,
                "user_goal": run.user_goal,
                "ml_predictions_used": run.ml_predictions_used
            })
        
        return APIResponse(
            success=True,
            message=f"Found {len(run_list)} available runs",
            data={"runs": run_list, "total_count": len(run_list)}
        )
        
    except Exception as e:
        logger.error(f"Failed to get available runs: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get runs: {str(e)}")

@router.delete("/cleanup")
async def cleanup_old_exports(
    days_old: int = Query(7, description="Delete export files older than N days"),
    db: Session = Depends(get_db)
):
    """Clean up old export files"""
    
    try:
        export_dir = Path("./exports")
        if not export_dir.exists():
            return APIResponse(success=True, message="No export directory found")
        
        from datetime import datetime, timedelta
        cutoff_date = datetime.now() - timedelta(days=days_old)
        
        deleted_files = []
        total_size_freed = 0
        
        for file_path in export_dir.iterdir():
            if file_path.is_file():
                file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                if file_time < cutoff_date:
                    file_size = file_path.stat().st_size
                    file_path.unlink()
                    deleted_files.append(str(file_path.name))
                    total_size_freed += file_size
        
        logger.info(f"Cleaned up {len(deleted_files)} old export files, freed {total_size_freed / 1024 / 1024:.2f} MB")
        
        return APIResponse(
            success=True,
            message=f"Cleaned up {len(deleted_files)} old export files",
            data={
                "deleted_files": deleted_files,
                "size_freed_mb": round(total_size_freed / 1024 / 1024, 2)
            }
        )
        
    except Exception as e:
        logger.error(f"Cleanup failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Cleanup failed: {str(e)}")

# Background task functions
async def _export_ml_data_background(
    extractor, exporter, data_type: str, params: dict, anonymize: bool
):
    """Background task for ML data export"""
    try:
        filepath = exporter.export_ml_training_data(extractor, data_type, **params)
        
        if anonymize and data_type in ["parameter_optimizer", "user_feedback"]:
            # Re-process file for anonymization
            import pandas as pd
            df = pd.read_csv(filepath)
            anonymizer = DataAnonymizer()
            df_anon = anonymizer.anonymize_dataframe(df)
            df_anon.to_csv(filepath, index=False)
        
        logger.info(f"Background ML data export completed: {filepath}")
        
    except Exception as e:
        logger.error(f"Background ML data export failed: {str(e)}")

async def _export_simulation_background(
    extractor, exporter, run_id: str, format: str, include_frames: bool, anonymize: bool
):
    """Background task for simulation export"""
    try:
        if format == "json":
            filepath = exporter.export_simulation_json(
                extractor, run_id, include_frames
            )
            
            if anonymize:
                # Re-process file for anonymization
                import json
                with open(filepath, 'r') as f:
                    data = json.load(f)
                
                anon_data = anonymize_export_data(data)
                
                with open(filepath, 'w') as f:
                    json.dump(anon_data, f, indent=2)
        
        elif format == "csv":
            filepath = exporter.export_simulation_csv(extractor, [run_id])
        
        logger.info(f"Background simulation export completed: {filepath}")
        
    except Exception as e:
        logger.error(f"Background simulation export failed: {str(e)}")
