from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
import time

from api.endpoints import logging as logging_endpoints
from api.endpoints import export as export_endpoints  # Add this import
from database.connection import init_database
from utils.logger import setup_logging

# Setup logging
setup_logging()
logger = logging.getLogger("PhySimAI.api")

# Create FastAPI app
app = FastAPI(
    title="PhySimAI Backend API",
    description="ML-powered physics simulation data logging and processing",
    version="0.1.0"
)

# CORS middleware for Godot integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request timing middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    
    # Log slow requests
    if process_time > 1.0:  # Log requests taking more than 1 second
        logger.warning(f"Slow request: {request.method} {request.url} took {process_time:.2f}s")
    
    return response

# Error handling
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception on {request.method} {request.url}: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"success": False, "message": "Internal server error", "error": str(exc)}
    )

# Include routers
app.include_router(logging_endpoints.router)
app.include_router(export_endpoints.router)  # Add export router

# Health check
@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "PhySimAI Backend"}

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "PhySimAI Backend API",
        "version": "0.1.0",
        "documentation": "/docs",
        "endpoints": {
            "logging": "/api/v1/logging",
            "export": "/api/v1/export"
        }
    }

# Startup event
@app.on_event("startup")
async def startup_event():
    logger.info("Starting PhySimAI Backend API...")
    init_database()
    
    # Create export directory
    import os
    os.makedirs("./exports", exist_ok=True)
    
    logger.info("PhySimAI Backend API started successfully")

# Shutdown event  
@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down PhySimAI Backend API...")
