"""
Main FastAPI Application
Sistem Rekomendasi Konten Media Sosial UMKM
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Dict, List
import logging

from api.routes import dataset, sentiment, recommendation, content
from config.settings import settings
from utils.logger import setup_logger

# Setup logging
logger = setup_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="UMKM Social Media Recommendation System",
    description="Sistem Rekomendasi Konten Media Sosial UMKM berdasarkan ABSA",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(dataset.router, prefix="/api/dataset", tags=["Dataset"])
app.include_router(sentiment.router, prefix="/api/sentiment", tags=["Sentiment Analysis"])
app.include_router(recommendation.router, prefix="/api/recommendation", tags=["Recommendation"])
app.include_router(content.router, prefix="/api/content", tags=["Content Generation"])

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    logger.info("Starting UMKM Recommendation System...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    
    # Initialize database connections
    # Initialize ML models
    # Setup cache
    
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down UMKM Recommendation System...")

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "UMKM Social Media Recommendation System API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": True,  # Check if models are loaded
        "database": "connected"  # Check database connection
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
