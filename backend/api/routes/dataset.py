"""
Dataset API Routes
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from typing import Dict, Optional
import os
import shutil
from pathlib import Path
import logging

from utils.data_processor import DataProcessor
from config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Initialize data processor
data_processor = DataProcessor()

# Storage path
UPLOAD_DIR = Path("./data/raw")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@router.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    apply_stemming: bool = False
):
    """
    Upload dan auto-load CSV dataset
    
    Flow:
    1. Validasi file
    2. Save file
    3. Auto-load dan preprocessing
    4. Return statistics
    """
    try:
        # Validasi file extension
        if not file.filename.endswith('.csv'):
            raise HTTPException(
                status_code=400,
                detail="Only CSV files are allowed"
            )
        
        # Validasi file size
        file_content = await file.read()
        file_size = len(file_content)
        
        if file_size > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File size exceeds maximum allowed size ({settings.MAX_UPLOAD_SIZE} bytes)"
            )
        
        # Save file
        file_path = UPLOAD_DIR / file.filename
        with open(file_path, 'wb') as f:
            f.write(file_content)
        
        logger.info(f"File uploaded: {file_path}")
        
        # Auto-load dataset
        df = data_processor.auto_load_csv(str(file_path))
        
        # Get statistics
        stats = data_processor.get_statistics(df)
        
        # Prepare dataset
        train_data, val_data, test_data = data_processor.prepare_dataset(
            df, 
            apply_stemming=apply_stemming
        )
        
        # Save processed data
        processed_dir = Path("./data/processed")
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        import pickle
        with open(processed_dir / 'train_data.pkl', 'wb') as f:
            pickle.dump(train_data, f)
        with open(processed_dir / 'val_data.pkl', 'wb') as f:
            pickle.dump(val_data, f)
        with open(processed_dir / 'test_data.pkl', 'wb') as f:
            pickle.dump(test_data, f)
        
        logger.info("Dataset prepared and saved")
        
        return {
            "status": "success",
            "message": "Dataset uploaded and processed successfully",
            "filename": file.filename,
            "file_size": file_size,
            "statistics": stats,
            "dataset_split": {
                "train": len(train_data['texts']),
                "validation": len(val_data['texts']),
                "test": len(test_data['texts'])
            }
        }
        
    except Exception as e:
        logger.error(f"Error processing dataset: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/list")
async def list_datasets():
    """
    List all uploaded datasets
    """
    try:
        datasets = []
        
        for file_path in UPLOAD_DIR.glob("*.csv"):
            file_stat = os.stat(file_path)
            datasets.append({
                "filename": file_path.name,
                "size": file_stat.st_size,
                "upload_time": file_stat.st_mtime
            })
        
        return {
            "status": "success",
            "count": len(datasets),
            "datasets": datasets
        }
        
    except Exception as e:
        logger.error(f"Error listing datasets: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/statistics/{filename}")
async def get_dataset_statistics(filename: str):
    """
    Get statistics dari specific dataset
    """
    try:
        file_path = UPLOAD_DIR / filename
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        # Load and get statistics
        df = data_processor.auto_load_csv(str(file_path))
        stats = data_processor.get_statistics(df)
        
        return {
            "status": "success",
            "filename": filename,
            "statistics": stats
        }
        
    except Exception as e:
        logger.error(f"Error getting statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/delete/{filename}")
async def delete_dataset(filename: str):
    """
    Delete dataset
    """
    try:
        file_path = UPLOAD_DIR / filename
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        os.remove(file_path)
        logger.info(f"Dataset deleted: {filename}")
        
        return {
            "status": "success",
            "message": f"Dataset {filename} deleted successfully"
        }
        
    except Exception as e:
        logger.error(f"Error deleting dataset: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/preprocess/{filename}")
async def preprocess_dataset(
    filename: str,
    apply_stemming: bool = False,
    test_size: float = 0.2,
    val_size: float = 0.1
):
    """
    Preprocess existing dataset
    """
    try:
        file_path = UPLOAD_DIR / filename
        
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        # Load dataset
        df = data_processor.auto_load_csv(str(file_path))
        
        # Prepare dataset
        train_data, val_data, test_data = data_processor.prepare_dataset(
            df,
            apply_stemming=apply_stemming,
            test_size=test_size,
            val_size=val_size
        )
        
        # Save processed data
        processed_dir = Path("./data/processed")
        processed_dir.mkdir(parents=True, exist_ok=True)
        
        import pickle
        with open(processed_dir / 'train_data.pkl', 'wb') as f:
            pickle.dump(train_data, f)
        with open(processed_dir / 'val_data.pkl', 'wb') as f:
            pickle.dump(val_data, f)
        with open(processed_dir / 'test_data.pkl', 'wb') as f:
            pickle.dump(test_data, f)
        
        return {
            "status": "success",
            "message": "Dataset preprocessed successfully",
            "dataset_split": {
                "train": len(train_data['texts']),
                "validation": len(val_data['texts']),
                "test": len(test_data['texts'])
            }
        }
        
    except Exception as e:
        logger.error(f"Error preprocessing dataset: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
