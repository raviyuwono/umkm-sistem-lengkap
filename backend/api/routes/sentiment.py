"""
Sentiment Analysis API Routes
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Optional
import pickle
from pathlib import Path
import logging
import torch

from models.absa_model import ABSATrainer
from utils.data_processor import DataProcessor
from config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Global trainer instance
trainer_instance = None

class TrainingRequest(BaseModel):
    model_name: str = settings.INDOBERT_MODEL
    num_epochs: int = settings.NUM_EPOCHS
    learning_rate: float = settings.LEARNING_RATE
    batch_size: int = settings.BATCH_SIZE
    use_augmentation: bool = False

class PredictionRequest(BaseModel):
    texts: List[str]
    model_name: Optional[str] = settings.INDOBERT_MODEL

class SinglePredictionRequest(BaseModel):
    text: str
    model_name: Optional[str] = settings.INDOBERT_MODEL

# Training status
training_status = {
    "is_training": False,
    "progress": 0,
    "message": "Not started"
}

@router.post("/train")
async def train_model(
    request: TrainingRequest,
    background_tasks: BackgroundTasks
):
    """
    Train ABSA model
    
    Model akan di-train di background untuk tidak block API
    """
    global trainer_instance, training_status
    
    if training_status["is_training"]:
        raise HTTPException(
            status_code=400,
            detail="Training already in progress"
        )
    
    # Check if processed data exists
    processed_dir = Path("./data/processed")
    
    if not (processed_dir / 'train_data.pkl').exists():
        raise HTTPException(
            status_code=400,
            detail="No processed data found. Please upload and preprocess dataset first."
        )
    
    # Load processed data
    try:
        with open(processed_dir / 'train_data.pkl', 'rb') as f:
            train_data = pickle.load(f)
        with open(processed_dir / 'val_data.pkl', 'rb') as f:
            val_data = pickle.load(f)
        
        logger.info("Processed data loaded successfully")
        
    except Exception as e:
        logger.error(f"Error loading processed data: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    
    # Initialize trainer
    trainer_instance = ABSATrainer(model_name=request.model_name)
    
    # Start training in background
    def train_background():
        global training_status
        
        try:
            training_status["is_training"] = True
            training_status["progress"] = 0
            training_status["message"] = "Training started"
            
            logger.info("Starting model training...")
            
            # Apply data augmentation if requested
            train_texts = train_data['texts']
            train_labels = train_data['labels']
            
            if request.use_augmentation:
                from utils.data_processor import DataAugmenter
                augmenter = DataAugmenter()
                train_texts, train_labels = augmenter.augment_dataset(
                    train_texts, train_labels
                )
            
            # Train model
            history = trainer_instance.train(
                train_texts=train_texts,
                train_labels=train_labels,
                val_texts=val_data['texts'],
                val_labels=val_data['labels'],
                num_epochs=request.num_epochs,
                learning_rate=request.learning_rate,
                batch_size=request.batch_size
            )
            
            # Save model
            model_dir = Path(settings.MODEL_PATH)
            model_dir.mkdir(parents=True, exist_ok=True)
            
            model_path = model_dir / f"absa_model_{request.model_name.split('/')[-1]}.pt"
            trainer_instance.save_model(str(model_path))
            
            training_status["is_training"] = False
            training_status["progress"] = 100
            training_status["message"] = "Training completed successfully"
            
            logger.info("Training completed and model saved")
            
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            training_status["is_training"] = False
            training_status["progress"] = 0
            training_status["message"] = f"Training failed: {str(e)}"
    
    background_tasks.add_task(train_background)
    
    return {
        "status": "success",
        "message": "Training started in background",
        "model_name": request.model_name,
        "training_config": {
            "num_epochs": request.num_epochs,
            "learning_rate": request.learning_rate,
            "batch_size": request.batch_size,
            "use_augmentation": request.use_augmentation
        }
    }

@router.get("/training-status")
async def get_training_status():
    """
    Get current training status
    """
    return {
        "status": "success",
        "training_status": training_status
    }

@router.post("/predict")
async def predict_sentiment(request: PredictionRequest):
    """
    Predict sentiment untuk multiple texts
    """
    global trainer_instance
    
    # Load model if not loaded
    if trainer_instance is None:
        model_path = Path(settings.MODEL_PATH) / f"absa_model_{request.model_name.split('/')[-1]}.pt"
        
        if not model_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Model not found. Please train the model first."
            )
        
        trainer_instance = ABSATrainer(model_name=request.model_name)
        trainer_instance.load_model(str(model_path))
        logger.info("Model loaded successfully")
    
    try:
        # Predict
        predictions = trainer_instance.predict(request.texts)
        
        # Format results
        results = []
        for i, text in enumerate(request.texts):
            result = {
                "text": text,
                "predictions": {}
            }
            
            for aspect in settings.ASPECTS:
                sentiment, confidence = predictions[aspect][i]
                result["predictions"][aspect] = {
                    "sentiment": sentiment,
                    "confidence": float(confidence)
                }
            
            results.append(result)
        
        return {
            "status": "success",
            "count": len(results),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict-single")
async def predict_single(request: SinglePredictionRequest):
    """
    Predict sentiment untuk single text
    """
    prediction_request = PredictionRequest(
        texts=[request.text],
        model_name=request.model_name
    )
    
    result = await predict_sentiment(prediction_request)
    
    return {
        "status": "success",
        "result": result["results"][0]
    }

@router.post("/evaluate")
async def evaluate_model(model_name: str = settings.INDOBERT_MODEL):
    """
    Evaluate model on test set
    """
    global trainer_instance
    
    # Check if test data exists
    processed_dir = Path("./data/processed")
    
    if not (processed_dir / 'test_data.pkl').exists():
        raise HTTPException(
            status_code=400,
            detail="No test data found"
        )
    
    # Load test data
    try:
        with open(processed_dir / 'test_data.pkl', 'rb') as f:
            test_data = pickle.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # Load model if not loaded
    if trainer_instance is None:
        model_path = Path(settings.MODEL_PATH) / f"absa_model_{model_name.split('/')[-1]}.pt"
        
        if not model_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Model not found. Please train the model first."
            )
        
        trainer_instance = ABSATrainer(model_name=model_name)
        trainer_instance.load_model(str(model_path))
    
    try:
        # Evaluate
        metrics = trainer_instance.evaluate(
            texts=test_data['texts'],
            labels=test_data['labels']
        )
        
        return {
            "status": "success",
            "model_name": model_name,
            "test_size": len(test_data['texts']),
            "metrics": metrics
        }
        
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/models")
async def list_models():
    """
    List all trained models
    """
    try:
        model_dir = Path(settings.MODEL_PATH)
        
        if not model_dir.exists():
            return {
                "status": "success",
                "count": 0,
                "models": []
            }
        
        models = []
        for model_path in model_dir.glob("*.pt"):
            model_stat = model_path.stat()
            
            # Try to load model info
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                model_info = {
                    "filename": model_path.name,
                    "size": model_stat.st_size,
                    "created": model_stat.st_mtime,
                    "model_name": checkpoint.get('model_name', 'unknown')
                }
                models.append(model_info)
            except:
                continue
        
        return {
            "status": "success",
            "count": len(models),
            "models": models
        }
        
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
