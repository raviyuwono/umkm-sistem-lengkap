"""
Content Generation API Routes
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import logging

from models.recommendation import ContentGenerator
from config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Initialize content generator
content_generator = ContentGenerator()

class ContentGenerationRequest(BaseModel):
    sentiment_analysis: Dict[str, tuple]  # aspect -> (sentiment, confidence)
    content_theme: str = 'product'
    location: Optional[str] = None

@router.post("/generate-caption")
async def generate_caption(request: ContentGenerationRequest):
    """
    Generate caption suggestions
    """
    try:
        suggestions = content_generator.generate_caption_suggestions(
            sentiment_analysis=request.sentiment_analysis,
            content_theme=request.content_theme
        )
        
        return {
            "status": "success",
            "count": len(suggestions),
            "captions": suggestions
        }
        
    except Exception as e:
        logger.error(f"Error generating captions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/generate-hashtags")
async def generate_hashtags(request: ContentGenerationRequest):
    """
    Generate hashtag recommendations
    """
    try:
        hashtags = content_generator.generate_hashtag_recommendations(
            sentiment_analysis=request.sentiment_analysis,
            location=request.location
        )
        
        return {
            "status": "success",
            "count": len(hashtags),
            "hashtags": hashtags
        }
        
    except Exception as e:
        logger.error(f"Error generating hashtags: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/posting-times")
async def suggest_posting_times():
    """
    Get optimal posting time suggestions
    """
    try:
        suggestions = content_generator.suggest_posting_time()
        
        return {
            "status": "success",
            "count": len(suggestions),
            "suggestions": suggestions
        }
        
    except Exception as e:
        logger.error(f"Error suggesting posting times: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/generate-complete")
async def generate_complete_content(request: ContentGenerationRequest):
    """
    Generate complete content package (caption + hashtags + posting time)
    """
    try:
        captions = content_generator.generate_caption_suggestions(
            sentiment_analysis=request.sentiment_analysis,
            content_theme=request.content_theme
        )
        
        hashtags = content_generator.generate_hashtag_recommendations(
            sentiment_analysis=request.sentiment_analysis,
            location=request.location
        )
        
        posting_times = content_generator.suggest_posting_time()
        
        return {
            "status": "success",
            "content_package": {
                "captions": captions,
                "hashtags": hashtags,
                "posting_times": posting_times
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating complete content: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
