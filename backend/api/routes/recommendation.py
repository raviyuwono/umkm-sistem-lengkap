"""
Recommendation API Routes
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import logging

from models.recommendation import HybridRecommender
from config.settings import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Global recommender instance
recommender = None

class RecommendationRequest(BaseModel):
    query_text: str
    user_id: Optional[int] = None
    top_k: int = settings.TOP_K_RECOMMENDATIONS

class FeedbackRequest(BaseModel):
    recommendation_id: int
    content_id: int
    feedback: str  # 'helpful', 'not_helpful', 'implemented'
    
@router.post("/generate")
async def generate_recommendations(request: RecommendationRequest):
    """
    Generate content recommendations
    """
    global recommender
    
    if recommender is None:
        # Initialize recommender (in real app, load from saved state)
        recommender = HybridRecommender()
        # For now, return error
        raise HTTPException(
            status_code=400,
            detail="Recommendation system not initialized. Please train the model first."
        )
    
    try:
        # Generate recommendations
        recommendations = recommender.hybrid_recommend(
            query_text=request.query_text,
            user_id=request.user_id,
            top_k=request.top_k
        )
        
        # Add explanations
        for rec in recommendations:
            rec['explanation'] = recommender.explain_recommendation(rec)
        
        return {
            "status": "success",
            "count": len(recommendations),
            "recommendations": recommendations
        }
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """
    Submit feedback untuk recommendation (untuk improve sistem)
    """
    # Store feedback untuk future model improvement
    # Implementasi bisa menggunakan database
    
    return {
        "status": "success",
        "message": "Feedback received"
    }
