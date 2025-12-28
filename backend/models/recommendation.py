"""
Hybrid Recommendation System
Kombinasi Content-Based, Collaborative, dan Sentiment-Driven Filtering
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import logging

from config.settings import settings

logger = logging.getLogger(__name__)

class HybridRecommender:
    """
    Hybrid Recommendation System untuk konten media sosial UMKM
    
    Combines:
    1. Content-Based Filtering: TF-IDF + BERT embeddings
    2. Collaborative Filtering: User similarity + Matrix Factorization
    3. Sentiment-Driven Filtering: ABSA results
    """
    
    def __init__(
        self,
        content_weight: float = settings.CONTENT_WEIGHT,
        collaborative_weight: float = settings.COLLABORATIVE_WEIGHT,
        sentiment_weight: float = settings.SENTIMENT_WEIGHT
    ):
        self.content_weight = content_weight
        self.collaborative_weight = collaborative_weight
        self.sentiment_weight = sentiment_weight
        
        # Initialize components
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2
        )
        
        self.content_vectors = None
        self.user_item_matrix = None
        self.svd_model = None
        
        logger.info("HybridRecommender initialized")
    
    def fit_content_based(
        self,
        contents: List[Dict]
    ):
        """
        Fit content-based filtering model
        
        Args:
            contents: List of content dictionaries with 'text', 'hashtags', etc.
        """
        logger.info("Fitting content-based model...")
        
        # Extract text from contents
        texts = [content.get('text', '') for content in contents]
        
        # Fit TF-IDF
        self.content_vectors = self.tfidf_vectorizer.fit_transform(texts)
        
        logger.info(f"Content-based model fitted with {len(contents)} contents")
    
    def content_based_recommend(
        self,
        query_text: str,
        top_k: int = settings.TOP_K_RECOMMENDATIONS
    ) -> List[Tuple[int, float]]:
        """
        Get content-based recommendations
        
        Args:
            query_text: Query text (e.g., user's past successful content)
            top_k: Number of recommendations
            
        Returns:
            List of (content_id, score) tuples
        """
        if self.content_vectors is None:
            raise ValueError("Content-based model not fitted yet")
        
        # Vectorize query
        query_vector = self.tfidf_vectorizer.transform([query_text])
        
        # Calculate similarity
        similarities = cosine_similarity(query_vector, self.content_vectors).flatten()
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        top_scores = similarities[top_indices]
        
        return list(zip(top_indices.tolist(), top_scores.tolist()))
    
    def fit_collaborative(
        self,
        user_item_matrix: np.ndarray,
        n_components: int = 50
    ):
        """
        Fit collaborative filtering model using SVD
        
        Args:
            user_item_matrix: Matrix of shape (n_users, n_items)
            n_components: Number of latent factors
        """
        logger.info("Fitting collaborative filtering model...")
        
        self.user_item_matrix = user_item_matrix
        
        # Apply SVD for matrix factorization
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        self.user_factors = self.svd_model.fit_transform(user_item_matrix)
        self.item_factors = self.svd_model.components_.T
        
        logger.info(f"Collaborative model fitted with {n_components} factors")
    
    def collaborative_recommend(
        self,
        user_id: int,
        top_k: int = settings.TOP_K_RECOMMENDATIONS,
        exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Get collaborative recommendations
        
        Args:
            user_id: User ID
            top_k: Number of recommendations
            exclude_seen: Whether to exclude items user has seen
            
        Returns:
            List of (content_id, score) tuples
        """
        if self.svd_model is None:
            raise ValueError("Collaborative model not fitted yet")
        
        # Get user's latent factors
        user_vector = self.user_factors[user_id]
        
        # Predict scores for all items
        scores = np.dot(user_vector, self.item_factors.T)
        
        # Exclude items user has already seen
        if exclude_seen:
            seen_items = np.where(self.user_item_matrix[user_id] > 0)[0]
            scores[seen_items] = -np.inf
        
        # Get top-k
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_scores = scores[top_indices]
        
        return list(zip(top_indices.tolist(), top_scores.tolist()))
    
    def sentiment_driven_score(
        self,
        sentiment_results: Dict[str, Dict[str, float]]
    ) -> float:
        """
        Calculate sentiment-driven score
        
        Args:
            sentiment_results: Dictionary of ABSA results
                {
                    'food_quality': {'positive': 0.8, 'neutral': 0.1, 'negative': 0.1},
                    'service': {...},
                    'price': {...}
                }
                
        Returns:
            Aggregated sentiment score (0-1)
        """
        # Weight for each aspect (can be customized)
        aspect_weights = {
            'food_quality': 0.5,
            'service': 0.3,
            'price': 0.2
        }
        
        total_score = 0.0
        
        for aspect, weight in aspect_weights.items():
            if aspect in sentiment_results:
                # Calculate sentiment score: positive - negative
                aspect_score = (
                    sentiment_results[aspect].get('positive', 0) - 
                    sentiment_results[aspect].get('negative', 0)
                )
                # Normalize to 0-1
                aspect_score = (aspect_score + 1) / 2
                
                total_score += weight * aspect_score
        
        return total_score
    
    def hybrid_recommend(
        self,
        query_text: str,
        user_id: Optional[int] = None,
        sentiment_data: Optional[List[Dict]] = None,
        top_k: int = settings.TOP_K_RECOMMENDATIONS
    ) -> List[Dict]:
        """
        Get hybrid recommendations
        
        Args:
            query_text: Query text for content-based
            user_id: User ID for collaborative (optional)
            sentiment_data: List of sentiment results per content (optional)
            top_k: Number of recommendations
            
        Returns:
            List of recommendation dictionaries
        """
        logger.info("Generating hybrid recommendations...")
        
        # Initialize scores
        n_items = self.content_vectors.shape[0] if self.content_vectors is not None else 0
        
        if n_items == 0:
            raise ValueError("No content data available")
        
        final_scores = np.zeros(n_items)
        
        # 1. Content-based scores
        if self.content_vectors is not None:
            content_recs = self.content_based_recommend(query_text, top_k=n_items)
            content_scores = np.zeros(n_items)
            
            for idx, score in content_recs:
                content_scores[idx] = score
            
            # Normalize
            if content_scores.max() > 0:
                content_scores = content_scores / content_scores.max()
            
            final_scores += self.content_weight * content_scores
        
        # 2. Collaborative scores (if user_id provided)
        if user_id is not None and self.svd_model is not None:
            collab_recs = self.collaborative_recommend(user_id, top_k=n_items, exclude_seen=False)
            collab_scores = np.zeros(n_items)
            
            for idx, score in collab_recs:
                collab_scores[idx] = score
            
            # Normalize
            if collab_scores.max() > 0:
                collab_scores = collab_scores / collab_scores.max()
            
            final_scores += self.collaborative_weight * collab_scores
        
        # 3. Sentiment-driven scores (if sentiment_data provided)
        if sentiment_data is not None:
            sentiment_scores = np.array([
                self.sentiment_driven_score(data.get('sentiment', {}))
                for data in sentiment_data
            ])
            
            # Normalize
            if sentiment_scores.max() > 0:
                sentiment_scores = sentiment_scores / sentiment_scores.max()
            
            final_scores += self.sentiment_weight * sentiment_scores
        
        # Get top-k recommendations
        top_indices = np.argsort(final_scores)[::-1][:top_k]
        
        # Format results
        recommendations = []
        for rank, idx in enumerate(top_indices):
            recommendations.append({
                'rank': rank + 1,
                'content_id': int(idx),
                'score': float(final_scores[idx]),
                'content_score': float(content_scores[idx]) if self.content_vectors is not None else 0.0,
                'collaborative_score': float(collab_scores[idx]) if user_id is not None else 0.0,
                'sentiment_score': float(sentiment_scores[idx]) if sentiment_data is not None else 0.0
            })
        
        logger.info(f"Generated {len(recommendations)} hybrid recommendations")
        
        return recommendations
    
    def explain_recommendation(self, recommendation: Dict) -> str:
        """
        Generate explanation for a recommendation
        
        Args:
            recommendation: Recommendation dictionary
            
        Returns:
            Human-readable explanation
        """
        explanations = []
        
        if recommendation['content_score'] > 0.5:
            explanations.append(
                f"Konten ini memiliki kesamaan tinggi ({recommendation['content_score']:.2f}) "
                f"dengan konten sukses Anda sebelumnya"
            )
        
        if recommendation['collaborative_score'] > 0.5:
            explanations.append(
                f"UMKM serupa dengan Anda ({recommendation['collaborative_score']:.2f}) "
                f"mendapat engagement tinggi dengan konten ini"
            )
        
        if recommendation['sentiment_score'] > 0.7:
            explanations.append(
                f"Konten ini mendapat respon sentimen sangat positif ({recommendation['sentiment_score']:.2f}) "
                f"dari audiens"
            )
        elif recommendation['sentiment_score'] > 0.5:
            explanations.append(
                f"Konten ini mendapat respon sentimen positif dari audiens"
            )
        
        if not explanations:
            explanations.append("Rekomendasi berdasarkan kombinasi berbagai faktor")
        
        return " | ".join(explanations)


class ContentGenerator:
    """
    Generate content recommendations (themes, captions, hashtags, posting time)
    """
    
    def __init__(self):
        self.popular_hashtags = {
            'food_quality': [
                '#kulinernusantara', '#makanenak', '#foodporn', '#kuliner', '#foodie'
            ],
            'service': [
                '#pelayananramah', '#serviceexcellent', '#fasservice'
            ],
            'price': [
                '#murahmeriah', '#hargamahasiswa', '#affordable', '#worthit'
            ]
        }
    
    def generate_caption_suggestions(
        self,
        sentiment_analysis: Dict[str, Tuple[str, float]],
        content_theme: str = 'product'
    ) -> List[str]:
        """
        Generate caption suggestions based on sentiment
        
        Args:
            sentiment_analysis: ABSA results
            content_theme: Theme of content (product, promo, behind_the_scenes, etc.)
            
        Returns:
            List of caption suggestions
        """
        suggestions = []
        
        # Analyze dominant positive aspects
        positive_aspects = [
            aspect for aspect, (sentiment, conf) in sentiment_analysis.items()
            if sentiment == 'positive' and conf > 0.7
        ]
        
        if 'food_quality' in positive_aspects:
            suggestions.append(
                "Rasakan kelezatan yang bikin nagih! 😋 Kualitas rasa yang selalu konsisten. "
                "Yuk cobain sekarang!"
            )
        
        if 'service' in positive_aspects:
            suggestions.append(
                "Pelayanan ramah dan cepat untuk kenyamanan Anda ❤️ "
                "Kami siap melayani dengan sepenuh hati!"
            )
        
        if 'price' in positive_aspects:
            suggestions.append(
                "Harga terjangkau dengan kualitas bintang lima! ⭐ "
                "Cocok untuk kantong mahasiswa dan keluarga."
            )
        
        # Default suggestion
        if not suggestions:
            suggestions.append(
                "Nikmati pengalaman kuliner terbaik bersama kami! 🍽️ "
                "Pastikan Anda tidak melewatkannya!"
            )
        
        return suggestions
    
    def generate_hashtag_recommendations(
        self,
        sentiment_analysis: Dict[str, Tuple[str, float]],
        location: Optional[str] = None
    ) -> List[str]:
        """
        Generate hashtag recommendations
        
        Args:
            sentiment_analysis: ABSA results
            location: Location of UMKM
            
        Returns:
            List of recommended hashtags
        """
        hashtags = ['#umkm', '#umkmindonesia']
        
        # Add aspect-specific hashtags
        for aspect, (sentiment, conf) in sentiment_analysis.items():
            if sentiment == 'positive' and conf > 0.6:
                hashtags.extend(self.popular_hashtags.get(aspect, []))
        
        # Add location-based hashtags
        if location:
            hashtags.append(f'#kuliner{location.lower()}')
            hashtags.append(f'#makanan{location.lower()}')
        
        # Remove duplicates and limit
        hashtags = list(dict.fromkeys(hashtags))[:10]
        
        return hashtags
    
    def suggest_posting_time(
        self,
        historical_engagement: Optional[Dict[int, float]] = None
    ) -> List[Dict]:
        """
        Suggest optimal posting times
        
        Args:
            historical_engagement: Dictionary of {hour: engagement_rate}
            
        Returns:
            List of suggested posting times with rationale
        """
        # Default optimal times if no historical data
        default_times = [
            {
                'time': '07:00-09:00',
                'day': 'Weekdays',
                'reason': 'Waktu sarapan, audiens aktif mencari rekomendasi makanan'
            },
            {
                'time': '11:30-13:30',
                'day': 'All days',
                'reason': 'Waktu makan siang, peak time untuk food content'
            },
            {
                'time': '18:00-20:00',
                'day': 'All days',
                'reason': 'Waktu makan malam, audiens mencari inspirasi dinner'
            }
        ]
        
        if historical_engagement is None:
            return default_times
        
        # Analyze historical data
        top_hours = sorted(
            historical_engagement.items(),
            key=lambda x: x[1],
            reverse=True
        )[:3]
        
        suggestions = []
        for hour, engagement in top_hours:
            suggestions.append({
                'time': f'{hour:02d}:00-{hour+1:02d}:00',
                'engagement_rate': f'{engagement:.2%}',
                'reason': f'Berdasarkan data historis, jam ini memiliki engagement {engagement:.2%}'
            })
        
        return suggestions
