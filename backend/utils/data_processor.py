"""
Data Processor
Auto-load CSV dataset dan preprocessing untuk ABSA model
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import re
import logging
from pathlib import Path

from sastrawi.stemmer.stemmer_factory import StemmerFactory
from sklearn.model_selection import train_test_split
from config.settings import settings

logger = logging.getLogger(__name__)

class DataProcessor:
    """
    Processor untuk auto-load dan preprocessing dataset ABSA
    """
    
    def __init__(self):
        # Initialize Indonesian stemmer
        factory = StemmerFactory()
        self.stemmer = factory.create_stemmer()
        
        # Slang dictionary untuk normalisasi
        self.slang_dict = self._load_slang_dictionary()
        
        logger.info("DataProcessor initialized")
    
    def _load_slang_dictionary(self) -> Dict[str, str]:
        """
        Load dictionary untuk normalisasi kata slang/informal
        """
        # Dictionary dasar (bisa diperluas)
        slang_dict = {
            'gak': 'tidak',
            'ga': 'tidak',
            'enggak': 'tidak',
            'banget': 'sangat',
            'bgt': 'sangat',
            'mantap': 'bagus',
            'mantul': 'mantap betul',
            'keren': 'bagus',
            'oke': 'baik',
            'maknyus': 'enak',
            'josss': 'bagus',
            'juara': 'bagus',
            'recommended': 'direkomendasikan',
            'recomen': 'direkomendasikan',
            'pesen': 'pesan',
            'beli': 'membeli',
            'jgn': 'jangan',
            'dgn': 'dengan',
            'dll': 'dan lain-lain',
            'dsb': 'dan sebagainya',
            'yg': 'yang',
            'tdk': 'tidak',
            'tp': 'tetapi',
            'tapi': 'tetapi',
            'cuma': 'hanya',
            'emang': 'memang',
            'gimana': 'bagaimana',
            'gmn': 'bagaimana',
            'kenapa': 'mengapa',
            'knp': 'mengapa',
        }
        return slang_dict
    
    def auto_load_csv(self, file_path: str) -> pd.DataFrame:
        """
        Auto-load CSV dataset dengan validasi
        
        Args:
            file_path: Path ke file CSV
            
        Returns:
            DataFrame yang sudah tervalidasi
        """
        logger.info(f"Loading dataset from: {file_path}")
        
        try:
            # Load CSV
            df = pd.read_csv(file_path)
            
            # Validasi kolom yang diperlukan
            required_columns = ['review'] + settings.ASPECTS
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
            
            # Drop rows dengan missing values
            df = df.dropna(subset=required_columns)
            
            logger.info(f"Dataset loaded successfully: {len(df)} rows")
            logger.info(f"Columns: {list(df.columns)}")
            
            # Print distribution
            for aspect in settings.ASPECTS:
                dist = df[aspect].value_counts()
                logger.info(f"{aspect} distribution:\n{dist}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading dataset: {str(e)}")
            raise
    
    def clean_text(self, text: str) -> str:
        """
        Clean dan normalize text
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove mentions
        text = re.sub(r'@\w+', '', text)
        
        # Remove hashtags (keep the word)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def normalize_slang(self, text: str) -> str:
        """
        Normalize kata slang/informal
        
        Args:
            text: Text dengan kata slang
            
        Returns:
            Normalized text
        """
        words = text.split()
        normalized_words = [
            self.slang_dict.get(word, word) for word in words
        ]
        return ' '.join(normalized_words)
    
    def preprocess_text(
        self, 
        text: str, 
        apply_stemming: bool = False
    ) -> str:
        """
        Full preprocessing pipeline
        
        Args:
            text: Raw text
            apply_stemming: Whether to apply stemming
            
        Returns:
            Preprocessed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Normalize slang
        text = self.normalize_slang(text)
        
        # Apply stemming if requested
        if apply_stemming:
            text = self.stemmer.stem(text)
        
        return text
    
    def prepare_dataset(
        self,
        df: pd.DataFrame,
        apply_stemming: bool = False,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ) -> Tuple[Dict, Dict, Dict]:
        """
        Prepare dataset untuk training
        
        Args:
            df: DataFrame dengan kolom review dan aspect labels
            apply_stemming: Whether to apply stemming
            test_size: Proportion untuk test set
            val_size: Proportion untuk validation set
            random_state: Random seed
            
        Returns:
            Tuple of (train_data, val_data, test_data)
        """
        logger.info("Preparing dataset...")
        
        # Preprocess reviews
        logger.info("Preprocessing texts...")
        df['processed_review'] = df['review'].apply(
            lambda x: self.preprocess_text(x, apply_stemming)
        )
        
        # Map sentiment labels to integers
        label_map = {
            'positive': 0,
            'neutral': 1,
            'negative': 2
        }
        
        # Convert labels
        for aspect in settings.ASPECTS:
            df[f'{aspect}_label'] = df[aspect].map(label_map)
        
        # Remove any rows with unmapped labels
        df = df.dropna(subset=[f'{aspect}_label' for aspect in settings.ASPECTS])
        
        # Convert to int
        for aspect in settings.ASPECTS:
            df[f'{aspect}_label'] = df[f'{aspect}_label'].astype(int)
        
        # Split dataset
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df['food_quality_label']  # Stratify by main aspect
        )
        
        # Second split: train vs val
        val_size_adjusted = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=train_val_df['food_quality_label']
        )
        
        logger.info(f"Dataset split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        # Prepare data dictionaries
        train_data = {
            'texts': train_df['processed_review'].tolist(),
            'labels': {
                aspect: train_df[f'{aspect}_label'].tolist()
                for aspect in settings.ASPECTS
            },
            'raw_texts': train_df['review'].tolist()
        }
        
        val_data = {
            'texts': val_df['processed_review'].tolist(),
            'labels': {
                aspect: val_df[f'{aspect}_label'].tolist()
                for aspect in settings.ASPECTS
            },
            'raw_texts': val_df['review'].tolist()
        }
        
        test_data = {
            'texts': test_df['processed_review'].tolist(),
            'labels': {
                aspect: test_df[f'{aspect}_label'].tolist()
                for aspect in settings.ASPECTS
            },
            'raw_texts': test_df['review'].tolist()
        }
        
        return train_data, val_data, test_data
    
    def detect_code_mixing(self, text: str) -> float:
        """
        Detect level of code-mixing (Indonesia-English)
        
        Returns:
            Score 0-1 indicating level of code-mixing
        """
        # Simple heuristic: count English words
        # Bisa diperbaiki dengan language detection library
        
        words = text.lower().split()
        
        # Common English words in Indonesian social media
        english_words = {
            'the', 'is', 'was', 'are', 'were', 'have', 'has', 'had',
            'food', 'service', 'price', 'good', 'bad', 'best', 'worst',
            'nice', 'great', 'awesome', 'amazing', 'delicious', 'yummy',
            'recommended', 'must', 'try', 'place', 'taste', 'cozy',
            'affordable', 'worth', 'love', 'like', 'perfect'
        }
        
        english_count = sum(1 for word in words if word in english_words)
        
        if len(words) == 0:
            return 0.0
        
        return english_count / len(words)
    
    def get_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Get dataset statistics
        
        Returns:
            Dictionary of statistics
        """
        stats = {
            'total_samples': len(df),
            'avg_text_length': df['review'].str.len().mean(),
            'aspect_distribution': {}
        }
        
        for aspect in settings.ASPECTS:
            stats['aspect_distribution'][aspect] = df[aspect].value_counts().to_dict()
        
        return stats


class DataAugmenter:
    """
    Data augmentation untuk meningkatkan dataset
    """
    
    def __init__(self):
        self.processor = DataProcessor()
    
    def synonym_replacement(self, text: str, n: int = 3) -> str:
        """
        Replace n words dengan synonyms
        (Simplified version - bisa dikembangkan dengan WordNet Indonesia)
        """
        # Synonym dictionary sederhana
        synonyms = {
            'enak': ['lezat', 'nikmat', 'sedap'],
            'bagus': ['baik', 'oke', 'mantap'],
            'murah': ['terjangkau', 'affordable'],
            'mahal': ['tidak terjangkau', 'pricey'],
            'ramah': ['baik', 'sopan', 'friendly'],
            'cepat': ['kilat', 'gesit', 'fast'],
            'lambat': ['lama', 'slow'],
        }
        
        words = text.split()
        for _ in range(n):
            # Randomly select word to replace
            if len(words) == 0:
                break
            
            idx = np.random.randint(0, len(words))
            word = words[idx]
            
            if word in synonyms:
                replacement = np.random.choice(synonyms[word])
                words[idx] = replacement
        
        return ' '.join(words)
    
    def back_translation(self, text: str) -> str:
        """
        Back translation augmentation
        (Placeholder - requires translation API)
        """
        # Implementasi memerlukan Google Translate API atau similar
        # Untuk sekarang, return original text
        return text
    
    def augment_dataset(
        self,
        texts: List[str],
        labels: Dict[str, List[int]],
        augmentation_factor: int = 2
    ) -> Tuple[List[str], Dict[str, List[int]]]:
        """
        Augment dataset
        
        Args:
            texts: Original texts
            labels: Original labels
            augmentation_factor: How many augmented samples per original
            
        Returns:
            Augmented texts and labels
        """
        augmented_texts = list(texts)
        augmented_labels = {aspect: list(labels[aspect]) for aspect in settings.ASPECTS}
        
        for text, *aspect_labels in zip(texts, *[labels[aspect] for aspect in settings.ASPECTS]):
            for _ in range(augmentation_factor - 1):
                # Apply synonym replacement
                aug_text = self.synonym_replacement(text)
                augmented_texts.append(aug_text)
                
                # Copy labels
                for i, aspect in enumerate(settings.ASPECTS):
                    augmented_labels[aspect].append(aspect_labels[i])
        
        logger.info(f"Dataset augmented from {len(texts)} to {len(augmented_texts)} samples")
        
        return augmented_texts, augmented_labels
