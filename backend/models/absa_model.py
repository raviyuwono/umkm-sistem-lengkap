"""
Aspect-Based Sentiment Analysis Model
Menggunakan IndoBERT dan mBERT dengan Transfer Learning
"""

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer, 
    AutoModel,
    AutoConfig,
    TrainingArguments,
    Trainer
)
from typing import Dict, List, Tuple, Optional
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, cohen_kappa_score
import logging

from config.settings import settings

logger = logging.getLogger(__name__)

class ABSAModel(nn.Module):
    """
    Aspect-Based Sentiment Analysis Model
    
    Arsitektur:
    - BERT Encoder (IndoBERT atau mBERT)
    - Multi-task Learning untuk 3 aspek (food_quality, service, price)
    - Classification Head per aspek
    """
    
    def __init__(
        self, 
        model_name: str = settings.INDOBERT_MODEL,
        num_labels: int = settings.NUM_LABELS,
        num_aspects: int = len(settings.ASPECTS),
        dropout: float = 0.2
    ):
        super(ABSAModel, self).__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        self.num_aspects = num_aspects
        
        # Load pre-trained BERT
        self.config = AutoConfig.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name, config=self.config)
        
        # Shared BERT encoder with separate classification heads per aspect
        hidden_size = self.config.hidden_size
        
        # Classification heads for each aspect
        self.aspect_classifiers = nn.ModuleDict({
            aspect: nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, num_labels)
            ) for aspect in settings.ASPECTS
        })
        
        logger.info(f"Initialized ABSA Model with {model_name}")
    
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            token_type_ids: Token type IDs (optional)
            
        Returns:
            Dictionary of logits per aspect
        """
        # Get BERT output
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [batch_size, hidden_size]
        
        # Get predictions for each aspect
        aspect_logits = {}
        for aspect in settings.ASPECTS:
            aspect_logits[aspect] = self.aspect_classifiers[aspect](pooled_output)
        
        return aspect_logits


class ABSATrainer:
    """
    Trainer untuk ABSA Model dengan support multi-task learning
    """
    
    def __init__(
        self,
        model_name: str = settings.INDOBERT_MODEL,
        device: str = None
    ):
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Initialize model
        self.model = ABSAModel(model_name=model_name)
        self.model.to(self.device)
        
        logger.info(f"Initialized ABSATrainer on device: {self.device}")
    
    def prepare_data(
        self, 
        texts: List[str],
        labels: Optional[Dict[str, List[int]]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare data untuk training atau inference
        
        Args:
            texts: List of text reviews
            labels: Dictionary of labels per aspect (optional, untuk training)
            
        Returns:
            Dictionary containing tokenized inputs dan labels
        """
        # Tokenize texts
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=settings.MAX_SEQ_LENGTH,
            return_tensors='pt'
        )
        
        data = {
            'input_ids': encodings['input_ids'].to(self.device),
            'attention_mask': encodings['attention_mask'].to(self.device)
        }
        
        # Add token_type_ids if available
        if 'token_type_ids' in encodings:
            data['token_type_ids'] = encodings['token_type_ids'].to(self.device)
        
        # Add labels if provided
        if labels is not None:
            for aspect in settings.ASPECTS:
                if aspect in labels:
                    data[f'{aspect}_labels'] = torch.tensor(
                        labels[aspect], 
                        dtype=torch.long
                    ).to(self.device)
        
        return data
    
    def train(
        self,
        train_texts: List[str],
        train_labels: Dict[str, List[int]],
        val_texts: List[str],
        val_labels: Dict[str, List[int]],
        num_epochs: int = settings.NUM_EPOCHS,
        learning_rate: float = settings.LEARNING_RATE,
        batch_size: int = settings.BATCH_SIZE
    ) -> Dict[str, List[float]]:
        """
        Train ABSA model
        
        Returns:
            Training history
        """
        logger.info("Starting model training...")
        
        # Prepare data
        train_data = self.prepare_data(train_texts, train_labels)
        val_data = self.prepare_data(val_texts, val_labels)
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=settings.WEIGHT_DECAY
        )
        
        # Loss function
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': {aspect: [] for aspect in settings.ASPECTS}
        }
        
        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            # Simple batching
            num_batches = len(train_texts) // batch_size
            for i in range(0, len(train_texts), batch_size):
                batch_end = min(i + batch_size, len(train_texts))
                
                # Get batch
                batch_texts = train_texts[i:batch_end]
                batch_labels = {
                    aspect: train_labels[aspect][i:batch_end] 
                    for aspect in settings.ASPECTS
                }
                
                batch_data = self.prepare_data(batch_texts, batch_labels)
                
                # Forward pass
                outputs = self.model(
                    input_ids=batch_data['input_ids'],
                    attention_mask=batch_data['attention_mask'],
                    token_type_ids=batch_data.get('token_type_ids')
                )
                
                # Calculate loss for each aspect
                loss = 0
                for aspect in settings.ASPECTS:
                    aspect_loss = criterion(
                        outputs[aspect], 
                        batch_data[f'{aspect}_labels']
                    )
                    loss += aspect_loss
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / num_batches
            history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            val_metrics = self.evaluate(val_texts, val_labels)
            history['val_loss'].append(val_metrics['loss'])
            
            for aspect in settings.ASPECTS:
                history['val_accuracy'][aspect].append(
                    val_metrics['accuracy'][aspect]
                )
            
            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {avg_train_loss:.4f}, "
                f"Val Loss: {val_metrics['loss']:.4f}"
            )
            
            for aspect in settings.ASPECTS:
                logger.info(
                    f"  {aspect} - Accuracy: {val_metrics['accuracy'][aspect]:.4f}, "
                    f"F1: {val_metrics['f1'][aspect]:.4f}"
                )
        
        logger.info("Training completed!")
        return history
    
    def evaluate(
        self,
        texts: List[str],
        labels: Dict[str, List[int]]
    ) -> Dict:
        """
        Evaluate model
        
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        with torch.no_grad():
            data = self.prepare_data(texts, labels)
            
            # Get predictions
            outputs = self.model(
                input_ids=data['input_ids'],
                attention_mask=data['attention_mask'],
                token_type_ids=data.get('token_type_ids')
            )
            
            metrics = {
                'accuracy': {},
                'precision': {},
                'recall': {},
                'f1': {},
                'kappa': {},
                'loss': 0.0
            }
            
            criterion = nn.CrossEntropyLoss()
            
            for aspect in settings.ASPECTS:
                # Get predictions
                preds = torch.argmax(outputs[aspect], dim=1).cpu().numpy()
                true_labels = labels[aspect]
                
                # Calculate metrics
                accuracy = accuracy_score(true_labels, preds)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    true_labels, preds, average='macro', zero_division=0
                )
                kappa = cohen_kappa_score(true_labels, preds)
                
                metrics['accuracy'][aspect] = accuracy
                metrics['precision'][aspect] = precision
                metrics['recall'][aspect] = recall
                metrics['f1'][aspect] = f1
                metrics['kappa'][aspect] = kappa
                
                # Add to loss
                aspect_loss = criterion(outputs[aspect], data[f'{aspect}_labels'])
                metrics['loss'] += aspect_loss.item()
            
            metrics['loss'] /= len(settings.ASPECTS)
        
        return metrics
    
    def predict(
        self,
        texts: List[str]
    ) -> Dict[str, List[Tuple[str, float]]]:
        """
        Predict sentiment untuk setiap aspek
        
        Returns:
            Dictionary of predictions per aspect dengan confidence scores
        """
        self.model.eval()
        
        with torch.no_grad():
            data = self.prepare_data(texts)
            
            outputs = self.model(
                input_ids=data['input_ids'],
                attention_mask=data['attention_mask'],
                token_type_ids=data.get('token_type_ids')
            )
            
            predictions = {}
            
            for aspect in settings.ASPECTS:
                # Get probabilities
                probs = torch.softmax(outputs[aspect], dim=1).cpu().numpy()
                
                # Get predicted classes and confidence
                pred_classes = np.argmax(probs, axis=1)
                confidences = np.max(probs, axis=1)
                
                # Map to label names
                aspect_predictions = [
                    (settings.SENTIMENT_LABELS[pred], conf)
                    for pred, conf in zip(pred_classes, confidences)
                ]
                
                predictions[aspect] = aspect_predictions
        
        return predictions
    
    def save_model(self, path: str):
        """Save model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'tokenizer_name': self.model_name
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Model loaded from {path}")
