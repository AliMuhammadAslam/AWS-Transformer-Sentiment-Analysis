# Transformer model wrapper for sentiment analysis
# Handles DistilBERT/BERT/RoBERTa initialization, tokenization, and dataset preparation

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
)
import numpy as np
from typing import List, Tuple, Union
import logging
from config import Config

logger = logging.getLogger(__name__)

class SentimentDataset(Dataset):
    # Custom dataset class for sentiment analysis with transformers
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int):
        # Initialize sentiment dataset
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length or Config.MAX_LENGTH
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        # Get dataset item with tokenized text
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize the text using transformer tokenizer
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }

class TransformerSentimentClassifier:
    # Transformer-based sentiment classifier wrapper
    
    def __init__(self, model_name: str = None, num_classes: int = None, device: torch.device = None):
        # Initialize transformer sentiment classifier
        self.model_name = model_name or Config.MODEL_NAME
        self.num_classes = num_classes or Config.NUM_CLASSES
        self.device = device or Config.DEVICE
        self.max_length = Config.MAX_LENGTH
        
        logger.info(f"Initializing transformer model: {self.model_name}")
        
        # Initialize tokenizer using Auto classes for model flexibility
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Initialize model with classification head
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_classes,
            output_attentions=False,
            output_hidden_states=False,
        )
        
        # Move model to device
        self.model.to(self.device)
        
        logger.info(f"Model loaded successfully on {self.device}")
        
        # Print model architecture summary
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
    
    def prepare_dataset(self, texts: List[str], labels: List[int] = None) -> SentimentDataset:
        # Prepare dataset for training or inference
        if labels is None:
            # For inference, create dummy labels
            labels = [0] * len(texts)
        
        logger.info(f"Preparing dataset with {len(texts)} samples")
        
        return SentimentDataset(
            texts=texts,
            labels=labels,
            tokenizer=self.tokenizer,
            max_length=self.max_length
        )
    
    def create_dataloader(self, dataset: SentimentDataset, batch_size: int = None, shuffle: bool = True) -> DataLoader:
        # Create DataLoader for the dataset
        batch_size = batch_size or Config.BATCH_SIZE
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,  # Set to 0 for compatibility with SageMaker
            pin_memory=True if self.device.type == 'cuda' else False
        )
    
    def predict_single(self, text: str) -> Tuple[int, float]:
        # Make prediction for single text sample
        self.model.eval()
        
        # Tokenize the input text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        # Move to device
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Apply softmax to get probabilities
            probabilities = torch.softmax(logits, dim=-1)
            confidence, predicted = torch.max(probabilities, dim=-1)
        
        return predicted.item(), confidence.item()
    
    def get_model_for_training(self):
        # Get the model for training (sets to training mode)
        self.model.train()
        return self.model
    
    def get_model_for_evaluation(self):
        # Get the model for evaluation (sets to eval mode)
        self.model.eval()
        return self.model
    
    def save_model(self, save_path: str):
        # Save trained model and tokenizer
        logger.info(f"Saving model to {save_path}")
        
        # Save model and tokenizer
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'num_classes': self.num_classes,
            'max_length': self.max_length
        }, save_path)
        
        logger.info("Model saved successfully!")
    
    def load_model(self, load_path: str):
        # Load previously saved model
        logger.info(f"Loading model from {load_path}")
        
        checkpoint = torch.load(load_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model_name = checkpoint['model_name']
        self.num_classes = checkpoint['num_classes']
        self.max_length = checkpoint['max_length']
        
        # Move to device
        self.model.to(self.device)
        
        logger.info("Model loaded successfully!")
    
    def get_tokenizer_info(self) -> dict:
        # Get tokenizer information
        return {
            'vocab_size': self.tokenizer.vocab_size,
            'max_length': self.max_length,
            'model_name': self.model_name,
            'special_tokens': {
                'cls_token': self.tokenizer.cls_token,
                'sep_token': self.tokenizer.sep_token,
                'pad_token': self.tokenizer.pad_token,
                'unk_token': self.tokenizer.unk_token
            }
        }
    
    def analyze_text_length(self, texts: List[str]) -> dict:
        # Analyze text lengths for tokenization requirements
        token_lengths = []
        
        for text in texts:
            tokens = self.tokenizer.encode(text, add_special_tokens=True)
            token_lengths.append(len(tokens))
        
        token_lengths = np.array(token_lengths)
        
        return {
            'min_length': int(token_lengths.min()),
            'max_length': int(token_lengths.max()),
            'mean_length': float(token_lengths.mean()),
            'median_length': float(np.median(token_lengths)),
            'std_length': float(token_lengths.std()),
            'percentile_95': float(np.percentile(token_lengths, 95)),
            'samples_exceeding_max': int(np.sum(token_lengths > self.max_length)),
            'total_samples': len(texts)
        }

    def freeze_bert_layers(self, freeze_layers: int = 10):
        # Freeze first N BERT layers to reduce training time
        # Freeze embeddings
        for param in self.model.bert.embeddings.parameters():
            param.requires_grad = False
        
        # Freeze encoder layers
        for i in range(min(freeze_layers, len(self.model.bert.encoder.layer))):
            for param in self.model.bert.encoder.layer[i].parameters():
                param.requires_grad = False
        
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Frozen first {freeze_layers} BERT layers. Trainable parameters: {trainable_params:,}")