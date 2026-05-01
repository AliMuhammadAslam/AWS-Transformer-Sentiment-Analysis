# Configuration file for sentiment analysis project
# Centralizes all hyperparameters and settings

import torch
import os

class Config:
    # Model configuration - Switch between models as needed
    MODEL_NAME = 'distilbert-base-uncased'  # Fast, smaller model (40% faster than BERT)
    # MODEL_NAME = 'bert-base-uncased'       # Original BERT model
    # MODEL_NAME = 'roberta-base'            # RoBERTa variant
    NUM_CLASSES = 3  # Negative, neutral, positive sentiment classes (0, 1, 2)
    
    # Device configuration (auto-detection)
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Training configuration - Optimized for higher accuracy
    EPOCHS = 10  # Increased epochs for better convergence
    BATCH_SIZE = 32  # Consistent batch size for both CPU and GPU
    GRADIENT_ACCUMULATION_STEPS = 4  # Consistent effective batch size of 128
    LEARNING_RATE = 1e-5  # Lower learning rate for more stable training
    VALIDATION_SPLIT = 0.2  # Increased validation for better monitoring
    MAX_LENGTH = 128  # Longer sequences for better text understanding
    
    # Performance optimizations (auto-adapts to device)
    USE_MIXED_PRECISION = torch.cuda.is_available()  # Enable only for GPU
    DATALOADER_NUM_WORKERS = 4 if torch.cuda.is_available() else 2  # More workers for GPU
    
    # Early stopping settings - More aggressive for better accuracy
    EARLY_STOPPING_PATIENCE = 3  # Stop if no improvement for 3 epochs
    EARLY_STOPPING_MIN_DELTA = 0.0005  # Smaller improvement threshold
    VALIDATION_FREQUENCY = 25  # More frequent validation checks
    
    # Optimizer settings - Enhanced for better accuracy
    WEIGHT_DECAY = 0.01  # L2 regularization
    WARMUP_RATIO = 0.1  # Increased warmup for stable training
    
    # S3 configuration
    S3_BUCKET_NAME = os.environ.get('S3_BUCKET_NAME', 'your-s3-bucket-name')
    S3_DATA_PREFIX = os.environ.get('S3_DATA_PREFIX', 'raw/sentiment-data/')
    S3_MODEL_PREFIX = os.environ.get('S3_MODEL_PREFIX', 'raw/sentiment-data/models/')
    S3_RESULTS_PREFIX = os.environ.get('S3_RESULTS_PREFIX', 'raw/sentiment-data/results/')
    
    # Data configuration
    TEST_SIZE = 0.2  # Test set split ratio
    RANDOM_STATE = 42
    
    # File paths
    DATA_DIR = './data/'
    MODEL_DIR = './models'
    RESULTS_DIR = './results'
    
    # Logging
    LOG_LEVEL = 'INFO'