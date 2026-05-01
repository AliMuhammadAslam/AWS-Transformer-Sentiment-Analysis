# Main script for transformer-based sentiment analysis
# This file orchestrates the entire sentiment analysis pipeline

import os
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
import logging
from datetime import datetime

from data_preprocessing import DataPreprocessor
from bert_model import TransformerSentimentClassifier
from training import ModelTrainer
from evaluation import ModelEvaluator
from s3_utils import S3Handler
from config import Config

# Ensure results directory exists before setting up the file logger
os.makedirs(Config.RESULTS_DIR, exist_ok=True)

# Set up logging to track our progress
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(Config.RESULTS_DIR, 'sentiment_analysis.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    # Run the sentiment analysis pipeline with S3 integration
    logger.info("Starting sentiment analysis pipeline...")
    
    # Initialize S3 handler
    use_s3 = os.environ.get('USE_S3', 'false').lower() == 'true'
    s3_handler = None
    
    if use_s3:
        try:
            s3_handler = S3Handler()
            logger.info("S3 integration enabled")
        except Exception as e:
            logger.warning(f"S3 initialization failed: {e}. Falling back to local data.")
            use_s3 = False
    
    # Check if we're running in SageMaker or local environment
    is_sagemaker = os.environ.get('SM_MODEL_DIR') is not None
    
    if is_sagemaker:
        logger.info("Running in AWS SageMaker environment")
        data_path = '/opt/ml/input/data/training/'
        model_save_path = os.environ.get('SM_MODEL_DIR', Config.MODEL_DIR)
    else:
        logger.info("Running in local environment")
        data_path = Config.DATA_DIR
        model_save_path = Config.MODEL_DIR
    
    # Download data from S3 if enabled
    if use_s3 and s3_handler:
        logger.info("Downloading data from S3...")
        if not s3_handler.download_data_files(data_path):
            logger.error("Failed to download data from S3")
            return
    
    # Create necessary directories
    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    
    try:
        # Step 1: Load and preprocess the data
        logger.info("Loading and preprocessing data...")
        preprocessor = DataPreprocessor(data_path)
        train_data, val_data, test_data = preprocessor.load_and_split_data()
        
        logger.info(f"Training samples: {len(train_data)}")
        logger.info(f"Validation samples: {len(val_data)}")
        logger.info(f"Testing samples: {len(test_data)}")
        
        # Step 2: Initialize transformer model
        logger.info("Initializing transformer model...")
        logger.info(f"Using device: {Config.DEVICE}")
        
        model = TransformerSentimentClassifier(
            model_name=Config.MODEL_NAME,
            num_classes=Config.NUM_CLASSES,
            device=Config.DEVICE
        )
        
        # Step 3: Prepare data for training
        logger.info("Preparing training, validation, and test datasets...")
        train_dataset = model.prepare_dataset(
            train_data['text'].tolist(),
            train_data['sentiment'].tolist()
        )
        val_dataset = model.prepare_dataset(
            val_data['text'].tolist(),
            val_data['sentiment'].tolist()
        )
        test_dataset = model.prepare_dataset(
            test_data['text'].tolist(),
            test_data['sentiment'].tolist()
        )
        
        # Step 4: Train the model
        logger.info("Starting model training...")
        trainer = ModelTrainer(model, Config.DEVICE)
        
        # Train for 1 epoch initially (can be changed as needed)
        training_history = trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            epochs=Config.EPOCHS,
            batch_size=Config.BATCH_SIZE,
            learning_rate=Config.LEARNING_RATE,
            validation_split=0  # Use the pre-split val_dataset instead of internal split
        )
        
        # Step 5: Evaluate the model
        logger.info("Evaluating model performance...")
        evaluator = ModelEvaluator(model, Config.DEVICE)
        
        # Get predictions on test set
        test_predictions, test_probabilities = evaluator.predict(test_dataset)
        test_labels = test_data['sentiment'].tolist()
        
        # Calculate accuracy
        accuracy = accuracy_score(test_labels, test_predictions)
        logger.info(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Get actual number of classes from the data
        actual_classes = len(set(train_data['sentiment'].unique()) | 
                           set(val_data['sentiment'].unique()) | 
                           set(test_data['sentiment'].unique()))
        
        # Set target names based on actual classes
        if actual_classes == 2:
            target_names = ['Negative', 'Positive']
        else:
            target_names = ['Negative', 'Neutral', 'Positive']
        
        # Generate detailed classification report
        report = classification_report(
            test_labels, 
            test_predictions,
            target_names=target_names,
            digits=4
        )
        
        print("\n" + "="*50)
        print("SENTIMENT ANALYSIS RESULTS")
        print("="*50)
        print(f"Final Model Accuracy: {accuracy*100:.2f}%")
        print("\nDetailed Classification Report:")
        print(report)
        print("="*50)
        
        # Step 6: Save model and results
        logger.info("Saving model and results...")
        model_path = os.path.join(model_save_path, 'sentiment_model.pt')
        model.save_model(model_path)
        
        # Save training metrics and results
        metrics_path = os.path.join(Config.RESULTS_DIR, 'training_metrics.txt')
        with open(metrics_path, 'w') as f:
            f.write(f"Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
            f.write(f"Training completed successfully\n")
        
        # Save classification report
        report_path = os.path.join(Config.RESULTS_DIR, 'classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        # Save results to file
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'training_history': training_history,
            'timestamp': datetime.now().isoformat()
        }
        
        results_path = os.path.join(Config.RESULTS_DIR, 'evaluation_results.txt')
        with open(results_path, 'w') as f:
            f.write(f"Sentiment Analysis Results\n")
            f.write(f"Timestamp: {results['timestamp']}\n")
            f.write(f"Accuracy: {accuracy*100:.2f}%\n\n")
            f.write("Classification Report:\n")
            f.write(report)
            f.write(f"\n\nTraining History:\n")
            for epoch, loss in enumerate(training_history, 1):
                f.write(f"Epoch {epoch}: Loss = {loss:.4f}\n")
        
        # Step 7: Demo predictions on sample texts
        logger.info("Running demo predictions...")
        sample_texts = [
            "I love this movie! It's absolutely fantastic!",
            "This is the worst film I've ever seen. Terrible!",
            "The product quality is okay, nothing special.",
            "Amazing service and great customer support!",
            "I hate waiting for so long. Very disappointed."
        ]
        
        print("\n" + "="*50)
        print("DEMO PREDICTIONS")
        print("="*50)
        
        for i, text in enumerate(sample_texts, 1):
            prediction, confidence = evaluator.predict_single(text)
            if prediction == 0:
                sentiment = "Negative"
            elif prediction == 1:
                sentiment = "Neutral"
            else:
                sentiment = "Positive"
            print(f"{i}. Text: '{text}'")
            print(f"   Prediction: {sentiment} (confidence: {confidence:.3f})")
            if i < len(sample_texts):
                print()
        
        print("="*50)
        
        # Step 8: Upload artifacts to S3 if enabled
        if use_s3 and s3_handler:
            logger.info("Uploading artifacts to S3...")
            s3_handler.upload_model_artifacts(model_save_path, 'sentiment_model')
            s3_handler.upload_results(Config.RESULTS_DIR)

        logger.info("Sentiment analysis pipeline completed successfully!")

    except Exception as e:
        logger.error(f"Error in sentiment analysis pipeline: {str(e)}")
        raise

if __name__ == "__main__":
    # SageMaker entry point compatibility
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        # Called from SageMaker training job
        main()
    else:
        # Regular execution
        main()