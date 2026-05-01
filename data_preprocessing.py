
# Data preprocessing module for sentiment analysis
# Handles loading, cleaning, and splitting of the sentiment dataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import re
import logging
import os
from typing import Tuple
from config import Config

logger = logging.getLogger(__name__)

class DataPreprocessor:
    # Handles all data preprocessing tasks for sentiment analysis
    
    def __init__(self, data_path: str):
        # Initialize the data preprocessor
        self.data_path = data_path
        
    def clean_text(self, text: str) -> str:
        # Clean and normalize text data
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Convert to lowercase for consistency
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.\!\?\,\:\;\-]', '', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def load_dataset(self) -> pd.DataFrame:
        # Load the main sentiment analysis dataset
        dataset_files = [
            'sentiment_analysis_dataset.csv',  # Check for main dataset file first
            'train.csv',  # Fallback to train.csv if main dataset not found
            'data.csv',   # Another common naming convention
        ]
        
        for filename in dataset_files:
            filepath = os.path.join(self.data_path, filename)
            if os.path.exists(filepath):
                logger.info(f"Loading dataset from {filepath}")
                try:
                    # Try different encodings
                    for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                        try:
                            df = pd.read_csv(filepath, encoding=encoding)
                            logger.info(f"Successfully loaded {len(df)} samples with {encoding} encoding")
                            return df
                        except UnicodeDecodeError:
                            continue
                except Exception as e:
                    logger.error(f"Error reading {filepath}: {e}")
                    continue
        
        raise FileNotFoundError(f"No dataset file found in {self.data_path}")
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        # Preprocess the loaded dataset
        logger.info("Starting data preprocessing...")
        
        # Make a copy to avoid modifying original data
        processed_df = df.copy()
        
        # Try to identify text and sentiment columns automatically
        text_col = None
        sentiment_col = None
        
        # Common column names for text (prioritize exact matches)
        text_columns = ['Text', 'text', 'review', 'comment', 'message', 'content', 'description']
        for col in text_columns:
            if col in processed_df.columns:
                text_col = col
                break
        
        # Common column names for sentiment (prioritize exact matches)
        sentiment_columns = ['Sentiment', 'sentiment', 'label', 'target', 'class', 'category']
        for col in sentiment_columns:
            if col in processed_df.columns:
                sentiment_col = col
                break
        
        # If we can't find the columns, use the first two columns
        if text_col is None:
            text_col = processed_df.columns[0]
            logger.warning(f"Text column not found, using '{text_col}'")
        
        if sentiment_col is None:
            sentiment_col = processed_df.columns[1] if len(processed_df.columns) > 1 else processed_df.columns[0]
            logger.warning(f"Sentiment column not found, using '{sentiment_col}'")
        
        # Rename columns for consistency
        if text_col != 'text':
            processed_df = processed_df.rename(columns={text_col: 'text'})
        if sentiment_col != 'sentiment':
            processed_df = processed_df.rename(columns={sentiment_col: 'sentiment'})
        
        # Remove rows with missing data
        initial_len = len(processed_df)
        processed_df = processed_df.dropna(subset=['text', 'sentiment'])
        logger.info(f"Removed {initial_len - len(processed_df)} rows with missing data")
        
        # Filter by domain if Domain column exists
        if 'Domain' in processed_df.columns:
            logger.info(f"Found Domain column. Original dataset size: {len(processed_df)}")
            
            # Show all unique domains in the dataset first
            unique_domains = processed_df['Domain'].unique()
            domain_counts = processed_df['Domain'].value_counts()
            logger.info(f"All available domains: {sorted(unique_domains)}")
            logger.info(f"Domain counts: {dict(domain_counts)}")
            
            # Filter for Financial and stock-related domains (StockMarket, StockTweets, etc.)
            target_domains = []
            for domain in unique_domains:
                domain_lower = str(domain).lower()
                if 'financial' in domain_lower or 'stock' in domain_lower:
                    target_domains.append(domain)
            
            logger.info(f"Target domains found: {target_domains}")
            processed_df = processed_df[processed_df['Domain'].isin(target_domains)]
            
            logger.info(f"Filtered to financial and stock domains. New dataset size: {len(processed_df)}")
            domain_dist = processed_df['Domain'].value_counts()
            logger.info(f"Final domain distribution: {dict(domain_dist)}")
        else:
            logger.info("No Domain column found, processing all data")
        
        # Clean text data
        logger.info("Cleaning text data...")
        processed_df['text'] = processed_df['text'].apply(self.clean_text)
        
        # Remove empty texts after cleaning
        processed_df = processed_df[processed_df['text'].str.len() > 0]
        
        logger.info(f"Processing full dataset with {len(processed_df)} samples")
        
        # Debug: Show unique sentiment values before processing
        logger.info(f"Unique sentiment values before processing: {processed_df['sentiment'].unique()}")
        
        # Convert sentiment labels to 3-class (0 = negative, 1 = neutral, 2 = positive)
        logger.info(f"Processing sentiment column '{sentiment_col}' with values: {sorted(processed_df['sentiment'].unique())}")
        
        if processed_df['sentiment'].dtype == 'object':
            # Handle string labels
            processed_df['sentiment'] = processed_df['sentiment'].str.lower()
            
            sentiment_mapping = {
                'negative': 0, 'neg': 0, '0': 0, 0: 0,
                'neutral': 1, 'neut': 1, '1': 1, 1: 1,
                'positive': 2, 'pos': 2, '2': 2, 2: 2
            }
            processed_df['sentiment'] = processed_df['sentiment'].map(sentiment_mapping)
        else:
            # Handle numeric labels - dataset already has correct format (0,1,2)
            unique_vals = set(processed_df['sentiment'].unique())
            if unique_vals.issubset({0, 1, 2}):
                # Perfect! Dataset already has correct format (0=negative, 1=neutral, 2=positive)
                logger.info("Dataset sentiment values already in correct format: 0=negative, 1=neutral, 2=positive")
            elif unique_vals.issubset({0, 1}):
                # Binary format - map 0=neg, 1=pos
                logger.info("Binary labels detected: 0=negative, 1=positive")
            else:
                # Other numeric format - map to 0,1,2
                sorted_vals = sorted(unique_vals)
                if len(sorted_vals) == 3:
                    mapping = {sorted_vals[0]: 0, sorted_vals[1]: 1, sorted_vals[2]: 2}
                    processed_df['sentiment'] = processed_df['sentiment'].map(mapping)
                    logger.info(f"Mapped sentiment values: {mapping}")
        
        # Remove any rows where sentiment mapping failed
        processed_df = processed_df.dropna(subset=['sentiment'])
        processed_df['sentiment'] = processed_df['sentiment'].astype(int)
        
        logger.info(f"Final dataset size: {len(processed_df)} samples")
        
        # Show sentiment distribution for all classes
        sentiment_counts = processed_df['sentiment'].value_counts().sort_index()
        unique_classes = sorted(processed_df['sentiment'].unique())
        
        if len(unique_classes) == 2:
            logger.info(f"Sentiment distribution: Negative: {sentiment_counts.get(0, 0)}, Positive: {sentiment_counts.get(1, 0)}")
        elif len(unique_classes) == 3:
            logger.info(f"Sentiment distribution: Negative: {sentiment_counts.get(0, 0)}, Neutral: {sentiment_counts.get(1, 0)}, Positive: {sentiment_counts.get(2, 0)}")
        else:
            logger.info(f"Sentiment distribution: {dict(sentiment_counts)}")
        
        return processed_df[['text', 'sentiment']]
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        # Clean and preprocess the data using the main preprocessing method
        return self.preprocess_data(df)
    
    def convert_sentiment_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        # Convert sentiment labels - this is already handled in preprocess_data
        # Return as-is since cleaning already handled sentiment conversion
        return df
    
    def split_data(self, df: pd.DataFrame, test_size: float = None, random_state: int = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        # Split dataset into training and testing sets
        test_size = test_size or Config.TEST_SIZE
        random_state = random_state or Config.RANDOM_STATE
        logger.info(f"Splitting data into train ({1-test_size:.1%}) and test ({test_size:.1%}) sets...")
        
        # Stratified split to maintain sentiment distribution
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=df['sentiment']
        )
        
        # Reset indices
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        
        logger.info(f"Training set: {len(train_df)} samples")
        logger.info(f"Test set: {len(test_df)} samples")
        
        return train_df, test_df
    
    def load_and_split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        # Load dataset and split into train, validation, and test sets
        logger.info("Loading and splitting dataset...")
        
        # Load the main dataset
        try:
            df = self.load_dataset()
        except FileNotFoundError:
            logger.error("Dataset file not found. Please ensure the file exists in the data directory.")
            raise
        
        # Clean and preprocess the data
        df = self.clean_data(df)
        df = self.convert_sentiment_labels(df)
        
        logger.info(f"Final dataset size: {len(df)} samples")
        logger.info(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")
        
        # Split into train (80%), validation (10%), test (10%)
        from sklearn.model_selection import train_test_split
        
        # First split: separate test set (10%)
        train_val_df, test_df = train_test_split(
            df, test_size=0.1, random_state=42, stratify=df['sentiment']
        )
        
        # Second split: separate train (80%) and validation (10%) from remaining 90%
        train_df, val_df = train_test_split(
            train_val_df, test_size=0.111, random_state=42, stratify=train_val_df['sentiment']  # 0.111 * 0.9 ≈ 0.1
        )
        
        logger.info(f"Data split - Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def load_test_dataset(self) -> pd.DataFrame:
        # Load test dataset from test.csv
        test_file = os.path.join(self.data_path, 'test.csv')
        if os.path.exists(test_file):
            try:
                logger.info(f"Loading test dataset from {test_file}")
                # Try different encodings to handle encoding issues
                try:
                    return pd.read_csv(test_file, encoding='utf-8')
                except UnicodeDecodeError:
                    try:
                        return pd.read_csv(test_file, encoding='latin-1')
                    except UnicodeDecodeError:
                        return pd.read_csv(test_file, encoding='cp1252')
            except Exception as e:
                logger.error(f"Failed to load {test_file}: {str(e)}")
                return None
        return None