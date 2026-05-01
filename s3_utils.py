# S3 utility functions for data loading and model saving
# Handles all S3 operations for sentiment analysis pipeline

import boto3
import os
import logging
from typing import List, Optional
from botocore.exceptions import ClientError, NoCredentialsError
from config import Config

logger = logging.getLogger(__name__)

class S3Handler:
    # Handles S3 operations for data and model management
    
    def __init__(self, bucket_name: str = None):
        self.bucket_name = bucket_name or Config.S3_BUCKET_NAME
        try:
            self.s3_client = boto3.client('s3')
            
            # Check credentials
            sts_client = boto3.client('sts')
            identity = sts_client.get_caller_identity()
            logger.info(f"S3 client initialized for bucket: {self.bucket_name}")
            logger.info(f"Using AWS identity: {identity.get('Arn', 'Unknown')}")
            
        except NoCredentialsError:
            logger.error("AWS credentials not found. Please configure AWS credentials.")
            raise
    
    def download_data_files(self, local_data_dir: str) -> bool:
        # Download single dataset file from S3
        os.makedirs(local_data_dir, exist_ok=True)
        
        # First, list bucket contents to see what's available
        logger.info(f"Checking S3 bucket contents in {self.bucket_name}...")
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=Config.S3_DATA_PREFIX
            )
            
            if 'Contents' in response:
                logger.info(f"Found {len(response['Contents'])} objects with prefix '{Config.S3_DATA_PREFIX}':")
                for obj in response['Contents'][:10]:  # Show first 10 objects
                    logger.info(f"  - {obj['Key']}")
            else:
                logger.warning(f"No objects found with prefix '{Config.S3_DATA_PREFIX}'")
                return False
        except Exception as e:
            logger.error(f"Failed to list S3 bucket contents: {e}")
            return False
        
        # Try to download the dataset file
        dataset_file = 'sentiment_analysis_dataset.csv'
        s3_key = f"{Config.S3_DATA_PREFIX}{dataset_file}"
        local_path = os.path.join(local_data_dir, dataset_file)
        
        try:
            logger.info(f"Downloading {s3_key} from S3...")
            self.s3_client.download_file(self.bucket_name, s3_key, local_path)
            logger.info(f"Successfully downloaded {dataset_file}")
            return True
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '403':
                logger.error(f"Access denied to {s3_key}. Please check your AWS permissions.")
            elif error_code == '404':
                logger.error(f"File not found: {s3_key}. Please verify the file path.")
            else:
                logger.error(f"Failed to download {dataset_file}: {e}")
            return False
    
    def upload_model_artifacts(self, local_model_dir: str, model_name: str) -> bool:
        # Upload trained model and artifacts to S3
        success = True
        
        # Upload model file
        model_file = f"{model_name}.pt"
        local_model_path = os.path.join(local_model_dir, model_file)
        s3_model_key = f"{Config.S3_MODEL_PREFIX}{model_file}"
        
        if os.path.exists(local_model_path):
            try:
                logger.info(f"Uploading model {model_file} to S3...")
                self.s3_client.upload_file(local_model_path, self.bucket_name, s3_model_key)
                logger.info(f"Successfully uploaded {model_file}")
            except ClientError as e:
                logger.error(f"Failed to upload {model_file}: {e}")
                success = False
        
        return success
    
    def upload_results(self, local_results_dir: str) -> bool:
        # Upload training logs, metrics, and other artifacts to S3
        success = True
        
        # Metrics and reports are written to the results directory
        result_files = [
            'training_metrics.txt',
            'classification_report.txt'
        ]
        
        for file_name in result_files:
            local_path = os.path.join(local_results_dir, file_name)
            if os.path.exists(local_path):
                s3_key = f"{Config.S3_RESULTS_PREFIX}{file_name}"
                try:
                    logger.info(f"Uploading {file_name} to S3...")
                    self.s3_client.upload_file(local_path, self.bucket_name, s3_key)
                    logger.info(f"Successfully uploaded {file_name}")
                except ClientError as e:
                    logger.error(f"Failed to upload {file_name}: {e}")
                    success = False
        
        # Log file is written to the results directory (co-located with other artifacts)
        log_file = os.path.join(local_results_dir, 'sentiment_analysis.log')
        if os.path.exists(log_file):
            s3_key = f"{Config.S3_RESULTS_PREFIX}sentiment_analysis.log"
            try:
                logger.info("Uploading sentiment_analysis.log to S3...")
                self.s3_client.upload_file(log_file, self.bucket_name, s3_key)
                logger.info("Successfully uploaded sentiment_analysis.log")
            except ClientError as e:
                logger.error(f"Failed to upload sentiment_analysis.log: {e}")
                success = False
        
        return success
    
    def list_bucket_contents(self, prefix: str = '') -> List[str]:
        # List contents of S3 bucket with optional prefix
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix
            )
            
            if 'Contents' in response:
                return [obj['Key'] for obj in response['Contents']]
            else:
                return []
        except ClientError as e:
            logger.error(f"Failed to list bucket contents: {e}")
            return []
