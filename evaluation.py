# Evaluation module for transformer sentiment analysis
# Handles model evaluation, predictions, and performance metrics

import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from torch.utils.data import DataLoader
from tqdm import tqdm
import logging
from typing import List, Tuple, Dict, Optional
from config import Config

logger = logging.getLogger(__name__)

class ModelEvaluator:
    # Handles evaluation and prediction for transformer sentiment analysis model
    
    def __init__(self, transformer_model, device: torch.device):
        # Initialize model evaluator
        self.transformer_model = transformer_model
        self.device = device
        self.model = transformer_model.get_model_for_evaluation()
        
    def predict(self, test_dataset, batch_size: int = None) -> Tuple[List[int], List[float]]:
        # Make predictions on test dataset
        batch_size = batch_size or Config.BATCH_SIZE
        logger.info("Making predictions on test dataset...")
        
        # Create data loader
        test_dataloader = self.transformer_model.create_dataloader(
            test_dataset, batch_size=batch_size, shuffle=False
        )
        
        self.model.eval()
        predictions = []
        probabilities = []
        
        # Create progress bar
        pred_progress = tqdm(test_dataloader, desc="Predicting", leave=False)
        
        with torch.no_grad():
            for batch in pred_progress:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                logits = outputs.logits
                
                # Apply softmax to get probabilities
                probs = torch.softmax(logits, dim=-1)
                
                # Get predictions and confidence scores
                confidence, predicted = torch.max(probs, dim=-1)
                
                predictions.extend(predicted.cpu().numpy())
                probabilities.extend(confidence.cpu().numpy())
        
        logger.info(f"Predictions completed for {len(predictions)} samples")
        
        return predictions, probabilities
    
    def predict_single(self, text: str) -> Tuple[int, float]:
        # Make prediction for single text sample
        return self.transformer_model.predict_single(text)
    
    def evaluate_model(self, test_dataset, test_labels: List[int], batch_size: int = None) -> Dict:
        # Comprehensive model evaluation
        batch_size = batch_size or Config.BATCH_SIZE
        logger.info("Starting comprehensive model evaluation...")
        
        # Get predictions
        predictions, probabilities = self.predict(test_dataset, batch_size)
        
        # Calculate basic metrics
        accuracy = accuracy_score(test_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, predictions, average='weighted'
        )
        
        # Calculate per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
            test_labels, predictions, average=None
        )
        
        # Confusion matrix
        cm = confusion_matrix(test_labels, predictions)
        
        # Determine class names based on actual unique labels in the data
        num_unique_classes = len(set(test_labels))
        if num_unique_classes == 2:
            class_names = ['Negative', 'Positive']
        else:
            class_names = ['Negative', 'Neutral', 'Positive']

        # Classification report
        report = classification_report(
            test_labels, predictions, 
            target_names=class_names[:num_unique_classes], 
            digits=4,
            output_dict=True
        )
        
        # Calculate confidence statistics
        confidence_stats = self._calculate_confidence_stats(probabilities, predictions, test_labels)

        # Build per-class metrics dynamically
        per_class_metrics = {}
        for i, name in enumerate(class_names[:len(precision_per_class)]):
            per_class_metrics[name.lower()] = {
                'precision': precision_per_class[i],
                'recall': recall_per_class[i],
                'f1_score': f1_per_class[i],
                'support': support[i]
            }
        
        evaluation_results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'confidence_stats': confidence_stats,
            'total_samples': len(test_labels)
        }
        
        # Log key metrics
        logger.info(f"Evaluation Results:")
        logger.info(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        logger.info(f"  Average Confidence: {confidence_stats['mean']:.4f}")
        
        return evaluation_results
    
    def _calculate_confidence_stats(self, probabilities: List[float], 
                                  predictions: List[int], 
                                  true_labels: List[int]) -> Dict:
        # Calculate confidence statistics
        probs_array = np.array(probabilities)
        
        # Overall confidence stats
        confidence_stats = {
            'mean': float(np.mean(probs_array)),
            'median': float(np.median(probs_array)),
            'std': float(np.std(probs_array)),
            'min': float(np.min(probs_array)),
            'max': float(np.max(probs_array))
        }
        
        # Confidence for correct vs incorrect predictions
        correct_mask = np.array(predictions) == np.array(true_labels)
        
        if np.sum(correct_mask) > 0:
            confidence_stats['correct_predictions'] = {
                'mean': float(np.mean(probs_array[correct_mask])),
                'count': int(np.sum(correct_mask))
            }
        
        if np.sum(~correct_mask) > 0:
            confidence_stats['incorrect_predictions'] = {
                'mean': float(np.mean(probs_array[~correct_mask])),
                'count': int(np.sum(~correct_mask))
            }
        
        return confidence_stats
    
    def predict_with_confidence_threshold(self, test_dataset, confidence_threshold: float = 0.8, 
                                        batch_size: int = None) -> Dict:
        # Make predictions with confidence threshold
        batch_size = batch_size or Config.BATCH_SIZE
        logger.info(f"Making predictions with confidence threshold: {confidence_threshold}")
        
        predictions, probabilities = self.predict(test_dataset, batch_size)
        
        # Filter by confidence threshold
        high_confidence_mask = np.array(probabilities) >= confidence_threshold
        
        filtered_results = {
            'total_samples': len(predictions),
            'high_confidence_samples': int(np.sum(high_confidence_mask)),
            'low_confidence_samples': int(np.sum(~high_confidence_mask)),
            'coverage': float(np.mean(high_confidence_mask)),
            'predictions': {
                'all': predictions,
                'high_confidence': [pred for i, pred in enumerate(predictions) if high_confidence_mask[i]],
                'low_confidence': [pred for i, pred in enumerate(predictions) if not high_confidence_mask[i]]
            },
            'probabilities': {
                'all': probabilities,
                'high_confidence': [prob for i, prob in enumerate(probabilities) if high_confidence_mask[i]],
                'low_confidence': [prob for i, prob in enumerate(probabilities) if not high_confidence_mask[i]]
            }
        }
        
        logger.info(f"Coverage at threshold {confidence_threshold}: {filtered_results['coverage']:.2%}")
        
        return filtered_results
    
    def analyze_errors(self, test_texts: List[str], test_labels: List[int], 
                      predictions: List[int], probabilities: List[float], 
                      num_examples: int = 10) -> Dict:
        # Analyze prediction errors to understand model weaknesses
        logger.info("Analyzing prediction errors...")
        
        errors = []
        
        label_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

        for i, (text, true_label, pred_label, confidence) in enumerate(
            zip(test_texts, test_labels, predictions, probabilities)
        ):
            if true_label != pred_label:
                errors.append({
                    'index': i,
                    'text': text,
                    'true_label': true_label,
                    'predicted_label': pred_label,
                    'confidence': confidence,
                    'error_type': f"True: {label_names.get(true_label, true_label)}, "
                                 f"Predicted: {label_names.get(pred_label, pred_label)}"
                })

        # Sort errors by confidence (most confident errors first)
        errors.sort(key=lambda x: x['confidence'], reverse=True)

        # Categorize misclassifications by true class
        false_positives = [e for e in errors if e['true_label'] == 0]
        false_negatives = [e for e in errors if e['predicted_label'] == 0 and e['true_label'] != 0]
        
        error_analysis = {
            'total_errors': len(errors),
            'error_rate': len(errors) / len(test_labels),
            'false_positives': {
                'count': len(false_positives),
                'examples': false_positives[:num_examples]
            },
            'false_negatives': {
                'count': len(false_negatives),
                'examples': false_negatives[:num_examples]
            },
            'most_confident_errors': errors[:num_examples]
        }
        
        logger.info(f"Error Analysis:")
        logger.info(f"  Total errors: {len(errors)} ({error_analysis['error_rate']:.2%})")
        logger.info(f"  False positives: {len(false_positives)}")
        logger.info(f"  False negatives: {len(false_negatives)}")
        
        return error_analysis
    
    def save_predictions(self, test_texts: List[str], predictions: List[int], 
                        probabilities: List[float], save_path: str):
        # Save predictions to CSV file
        import pandas as pd
        
        label_names = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
        results_df = pd.DataFrame({
            'text': test_texts,
            'predicted_sentiment': [label_names.get(p, str(p)) for p in predictions],
            'confidence': probabilities,
            'predicted_label': predictions
        })
        
        results_df.to_csv(save_path, index=False)
        logger.info(f"Predictions saved to {save_path}")
    
    def create_evaluation_report(self, evaluation_results: Dict, save_path: str = None) -> str:
        # Create comprehensive evaluation report
        report_lines = []
        
        report_lines.append("BERT SENTIMENT ANALYSIS - EVALUATION REPORT")
        report_lines.append("=" * 60)
        report_lines.append("")
        
        # Overall metrics
        report_lines.append("OVERALL PERFORMANCE METRICS")
        report_lines.append("-" * 30)
        report_lines.append(f"Accuracy: {evaluation_results['accuracy']:.4f} ({evaluation_results['accuracy']*100:.2f}%)")
        report_lines.append(f"Precision: {evaluation_results['precision']:.4f}")
        report_lines.append(f"Recall: {evaluation_results['recall']:.4f}")
        report_lines.append(f"F1-Score: {evaluation_results['f1_score']:.4f}")
        report_lines.append(f"Total Samples: {evaluation_results['total_samples']}")
        report_lines.append("")
        
        # Per-class metrics
        report_lines.append("PER-CLASS PERFORMANCE")
        report_lines.append("-" * 30)
        for sentiment, metrics in evaluation_results['per_class_metrics'].items():
            report_lines.append(f"{sentiment.title()} Sentiment:")
            report_lines.append(f"  Precision: {metrics['precision']:.4f}")
            report_lines.append(f"  Recall: {metrics['recall']:.4f}")
            report_lines.append(f"  F1-Score: {metrics['f1_score']:.4f}")
            report_lines.append(f"  Support: {metrics['support']}")
            report_lines.append("")
        
        # Confidence statistics
        report_lines.append("CONFIDENCE STATISTICS")
        report_lines.append("-" * 30)
        conf_stats = evaluation_results['confidence_stats']
        report_lines.append(f"Mean Confidence: {conf_stats['mean']:.4f}")
        report_lines.append(f"Median Confidence: {conf_stats['median']:.4f}")
        report_lines.append(f"Confidence Std: {conf_stats['std']:.4f}")
        report_lines.append(f"Min Confidence: {conf_stats['min']:.4f}")
        report_lines.append(f"Max Confidence: {conf_stats['max']:.4f}")
        
        if 'correct_predictions' in conf_stats:
            report_lines.append(f"Mean Confidence (Correct): {conf_stats['correct_predictions']['mean']:.4f}")
        if 'incorrect_predictions' in conf_stats:
            report_lines.append(f"Mean Confidence (Incorrect): {conf_stats['incorrect_predictions']['mean']:.4f}")
        
        report_lines.append("")
        
        # Confusion matrix
        report_lines.append("CONFUSION MATRIX")
        report_lines.append("-" * 30)
        cm = evaluation_results['confusion_matrix']
        num_cm_classes = len(cm)
        if num_cm_classes == 2:
            cm_labels = ['Neg', 'Pos']
        else:
            cm_labels = ['Neg', 'Neu', 'Pos']
        header = "               " + "  ".join(f"{l:>4}" for l in cm_labels)
        report_lines.append(f"               Predicted")
        report_lines.append(header)
        for i, row_label in enumerate(cm_labels):
            row = "  ".join(f"{cm[i][j]:4d}" for j in range(num_cm_classes))
            report_lines.append(f"Actual {row_label:>3}    {row}")
        
        report_text = "\n".join(report_lines)
        
        # Save report if path provided
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Evaluation report saved to {save_path}")
        
        return report_text