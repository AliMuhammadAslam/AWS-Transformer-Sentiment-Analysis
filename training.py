# Training module for transformer sentiment analysis
# Handles model training, optimization, and loss tracking

import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
import copy
import numpy as np
from tqdm import tqdm
import time
import logging
from typing import List, Dict, Optional
from config import Config

# Mixed precision scaler — only active when GPU is available
scaler = torch.cuda.amp.GradScaler(enabled=Config.USE_MIXED_PRECISION)

class EarlyStopping:
    # Monitor training progress and stop when improvement plateaus
    def __init__(self, patience: int = None, min_delta: float = None):
        self.patience = patience or Config.EARLY_STOPPING_PATIENCE
        self.min_delta = min_delta or Config.EARLY_STOPPING_MIN_DELTA
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        # Check if training should stop based on validation loss
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                
        return self.early_stop

logger = logging.getLogger(__name__)

class ModelTrainer:
    # Handles training of transformer sentiment classification model
    
    def __init__(self, transformer_model, device: torch.device):
        # Initialize model trainer
        self.transformer_model = transformer_model
        self.device = device
        self.model = transformer_model.get_model_for_training()
        
        # Training history tracking
        self.training_history = {
            'train_losses': [],
            'epoch_times': [],
            'learning_rates': []
        }
        
    def setup_optimizer_and_scheduler(self, train_dataloader, learning_rate: float = None, 
                                    epochs: int = None, 
                                    warmup_steps: int = None) -> tuple:
        # Setup optimizer and learning rate scheduler
        learning_rate = learning_rate or Config.LEARNING_RATE
        epochs = epochs or Config.EPOCHS
        # Calculate total training steps
        total_steps = len(train_dataloader) * epochs
        
        # Set default warmup steps to config ratio of total steps
        if warmup_steps is None:
            warmup_steps = int(Config.WARMUP_RATIO * total_steps)
        
        logger.info(f"Total training steps: {total_steps}")
        logger.info(f"Warmup steps: {warmup_steps}")
        
        # Create optimizer with weight decay for better generalization
        optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=Config.WEIGHT_DECAY,
            eps=1e-8,
            betas=(0.9, 0.98)
        )
        
        # Create learning rate scheduler
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        return optimizer, scheduler
    
    def train_epoch(self, train_dataloader: DataLoader, optimizer, scheduler) -> float:
        # Train model for one epoch with mixed precision and gradient accumulation
        self.model.train()
        total_train_loss = 0
        accum_steps = Config.GRADIENT_ACCUMULATION_STEPS

        train_progress = tqdm(train_dataloader, desc="Training", leave=False)
        optimizer.zero_grad()

        for step, batch in enumerate(train_progress):
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)

            # Forward pass with optional mixed precision
            with torch.cuda.amp.autocast(enabled=Config.USE_MIXED_PRECISION):
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss / accum_steps

            total_train_loss += loss.item() * accum_steps

            # Backward pass via scaler (no-op scaling when mixed precision is off)
            scaler.scale(loss).backward()

            # Only update weights every accum_steps batches
            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_dataloader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            current_lr = scheduler.get_last_lr()[0]
            train_progress.set_postfix({
                'loss': f'{loss.item() * accum_steps:.4f}',
                'lr': f'{current_lr:.2e}'
            })

        avg_train_loss = total_train_loss / len(train_dataloader)
        return avg_train_loss
    
    def validate_epoch(self, val_dataloader: DataLoader) -> tuple:
        # Validate model for one epoch
        self.model.eval()
        total_eval_loss = 0
        total_predictions = []
        total_labels = []
        
        # Create progress bar for validation
        val_progress = tqdm(val_dataloader, desc="Validation", leave=False)
        
        with torch.no_grad():
            for batch in val_progress:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                total_eval_loss += loss.item()
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                total_predictions.extend(predictions.cpu().numpy())
                total_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                val_progress.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Calculate metrics
        avg_val_loss = total_eval_loss / len(val_dataloader)
        accuracy = np.mean(np.array(total_predictions) == np.array(total_labels))
        
        return avg_val_loss, accuracy
    
    def train(self, train_dataset, epochs: int = None, batch_size: int = None, 
              learning_rate: float = None, validation_split: float = None,
              val_dataset=None) -> List[float]:
        # Execute complete training pipeline with early stopping
        epochs = epochs or Config.EPOCHS
        batch_size = batch_size or Config.BATCH_SIZE
        learning_rate = learning_rate or Config.LEARNING_RATE
        validation_split = validation_split if validation_split is not None else Config.VALIDATION_SPLIT
        
        # Training configuration logging
        logger.info("Starting training process with early stopping...")
        logger.info(f"Training configuration:")
        logger.info(f"  - Epochs: {epochs}")
        logger.info(f"  - Batch size: {batch_size}")
        logger.info(f"  - Learning rate: {learning_rate}")
        logger.info(f"  - Validation split: {validation_split}")
        logger.info(f"  - Early stopping patience: {Config.EARLY_STOPPING_PATIENCE}")
        logger.info(f"  - Device: {self.device}")
        
        # Initialize early stopping
        early_stopping = EarlyStopping()
        
        # Use pre-split val_dataset if provided, otherwise do internal split
        if val_dataset is not None:
            train_dataloader = self.transformer_model.create_dataloader(
                train_dataset, batch_size=batch_size, shuffle=True
            )
            val_dataloader = self.transformer_model.create_dataloader(
                val_dataset, batch_size=batch_size, shuffle=False
            )
            logger.info(f"Using pre-split validation - Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
        elif validation_split > 0:
            total_size = len(train_dataset)
            val_size = int(validation_split * total_size)
            train_size = total_size - val_size
            
            train_subset, val_subset = torch.utils.data.random_split(
                train_dataset, [train_size, val_size]
            )
            
            train_dataloader = self.transformer_model.create_dataloader(
                train_subset, batch_size=batch_size, shuffle=True
            )
            val_dataloader = self.transformer_model.create_dataloader(
                val_subset, batch_size=batch_size, shuffle=False
            )
            
            logger.info(f"Training samples: {train_size}, Validation samples: {val_size}")
        else:
            train_dataloader = self.transformer_model.create_dataloader(
                train_dataset, batch_size=batch_size, shuffle=True
            )
            val_dataloader = None
            logger.info(f"Training samples: {len(train_dataset)}")
        
        # Setup optimizer and scheduler
        optimizer, scheduler = self.setup_optimizer_and_scheduler(
            train_dataloader, learning_rate, epochs
        )
        
        # Track best model performance
        best_val_accuracy = 0
        best_model_state = None
        
        # Training loop
        total_training_time = 0
        
        for epoch in range(epochs):
            logger.info(f"\nEpoch {epoch + 1}/{epochs}")
            logger.info("-" * 50)
            
            epoch_start_time = time.time()
            
            # Train for one epoch
            avg_train_loss = self.train_epoch(train_dataloader, optimizer, scheduler)
            
            # Validate if validation data is available
            if val_dataloader is not None:
                avg_val_loss, val_accuracy = self.validate_epoch(val_dataloader)
                
                logger.info(f"Training Loss: {avg_train_loss:.4f}")
                logger.info(f"Validation Loss: {avg_val_loss:.4f}")
                logger.info(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
                
                # Check early stopping
                if early_stopping(avg_val_loss):
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    logger.info(f"No improvement for {Config.EARLY_STOPPING_PATIENCE} evaluations")
                    break
                
                # Save best model
                if val_accuracy > best_val_accuracy:
                    best_val_accuracy = val_accuracy
                    best_model_state = copy.deepcopy(self.model.state_dict())
                    logger.info("New best model saved!")
            else:
                logger.info(f"Training Loss: {avg_train_loss:.4f}")
                
                # Use training loss for early stopping when no validation set
                if early_stopping(avg_train_loss):
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    logger.info(f"No improvement in training loss for {Config.EARLY_STOPPING_PATIENCE} epochs")
                    break
            
            epoch_time = time.time() - epoch_start_time
            total_training_time += epoch_time
            
            logger.info(f"Epoch completed in {epoch_time:.2f} seconds")
            
            # Store training history
            self.training_history['train_losses'].append(avg_train_loss)
            self.training_history['epoch_times'].append(epoch_time)
            self.training_history['learning_rates'].append(scheduler.get_last_lr()[0])
        
        # Load best model if validation was used
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info(f"Loaded best model with validation accuracy: {best_val_accuracy:.4f}")
        
        actual_epochs = len(self.training_history['train_losses'])
        logger.info(f"\nTraining completed!")
        logger.info(f"Total training time: {total_training_time:.2f} seconds")
        logger.info(f"Average time per epoch: {total_training_time/actual_epochs:.2f} seconds")
        
        return self.training_history['train_losses']
    
    def save_training_history(self, save_path: str):
        # Save training history to file
        import json
        
        # Convert numpy types to native Python types for JSON serialization
        history = {}
        for key, value in self.training_history.items():
            if isinstance(value, list):
                history[key] = [float(x) if isinstance(x, (np.float32, np.float64)) else x for x in value]
            else:
                history[key] = value
        
        with open(save_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        logger.info(f"Training history saved to {save_path}")
    
    def get_training_summary(self) -> dict:
        # Get training process summary
        if not self.training_history['train_losses']:
            return {"message": "No training history available"}
        
        train_losses = self.training_history['train_losses']
        epoch_times = self.training_history['epoch_times']
        
        return {
            'total_epochs': len(train_losses),
            'initial_loss': train_losses[0],
            'final_loss': train_losses[-1],
            'loss_improvement': train_losses[0] - train_losses[-1],
            'loss_improvement_percentage': ((train_losses[0] - train_losses[-1]) / train_losses[0]) * 100,
            'total_training_time': sum(epoch_times),
            'average_epoch_time': np.mean(epoch_times),
            'fastest_epoch_time': min(epoch_times),
            'slowest_epoch_time': max(epoch_times)
        }