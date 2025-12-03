"""
Logging utilities for training and evaluation.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    format_str: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger with console and optional file output.
    
    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        format_str: Custom format string (optional)
    
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Default format
    if format_str is None:
        format_str = '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s'
    
    formatter = logging.Formatter(format_str, datefmt='%Y-%m-%d %H:%M:%S')
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def log_metrics(
    logger: logging.Logger,
    metrics: Dict[str, float],
    prefix: str = '',
    step: Optional[int] = None
) -> None:
    """
    Log metrics in a formatted way.
    
    Args:
        logger: Logger instance
        metrics: Dictionary of metric names and values
        prefix: Prefix for log message (e.g., 'Train', 'Val')
        step: Current step/epoch number (optional)
    """
    # Build message
    if step is not None:
        msg = f"{prefix} Step {step}: "
    else:
        msg = f"{prefix}: " if prefix else ""
    
    # Format metrics
    metric_strs = [f"{k}={v:.4f}" for k, v in metrics.items()]
    msg += ", ".join(metric_strs)
    
    logger.info(msg)


def log_config(logger: logging.Logger, config: Dict[str, Any], indent: int = 0) -> None:
    """
    Log configuration in a readable format.
    
    Args:
        logger: Logger instance
        config: Configuration dictionary
        indent: Indentation level
    """
    for key, value in config.items():
        if isinstance(value, dict):
            logger.info("  " * indent + f"{key}:")
            log_config(logger, value, indent + 1)
        else:
            logger.info("  " * indent + f"{key}: {value}")


class MetricsLogger:
    """
    Helper class for logging and tracking metrics over time.
    """
    
    def __init__(self, log_file: str):
        """
        Args:
            log_file: Path to CSV log file
        """
        self.log_file = log_file
        self.metrics_history = []
        
        # Create directory
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    def log(self, step: int, metrics: Dict[str, float]) -> None:
        """
        Log metrics for a step.
        
        Args:
            step: Step/epoch number
            metrics: Dictionary of metrics
        """
        entry = {'step': step, **metrics}
        self.metrics_history.append(entry)
    
    def save(self) -> None:
        """
        Save metrics history to CSV file.
        """
        if not self.metrics_history:
            return
        
        import csv
        
        # Get all unique keys
        keys = ['step'] + sorted(set(k for entry in self.metrics_history for k in entry.keys() if k != 'step'))
        
        # Write CSV
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.metrics_history)
        
        print(f"✅ Metrics saved to {self.log_file}")
    
    def get_best(self, metric_name: str, mode: str = 'min') -> Dict[str, Any]:
        """
        Get the best entry for a specific metric.
        
        Args:
            metric_name: Name of metric to optimize
            mode: 'min' or 'max'
        
        Returns:
            Dictionary containing best entry
        """
        if not self.metrics_history:
            return {}
        
        # Filter entries that have the metric
        valid_entries = [e for e in self.metrics_history if metric_name in e]
        
        if not valid_entries:
            return {}
        
        if mode == 'min':
            return min(valid_entries, key=lambda x: x[metric_name])
        else:
            return max(valid_entries, key=lambda x: x[metric_name])


class TensorBoardLogger:
    """
    Optional TensorBoard logging wrapper.
    """
    
    def __init__(self, log_dir: str, enabled: bool = True):
        """
        Args:
            log_dir: Directory for TensorBoard logs
            enabled: Whether to enable TensorBoard logging
        """
        self.enabled = enabled
        self.writer = None
        
        if self.enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir)
                print(f"✅ TensorBoard logging enabled: {log_dir}")
            except ImportError:
                print("⚠️  TensorBoard not available. Install with: pip install tensorboard")
                self.enabled = False
    
    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a scalar value."""
        if self.enabled and self.writer is not None:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int) -> None:
        """Log multiple scalars."""
        if self.enabled and self.writer is not None:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_image(self, tag: str, image, step: int) -> None:
        """Log an image."""
        if self.enabled and self.writer is not None:
            self.writer.add_image(tag, image, step)
    
    def close(self) -> None:
        """Close the logger."""
        if self.enabled and self.writer is not None:
            self.writer.close()


if __name__ == '__main__':
    # Test logging utilities
    import tempfile
    
    print("Testing logging utilities...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test logger setup
        log_file = os.path.join(tmpdir, 'test.log')
        logger = setup_logger('test_logger', log_file)
        
        logger.info("Test message")
        logger.warning("Test warning")
        
        # Test metrics logging
        metrics = {'loss': 0.5, 'accuracy': 0.95}
        log_metrics(logger, metrics, prefix='Train', step=10)
        
        # Test config logging
        config = {
            'model': {'hidden_dim': 256, 'num_layers': 4},
            'training': {'lr': 0.001, 'batch_size': 32}
        }
        log_config(logger, config)
        
        # Test metrics logger
        metrics_log_file = os.path.join(tmpdir, 'metrics.csv')
        metrics_logger = MetricsLogger(metrics_log_file)
        
        for step in range(5):
            metrics_logger.log(step, {'loss': 0.5 - step * 0.1, 'accuracy': 0.8 + step * 0.04})
        
        metrics_logger.save()
        
        best = metrics_logger.get_best('loss', mode='min')
        print(f"Best loss: {best}")
        
        # Test TensorBoard logger
        tb_logger = TensorBoardLogger(os.path.join(tmpdir, 'tb_logs'), enabled=True)
        tb_logger.log_scalar('test/loss', 0.5, 0)
        tb_logger.close()
        
        print("✅ All logging tests passed!")
