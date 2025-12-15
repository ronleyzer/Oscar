# ============================================================
# model_trainer.py
# ============================================================

from typing import Dict, Optional
import numpy as np
from scipy.sparse import csr_matrix
from lightgbm import LGBMClassifier, log_evaluation
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from lightgbm import early_stopping

from config import Metrics, ModelParams, Config


class ModelTrainer:
    """Handles model training with cross-validation."""

    def __init__(
            self,
            n_estimators: int = ModelParams.N_ESTIMATORS.value,
            max_depth: int = ModelParams.MAX_DEPTH.value,
            learning_rate: float = ModelParams.LEARNING_RATE.value,
            min_child_samples: int = ModelParams.MIN_CHILD_SAMPLES.value,
            num_leaves: int = ModelParams.NUM_LEAVES.value,
            subsample: float = ModelParams.SUBSAMPLE.value,
            colsample_bytree: float = ModelParams.COLSAMPLE_BYTREE.value,
            reg_alpha: float = ModelParams.REG_ALPHA.value,
            reg_lambda: float = ModelParams.REG_LAMBDA.value,
            random_state: int = 42,
            n_jobs: int = -1
    ):
        """
        Initialize model with hyperparameters designed to prevent overfitting.

        Args:
            n_estimators: Number of boosting iterations
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            min_child_samples: Minimum samples per leaf
            num_leaves: Maximum leaves per tree
            subsample: Row sampling ratio
            colsample_bytree: Column sampling ratio
            reg_alpha: L1 regularization
            reg_lambda: L2 regularization
            random_state: Random seed
            n_jobs: Number of parallel jobs
        """
        self.model = LGBMClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_child_samples=min_child_samples,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            class_weight='balanced',
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1
        )

    def train_with_cv(
            self,
            X: csr_matrix,
            y: np.ndarray,
            cv_folds: int = 5
    ) -> Dict[str, float]:
        """
        Train model with cross-validation.

        Args:
            X: Training features
            y: Training labels
            cv_folds: Number of CV folds

        Returns:
            Dictionary with mean and std of CV scores
        """
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=Config.RANDOM_STATE.value)

        # Run CV with progress bar
        scores = []
        for train_idx, val_idx in tqdm(
                cv.split(X, y),
                total=cv_folds,
                desc="  Cross-validation",
                leave=False
        ):
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]

            self.model.fit(X_train_fold, y_train_fold)
            score = self.model.score(X_val_fold, y_val_fold)
            scores.append(score)

        return {
            Metrics.ACCURACY.value: np.mean(scores),
            Metrics.STD.value: np.std(scores)
        }

    def fit(self, X: csr_matrix, y: np.ndarray) -> None:
        """
        Fit final model on all training data.

        Args:
            X: Training features
            y: Training labels
        """
        self.model.fit(X, y)