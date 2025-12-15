# ============================================================
# evaluator.py
# ============================================================

from typing import Dict, List, Tuple
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    top_k_accuracy_score
)
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from lightgbm import LGBMClassifier
from tqdm import tqdm

from config import Metrics


class Evaluator:
    """Handles model evaluation and prediction."""

    def __init__(
            self,
            model: LGBMClassifier,
            label_encoder: LabelEncoder,
            mlb_drugs: MultiLabelBinarizer,
            top_k: int = 5,
            prob_threshold: float = 0.001
    ):
        """
        Initialize evaluator.

        Args:
            model: Trained model
            label_encoder: Fitted LabelEncoder for diagnoses
            mlb_drugs: Fitted MultiLabelBinarizer for drugs
            top_k: Number of top predictions to return
            prob_threshold: Probability threshold for predictions
        """
        self.model = model
        self.le = label_encoder
        self.mlb = mlb_drugs
        self.top_k = top_k
        self.prob_threshold = prob_threshold

        # DEBUG: verify class alignment once at initialization
        model_classes = self.model.classes_
        encoder_index_order = self.le.transform(self.le.classes_)
        print(
            "[Evaluator] class alignment:",
            np.array_equal(model_classes, encoder_index_order),
        )
        if not np.array_equal(model_classes, encoder_index_order):
            print("  model.classes_:", model_classes)
            print("  le.classes_:", self.le.classes_)
            print("  le.transform(le.classes_):", encoder_index_order)

    def predict_top_k(
            self,
            X: csr_matrix
    ) -> Tuple[np.ndarray, np.ndarray, List[List[Dict]]]:
        """
        Generate top-K predictions with probabilities.

        Args:
            X: Feature matrix

        Returns:
            y_pred: Top-1 predictions
            y_proba: Full probability matrix
            top_k_preds: List of dicts with top-k predictions and probabilities
        """
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)

        # Generate top-k predictions
        n_samples = X.shape[0]
        top_k_preds = []

        for i in tqdm(range(n_samples), desc="  Generating predictions", leave=False):
            top_k_indices = np.argsort(y_proba[i])[-self.top_k:][::-1]

            sample_preds = []
            for rank, idx in enumerate(top_k_indices, 1):
                prob = y_proba[i][idx]
                sample_preds.append({
                    'rank': rank,
                    'diagnosis': self.le.inverse_transform([idx])[0],
                    'probability': prob,
                    'above_threshold': prob >= self.prob_threshold
                })

            top_k_preds.append(sample_preds)

        return y_pred, y_proba, top_k_preds

    def evaluate(
            self,
            X: csr_matrix,
            y_true: np.ndarray,
            dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate model on a dataset.

        Args:
            X: Feature matrix
            y_true: True labels
            dataset_name: Name of dataset (for logging)

        Returns:
            Dictionary of evaluation metrics
        """
        y_pred, y_proba, _ = self.predict_top_k(X)

        return {
            Metrics.ACCURACY.value: accuracy_score(y_true, y_pred),
            Metrics.BALANCED_ACCURACY.value: balanced_accuracy_score(y_true, y_pred),
            Metrics.TOP_K_ACC.value: top_k_accuracy_score(
                y_true, y_proba, k=self.top_k
            ),
            Metrics.F1_MACRO.value: f1_score(y_true, y_pred, average='macro', zero_division=0),
            Metrics.F1_WEIGHTED.value: f1_score(y_true, y_pred, average='weighted', zero_division=0),
            Metrics.PRECISION_MACRO.value: precision_score(
                y_true, y_pred, average='macro', zero_division=0
            ),
            Metrics.RECALL_MACRO.value: recall_score(
                y_true, y_pred, average='macro', zero_division=0
            )
        }

    def evaluate_multi_diagnosis(
            self,
            X: csr_matrix,
            y_true_lists: List[List[str]],
            dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate on multi-diagnosis samples.

        Args:
            X: Feature matrix
            y_true_lists: List of lists containing true diagnosis strings
            dataset_name: Name of dataset

        Returns:
            Dictionary of evaluation metrics
        """
        _, y_proba, top_k_preds = self.predict_top_k(X)

        recall_any = 0  # At least one true diagnosis in predictions
        recall_all = 0  # All true diagnoses in predictions
        total_true_diag = 0
        total_pred_diag = 0

        for i, true_diags in enumerate(tqdm(
                y_true_lists,
                desc="  Evaluating multi-diagnosis",
                leave=False
        )):
            if len(true_diags) == 0:
                continue

            # Get predictions above threshold
            pred_diags = [
                pred['diagnosis']
                for pred in top_k_preds[i]
                if pred['above_threshold']
            ]

            # Check matches
            true_set = set(true_diags)
            pred_set = set(pred_diags)

            if len(true_set & pred_set) > 0:
                recall_any += 1

            if true_set.issubset(pred_set):
                recall_all += 1

            total_true_diag += len(true_diags)
            total_pred_diag += len(pred_diags)

        n_samples = len([y for y in y_true_lists if len(y) > 0])

        return {
            Metrics.RECALL_ANY.value: recall_any / n_samples if n_samples > 0 else 0,
            Metrics.RECALL_ALL.value: recall_all / n_samples if n_samples > 0 else 0,
            Metrics.AVG_TRUE_DIAG.value: total_true_diag / n_samples if n_samples > 0 else 0,
            Metrics.AVG_PRED_DIAG.value: total_pred_diag / n_samples if n_samples > 0 else 0
        }

    def get_confusion_matrix(
            self,
            X: csr_matrix,
            y_true: np.ndarray
    ) -> np.ndarray:
        """
        Generate confusion matrix.

        Args:
            X: Feature matrix
            y_true: True labels

        Returns:
            Confusion matrix
        """
        y_pred = self.model.predict(X)
        return confusion_matrix(y_true, y_pred)

    def analyze_errors(
            self,
            X: csr_matrix,
            y_true: np.ndarray,
            n_examples: int = 10
    ) -> List[Dict]:
        """
        Analyze misclassifications.

        Args:
            X: Feature matrix
            y_true: True labels
            n_examples: Number of error examples to return

        Returns:
            List of error analysis dictionaries
        """
        y_pred, y_proba, top_k_preds = self.predict_top_k(X)

        errors = []
        error_indices = np.where(y_pred != y_true)[0]

        for idx in error_indices[:n_examples]:
            # Get drugs for this sample
            drug_indices = X[idx].toarray()[0].nonzero()[0]
            drugs = [self.mlb.classes_[i] for i in drug_indices]

            errors.append({
                'index': int(idx),
                'drugs': drugs,
                'true_diagnosis': self.le.inverse_transform([y_true[idx]])[0],
                'predicted_diagnosis': self.le.inverse_transform([y_pred[idx]])[0],
                'confidence': float(y_proba[idx].max()),
                'top_k_predictions': top_k_preds[idx]
            })

        return errors