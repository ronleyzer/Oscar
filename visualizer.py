# ============================================================
# visualizer.py
# ============================================================

from typing import Dict, Optional, List
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from lightgbm import LGBMClassifier
from tqdm import tqdm

from config import Metrics, FileNames
from evaluator import Evaluator


class Visualizer:
    """Handles all visualization tasks."""

    def __init__(
            self,
            model: LGBMClassifier,
            label_encoder: LabelEncoder,
            mlb_drugs: MultiLabelBinarizer,
            train_results: Dict[str, float],
            test_results: Dict[str, float],
            multi_results: Optional[Dict[str, float]],
            output_dir: Path
    ):
        """
        Initialize visualizer.

        Args:
            model: Trained model
            label_encoder: Fitted LabelEncoder
            mlb_drugs: Fitted MultiLabelBinarizer
            train_results: Training set results
            test_results: Test set results
            multi_results: Multi-diagnosis results (optional)
            output_dir: Directory to save figures
        """
        self.model = model
        self.le = label_encoder
        self.mlb = mlb_drugs
        self.train_results = train_results
        self.test_results = test_results
        self.multi_results = multi_results
        self.output_dir = output_dir

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.bbox'] = 'tight'

    def plot_confusion_matrix(
            self,
            cm: np.ndarray,
            title: str,
            filename: str
    ) -> plt.Figure:
        """
        Plot confusion matrix.

        Args:
            cm: Confusion matrix
            title: Plot title
            filename: Output filename

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(14, 12))

        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.le.classes_,
            yticklabels=self.le.classes_,
            ax=ax,
            cbar_kws={'label': 'Count'}
        )

        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('True Diagnosis', fontsize=12, fontweight='bold')
        ax.set_xlabel('Predicted Diagnosis', fontsize=12, fontweight='bold')

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        return fig

    def plot_feature_importance(self, top_n: int = 20) -> plt.Figure:
        """
        Plot top-N feature importances.

        Args:
            top_n: Number of top features to show

        Returns:
            Matplotlib figure
        """
        importance_df = pd.DataFrame({
            'drug_category': self.mlb.classes_,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)

        fig, ax = plt.subplots(figsize=(10, 8))

        ax.barh(range(len(importance_df)), importance_df['importance'], color='steelblue')
        ax.set_yticks(range(len(importance_df)))
        ax.set_yticklabels(importance_df['drug_category'])
        ax.set_xlabel('Importance', fontsize=12, fontweight='bold')
        ax.set_title(f'Top {top_n} Drug Categories by Importance',
                     fontsize=14, fontweight='bold', pad=15)
        ax.invert_yaxis()

        # Add value labels
        for i, v in enumerate(importance_df['importance']):
            ax.text(v, i, f' {v:.3f}', va='center', fontsize=9)

        return fig

    def plot_error_analysis(
            self,
            errors: List[Dict],
            n_examples: int = 10
    ) -> plt.Figure:
        """
        Plot error analysis.

        Args:
            errors: List of error dictionaries
            n_examples: Number of examples to show

        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, max(6, n_examples * 0.6)))

        # Prepare data
        examples = errors[:n_examples]
        y_pos = np.arange(len(examples))

        colors = ['red' if e['confidence'] > 0.7 else 'orange' for e in examples]

        # Plot
        ax.barh(y_pos, [e['confidence'] for e in examples], color=colors, alpha=0.7)

        # Labels
        labels = [
            f"{e['true_diagnosis'][:25]}... → {e['predicted_diagnosis'][:25]}..."
            if len(e['true_diagnosis']) > 25 else
            f"{e['true_diagnosis']} → {e['predicted_diagnosis']}"
            for e in examples
        ]

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel('Prediction Confidence', fontsize=12, fontweight='bold')
        ax.set_title('Error Analysis: Misclassifications',
                     fontsize=14, fontweight='bold', pad=15)
        ax.set_xlim(0, 1)
        ax.invert_yaxis()

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='red', alpha=0.7, label='High confidence error (>70%)'),
            Patch(facecolor='orange', alpha=0.7, label='Medium confidence error')
        ]
        ax.legend(handles=legend_elements, loc='lower right')

        return fig

    def plot_performance_comparison(self) -> plt.Figure:
        """
        Plot performance comparison across datasets.

        Returns:
            Matplotlib figure
        """
        datasets = [Metrics.TRAIN.value, Metrics.TEST.value]
        metrics = [Metrics.ACCURACY.value, Metrics.F1_MACRO.value]

        data = {
            datasets[0]: [
                self.train_results[Metrics.ACCURACY.value],
                self.train_results[Metrics.F1_MACRO.value]
            ],
            datasets[1]: [
                self.test_results[Metrics.ACCURACY.value],
                self.test_results[Metrics.F1_MACRO.value]
            ]
        }

        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(metrics))
        width = 0.35

        ax.bar(x - width / 2, data[datasets[0]], width, label='Train', color='steelblue')
        ax.bar(x + width / 2, data[datasets[1]], width, label='Test', color='coral')

        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Performance Comparison: Train vs Test',
                     fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(['Accuracy', 'F1-Macro'])
        ax.legend()
        ax.set_ylim(0, 1)

        # Add value labels
        for i, dataset in enumerate(datasets):
            offset = -width / 2 if i == 0 else width / 2
            for j, v in enumerate(data[dataset]):
                ax.text(j + offset, v + 0.02, f'{v:.2%}',
                        ha='center', va='bottom', fontsize=9)

        return fig

    def plot_class_performance(
            self,
            X: csr_matrix,
            y_true: np.ndarray
    ) -> plt.Figure:
        """
        Plot per-class performance.

        Args:
            X: Feature matrix
            y_true: True labels

        Returns:
            Matplotlib figure
        """
        from sklearn.metrics import precision_recall_fscore_support

        y_pred = self.model.predict(X)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )

        # Create DataFrame
        perf_df = pd.DataFrame({
            'diagnosis': self.le.classes_,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        }).sort_values('f1', ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(12, 8))

        x = np.arange(len(perf_df))
        width = 0.25

        ax.bar(x - width, perf_df['precision'], width, label='Precision', color='steelblue')
        ax.bar(x, perf_df['recall'], width, label='Recall', color='coral')
        ax.bar(x + width, perf_df['f1'], width, label='F1-Score', color='lightgreen')

        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Top 15 Classes by F1-Score', fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [d[:20] + '...' if len(d) > 20 else d for d in perf_df['diagnosis']],
            rotation=45, ha='right'
        )
        ax.legend()
        ax.set_ylim(0, 1)

        return fig

    def run(
            self,
            X_train: csr_matrix,
            y_train: np.ndarray,
            X_test: csr_matrix,
            y_test: np.ndarray
    ) -> None:
        """
        Generate and save all visualizations.

        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        """
        evaluator = Evaluator(
            model=self.model,
            label_encoder=self.le,
            mlb_drugs=self.mlb,
            top_k=5,
            prob_threshold=0.5
        )

        figures = []

        # 1. Confusion Matrix - Train
        print(f"  Generating confusion matrix (train)...")
        cm_train = evaluator.get_confusion_matrix(X_train, y_train)
        fig = self.plot_confusion_matrix(
            cm_train,
            "Confusion Matrix - Training Set",
            FileNames.CONFUSION_MATRIX_TRAIN.value
        )
        fig.savefig(self.output_dir / FileNames.CONFUSION_MATRIX_TRAIN.value)
        plt.close(fig)

        # 2. Confusion Matrix - Test
        print(f"  Generating confusion matrix (test)...")
        cm_test = evaluator.get_confusion_matrix(X_test, y_test)
        fig = self.plot_confusion_matrix(
            cm_test,
            "Confusion Matrix - Test Set",
            FileNames.CONFUSION_MATRIX_TEST.value
        )
        fig.savefig(self.output_dir / FileNames.CONFUSION_MATRIX_TEST.value)
        plt.close(fig)

        # 3. Feature Importance
        print(f"  Generating feature importance...")
        fig = self.plot_feature_importance(top_n=20)
        fig.savefig(self.output_dir / FileNames.FEATURE_IMPORTANCE.value)
        plt.close(fig)

        # 4. Error Analysis
        print(f"  Generating error analysis...")
        errors = evaluator.analyze_errors(X_test, y_test, n_examples=10)
        fig = self.plot_error_analysis(errors, n_examples=10)
        fig.savefig(self.output_dir / FileNames.ERROR_ANALYSIS.value)
        plt.close(fig)

        # 5. Performance Comparison
        print(f"  Generating performance comparison...")
        fig = self.plot_performance_comparison()
        fig.savefig(self.output_dir / FileNames.PERFORMANCE_COMPARISON.value)
        plt.close(fig)

        # 6. Class Performance
        print(f"  Generating class performance...")
        fig = self.plot_class_performance(X_test, y_test)
        fig.savefig(self.output_dir / FileNames.CLASS_PERFORMANCE.value)
        plt.close(fig)

        print(f"  ✓ All visualizations saved")