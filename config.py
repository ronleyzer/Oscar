# ============================================================
# config.py
# ============================================================

from enum import Enum


class Columns(Enum):
    """Column names in the dataset."""
    MEMBER_ID = "member_id"
    DATE_SVC = "date_svc"
    CCS_1_DESC = "ccs_1_desc"
    DRUG_CATEGORIES = "drug_categories"


class Config(Enum):
    """General configuration constants."""
    DRUG_DELIMITER = " | "
    RANDOM_STATE = 42


class Metrics(Enum):
    """Metric names for evaluation."""
    BALANCED_ACCURACY = "balanced_accuracy"
    ACCURACY = "accuracy"
    TOP_K_ACC = "top_k_accuracy"
    F1_MACRO = "f1_macro"
    F1_WEIGHTED = "f1_weighted"
    PRECISION_MACRO = "precision_macro"
    RECALL_MACRO = "recall_macro"
    STD = "std"

    # Multi-diagnosis specific
    RECALL_ANY = "recall_any_match"
    RECALL_ALL = "recall_all_match"
    AVG_TRUE_DIAG = "avg_true_diagnoses"
    AVG_PRED_DIAG = "avg_predicted_diagnoses"

    # Dataset labels
    TRAIN = "train"
    TEST = "test"
    MULTI_DIAG = "multi_diagnosis"
    DATASET = "dataset"


class ModelParams(Enum):
    """Model hyperparameters to prevent overfitting."""
    N_ESTIMATORS = 500
    MAX_DEPTH = 9
    LEARNING_RATE = 0.02
    MIN_CHILD_SAMPLES = 60
    NUM_LEAVES = 61
    SUBSAMPLE = 0.8
    COLSAMPLE_BYTREE = 0.8
    REG_ALPHA = 0.01
    REG_LAMBDA = 0.01


class FileNames(Enum):
    """Output file names."""
    CONFUSION_MATRIX_TRAIN = "confusion_matrix_train.png"
    CONFUSION_MATRIX_TEST = "confusion_matrix_test.png"
    FEATURE_IMPORTANCE = "feature_importance_top20.png"
    ERROR_ANALYSIS = "error_analysis.png"
    PERFORMANCE_COMPARISON = "performance_comparison.png"
    CLASS_PERFORMANCE = "class_performance.png"