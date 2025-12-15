# ============================================================
# main.py
# ============================================================

from pathlib import Path
from typing import Tuple
import pandas as pd
from tqdm import tqdm
import warnings

from config import Config, Columns, Metrics, ModelParams
from data_processor import DataProcessor
from model_trainer import ModelTrainer
from evaluator import Evaluator
from visualizer import Visualizer

warnings.filterwarnings('ignore', message='X does not have valid feature names')


def main(
        data_path: str,
        output_path: str,
        test_size: float = 0.2,
        random_state: int = 42,
        top_k: int = 5,
        prob_threshold: float = 0.01,
) -> None:
    """
    Main pipeline for drug-to-diagnosis prediction.

    Args:
        data_path: Path to input CSV file
        output_path: Directory path to save outputs
        test_size: Test set proportion
        random_state: Random seed
        top_k: Number of top predictions to return
        prob_threshold: Minimum probability threshold
    """

    # Setup
    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 70}")
    print(f"Drug-to-Diagnosis Prediction Pipeline")
    print(f"{'=' * 70}\n")

    # ============================================================
    # 1. DATA PROCESSING
    # ============================================================
    print(f"[1/4] Data Processing...")

    df = pd.read_csv(data_path)
    df = df.loc[:, ~df.columns.str.contains('Unnamed')]
    processor = DataProcessor(
        delimiter=Config.DRUG_DELIMITER.value,
        random_state=random_state
    )

    # Separate multi-diagnosis cases
    df_single, df_multi = processor.separate_multi_diagnosis(df)
    print(f"  ✓ Single diagnosis: {len(df_single):,} samples")
    print(f"  ✓ Multi diagnosis: {len(df_multi):,} samples (evaluation set)")

    # Save multi-diagnosis set
    df_multi.to_csv(output_dir / "multi_diagnosis_eval_set.csv", index=False)

    # Process single-diagnosis data
    X, y, mlb, le = processor.prepare_features_and_target(df_single)
    print(f"  ✓ Features: {X.shape}")
    print(f"  ✓ Classes: {len(le.classes_)}")

    # Train/test split
    X_train, X_test, y_train, y_test = processor.train_test_split(
        X, y, test_size=test_size
    )
    print(f"  ✓ Train: {X_train.shape[0]:,}, Test: {X_test.shape[0]:,}\n")

    # ============================================================
    # 2. MODEL TRAINING
    # ============================================================
    print(f"[2/4] Model Training...")

    trainer = ModelTrainer(
        n_estimators=ModelParams.N_ESTIMATORS.value,
        max_depth=ModelParams.MAX_DEPTH.value,
        learning_rate=ModelParams.LEARNING_RATE.value,
        min_child_samples=ModelParams.MIN_CHILD_SAMPLES.value,
        num_leaves=ModelParams.NUM_LEAVES.value,
        subsample=ModelParams.SUBSAMPLE.value,
        colsample_bytree=ModelParams.COLSAMPLE_BYTREE.value,
        random_state=random_state,
        n_jobs=-1
    )

    # Train with cross-validation (no early stopping)
    cv_scores = trainer.train_with_cv(X_train, y_train, cv_folds=5)
    print(f"  ✓ CV Accuracy: {cv_scores[Metrics.ACCURACY.value]:.2%} "
          f"(±{cv_scores[Metrics.STD.value]:.2%})")

    # Fit final model
    trainer.fit(X_train, y_train)
    print(f"  ✓ Model trained\n")

    # ============================================================
    # 3. EVALUATION
    # ============================================================
    print(f"[3/4] Evaluation...")

    evaluator = Evaluator(
        model=trainer.model,
        label_encoder=le,
        mlb_drugs=mlb,
        top_k=top_k,
        prob_threshold=prob_threshold
    )

    # Evaluate train set
    print(f"  Evaluating train set...")
    train_results = evaluator.evaluate(X_train, y_train, Metrics.TRAIN.value)

    # Evaluate test set
    print(f"  Evaluating test set...")
    test_results = evaluator.evaluate(X_test, y_test, Metrics.TEST.value)

    # Evaluate multi-diagnosis set
    print(f"  Evaluating multi-diagnosis set...")
    if len(df_multi) > 0:
        X_multi, y_multi_list = processor.prepare_multi_diagnosis_features(
            df_multi, mlb, le
        )
        multi_results = evaluator.evaluate_multi_diagnosis(
            X_multi, y_multi_list, Metrics.MULTI_DIAG.value
        )
    else:
        multi_results = None

    print(f"  ✓ Evaluation complete\n")

    # Print results
    print(f"{'=' * 70}")
    print(f"RESULTS SUMMARY")
    print(f"{'=' * 70}")
    print(f"\nTrain Set:")
    print(f"  Accuracy: {train_results[Metrics.ACCURACY.value]:.2%}")
    print(f"  Balanced Accuracy: {train_results[Metrics.BALANCED_ACCURACY.value]:.2%}")
    print(f"  Top-{top_k} Accuracy: {train_results[Metrics.TOP_K_ACC.value]:.2%}")
    print(f"  F1-Macro: {train_results[Metrics.F1_MACRO.value]:.3f}")

    print(f"\nTest Set:")
    print(f"  Accuracy: {test_results[Metrics.ACCURACY.value]:.2%}")
    print(f"  Balanced Accuracy: {test_results[Metrics.BALANCED_ACCURACY.value]:.2%}")
    print(f"  Top-{top_k} Accuracy: {test_results[Metrics.TOP_K_ACC.value]:.2%}")
    print(f"  F1-Macro: {test_results[Metrics.F1_MACRO.value]:.3f}")

    if multi_results:
        print(f"\nMulti-Diagnosis Set:")
        print(f"  Recall (any match): {multi_results[Metrics.RECALL_ANY.value]:.2%}")
        print(f"  Recall (all match): {multi_results[Metrics.RECALL_ALL.value]:.2%}")
        print(f"  Avg diagnoses per sample: {multi_results[Metrics.AVG_TRUE_DIAG.value]:.2f}")
        print(f"  Avg predictions per sample: {multi_results[Metrics.AVG_PRED_DIAG.value]:.2f}")

    # Save results
    results_df = pd.DataFrame([
        {Metrics.DATASET.value: Metrics.TRAIN.value, **train_results},
        {Metrics.DATASET.value: Metrics.TEST.value, **test_results}
    ])
    if multi_results:
        results_df = pd.concat([
            results_df,
            pd.DataFrame([{Metrics.DATASET.value: Metrics.MULTI_DIAG.value, **multi_results}])
        ], ignore_index=True)

    results_df.to_csv(output_dir / "evaluation_results.csv", index=False)

    # ============================================================
    # 4. VISUALIZATION
    # ============================================================
    print(f"\n[4/4] Generating Visualizations...")

    visualizer = Visualizer(
        model=trainer.model,
        label_encoder=le,
        mlb_drugs=mlb,
        train_results=train_results,
        test_results=test_results,
        multi_results=multi_results,
        output_dir=output_dir
    )

    # Generate all figures
    visualizer.run(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test
    )

    print(f"\n{'=' * 70}")
    print(f"✓ Pipeline Complete!")
    print(f"{'=' * 70}")
    print(f"Outputs saved to: {output_dir}")
    print(f"  - multi_diagnosis_eval_set.csv")
    print(f"  - evaluation_results.csv")
    print(f"  - All visualization figures (.png)")


if __name__ == "__main__":
    # Configuration
    DATA_PATH = "/Users/ron/PycharmProjects/Oscar/outputs/drug_diag_ccs1.csv"
    OUTPUT_PATH = "./outputs"

    # Run pipeline
    main(
        data_path=DATA_PATH,
        output_path=OUTPUT_PATH,
        test_size=0.2,
        random_state=42,
        top_k=5,
        prob_threshold=0.01,
    )
