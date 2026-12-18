"""
Training module for Twitter sentiment analysis.
Handles data loading, preprocessing, model training, and evaluation.
Uses MLflow for experiment tracking and model registry.
"""

import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from text_preprocessor import TextPreprocessor
from mlflow_utils import (
    setup_mlflow,
    log_params,
    log_metrics,
    log_model_artifact,
    log_preprocessor,
    set_tags,
    log_classification_report,
    register_best_model,
)

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data(config: Dict[str, Any]) -> pd.DataFrame:
    """Load and combine training and validation datasets."""
    train_path = config["data"]["train_path"]
    val_path = config["data"]["val_path"]
    text_col = config["data"]["text_column"]
    label_col = config["data"]["label_column"]
    
    logger.info("Loading training data from %s", train_path)
    df_train = pd.read_csv(train_path, header=None)
    df_train.columns = ['tweet_id', 'entity', 'sentiment', 'text']
    
    logger.info("Loading validation data from %s", val_path)
    df_val = pd.read_csv(val_path, header=None)
    df_val.columns = ['tweet_id', 'entity', 'sentiment', 'text']
    
    df = pd.concat([df_train, df_val], ignore_index=True)
    df.dropna(subset=[text_col], inplace=True)
    
    logger.info("Combined data shape: %s", df.shape)
    logger.info("Sentiment distribution:\n%s", df[label_col].value_counts())
    
    return df


def preprocess_data(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Apply preprocessing filters to the dataframe."""
    label_col = config["data"]["label_column"]
    text_col = config["data"]["text_column"]
    
    # Remove 'Irrelevant' class if configured
    if config["data"].get("drop_irrelevant", True):
        initial_count = len(df)
        df = df[df[label_col] != "Irrelevant"]
        logger.info("Removed %d 'Irrelevant' tweets", initial_count - len(df))
    
    # Remove duplicates if configured
    if config["data"].get("remove_duplicates", True):
        initial_count = len(df)
        df = df[~df.duplicated(subset=[text_col], keep="first")]
        logger.info("Removed %d duplicate tweets", initial_count - len(df))
    
    logger.info("Final data shape after preprocessing: %s", df.shape)
    logger.info("Sentiment distribution:\n%s", df[label_col].value_counts())
    
    return df


def create_preprocessor(config: Dict[str, Any]) -> TextPreprocessor:
    """Create TextPreprocessor from config."""
    prep_config = config["preprocessing"]
    return TextPreprocessor(
        language=prep_config.get("language", "english"),
        min_token_length=prep_config.get("min_token_length", 3),
        remove_urls=prep_config.get("remove_urls", True),
        remove_html=prep_config.get("remove_html", True),
        remove_punctuation=prep_config.get("remove_punctuation", True),
        remove_digits=prep_config.get("remove_digits", True),
        expand_contractions=prep_config.get("expand_contractions", True),
        demojize=prep_config.get("demojize", True),
        remove_stopwords=prep_config.get("remove_stopwords", True),
        lemmatize=prep_config.get("lemmatize", True),
    )


def prepare_features(
    df: pd.DataFrame,
    preprocessor: TextPreprocessor,
    config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare features and labels for training."""
    text_col = config["data"]["text_column"]
    label_col = config["data"]["label_column"]
    
    logger.info("Preprocessing text data...")
    cleaned_texts = df[text_col].apply(preprocessor.clean)
    X = cleaned_texts.to_numpy()
    y = df[label_col].to_numpy()
    
    logger.info("Feature preparation complete. Samples: %d", len(X))
    return X, y


def split_data(
    X: np.ndarray, 
    y: np.ndarray, 
    config: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets."""
    test_size = config["data"].get("test_size", 0.2)
    random_state = config["data"].get("random_state", 42)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info("Train size: %d, Test size: %d", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def create_tfidf_vectorizer(config: Dict[str, Any]) -> TfidfVectorizer:
    """Create TF-IDF vectorizer from config."""
    tfidf_config = config["tfidf"]
    return TfidfVectorizer(
        max_features=tfidf_config.get("max_features", 7000),
        ngram_range=tuple(tfidf_config.get("ngram_range", [1, 2])),
        min_df=tfidf_config.get("min_df", 2),
        max_df=tfidf_config.get("max_df", 0.95),
        sublinear_tf=tfidf_config.get("sublinear_tf", True),
    )


def create_logistic_regression(config: Dict[str, Any]) -> LogisticRegression:
    """Create Logistic Regression model from config."""
    lr_config = config["models"]["logistic_regression"]
    return LogisticRegression(
        C=lr_config.get("C", 10.0),
        solver=lr_config.get("solver", "lbfgs"),
        max_iter=lr_config.get("max_iter", 1000),
        random_state=lr_config.get("random_state", 42),
    )


def create_naive_bayes(config: Dict[str, Any]) -> MultinomialNB:
    """Create Multinomial Naive Bayes model from config."""
    nb_config = config["models"]["naive_bayes"]
    return MultinomialNB(alpha=nb_config.get("alpha", 0.5))


def train_and_log_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: Dict[str, Any],
    model_name: str,
    run_name: str,
    model_type: str,
    params: Dict[str, Any]
) -> Dict[str, Any]:
    """Train a model and log to MLflow as a separate run."""
    logger.info("Training %s...", run_name)
    
    with mlflow.start_run(run_name=run_name, nested=True):
        # Train model
        model.fit(X_train, y_train)
        
        # Evaluate on test set
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, digits=4, output_dict=True)
        
        logger.info("%s Test Accuracy: %.4f", model_name, accuracy)
        
        # Log parameters
        for k, v in params.items():
            mlflow.log_param(k, v)
        mlflow.log_param("model_type", model_type)
        
        # Log metrics
        mlflow.log_metric("test_accuracy", float(accuracy))
        mlflow.log_metric("test_f1", float(report.get("macro avg", {}).get("f1-score", 0)))
        mlflow.log_metric("test_precision", float(report.get("macro avg", {}).get("precision", 0)))
        mlflow.log_metric("test_recall", float(report.get("macro avg", {}).get("recall", 0)))
        
        # Log per-class metrics
        for class_name, metrics in report.items():
            if class_name not in ["accuracy", "macro avg", "weighted avg"] and isinstance(metrics, dict):
                mlflow.log_metric(f"class_{class_name}_precision", float(metrics.get("precision", 0)))
                mlflow.log_metric(f"class_{class_name}_recall", float(metrics.get("recall", 0)))
                mlflow.log_metric(f"class_{class_name}_f1", float(metrics.get("f1-score", 0)))
        
        # Log model artifact - use joblib for VotingClassifier to avoid skops trust issues
        if model_type == "Ensemble":
            with tempfile.TemporaryDirectory() as tmpdir:
                model_path = Path(tmpdir) / "model.pkl"
                joblib.dump(model, model_path)
                mlflow.log_artifact(str(model_path), "model")
        else:
            mlflow.sklearn.log_model(model, "model")
        
        return {
            "model": model,
            "accuracy": accuracy,
            "classification_report": report,
            "predictions": y_pred,
            "run_id": mlflow.active_run().info.run_id,
            "params": params
        }


def create_ensemble(
    lr_results: List[Dict[str, Any]],
    nb_results: List[Dict[str, Any]],
    config: Dict[str, Any],
    n_models: int = 3
) -> VotingClassifier:
    """Create ensemble from top models of each type."""
    ensemble_config = config["models"]["ensemble"]
    
    # Sort by accuracy
    lr_sorted = sorted(lr_results, key=lambda x: x["accuracy"], reverse=True)
    nb_sorted = sorted(nb_results, key=lambda x: x["accuracy"], reverse=True)
    
    top_lr = lr_sorted[:n_models]
    top_nb = nb_sorted[:n_models]
    
    estimators = []
    
    # Add top Logistic Regression models
    for i, result in enumerate(top_lr):
        pipeline = Pipeline([
            ("tfidf", create_tfidf_vectorizer(config)),
            ("clf", create_logistic_regression(config)),
        ])
        # Note: We can't easily extract the exact params from the fitted pipeline
        # So we use the base config
        estimators.append((f"lr_{i}", pipeline))
    
    # Add top Naive Bayes models
    for i, result in enumerate(top_nb):
        pipeline = Pipeline([
            ("tfidf", create_tfidf_vectorizer(config)),
            ("clf", create_naive_bayes(config)),
        ])
        estimators.append((f"nb_{i}", pipeline))
    
    ensemble = VotingClassifier(
        estimators=estimators,
        voting=ensemble_config.get("voting", "soft"),
        n_jobs=ensemble_config.get("n_jobs", -1),
    )
    
    logger.info("Created ensemble with %d models: %s", len(estimators), [name for name, _ in estimators])
    return ensemble


def save_model(model: Any, path: Path) -> None:
    """Save model to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)


def plot_model_comparison(lr_results: List[Dict[str, Any]],
                          nb_results: List[Dict[str, Any]],
                          ensemble_result: Dict[str, Any],
                          output_path: Path) -> None:
    """Create a line plot comparing accuracy, F1, precision, and recall across all models."""
    # Collect data for plotting
    models = []
    accuracies = []
    f1_scores = []
    precisions = []
    recalls = []
    
    # Logistic Regression models
    for i, result in enumerate(lr_results):
        report = result["classification_report"]
        models.append(f"LR_C{result.get('params', {}).get('C', '?')}")
        accuracies.append(result["accuracy"])
        f1_scores.append(report.get("macro avg", {}).get("f1-score", 0))
        precisions.append(report.get("macro avg", {}).get("precision", 0))
        recalls.append(report.get("macro avg", {}).get("recall", 0))
    
    # Naive Bayes models
    for i, result in enumerate(nb_results):
        report = result["classification_report"]
        models.append(f"NB_a{result.get('params', {}).get('alpha', '?')}")
        accuracies.append(result["accuracy"])
        f1_scores.append(report.get("macro avg", {}).get("f1-score", 0))
        precisions.append(report.get("macro avg", {}).get("precision", 0))
        recalls.append(report.get("macro avg", {}).get("recall", 0))
    
    # Ensemble
    report = ensemble_result["classification_report"]
    models.append("Ensemble")
    accuracies.append(ensemble_result["accuracy"])
    f1_scores.append(report.get("macro avg", {}).get("f1-score", 0))
    precisions.append(report.get("macro avg", {}).get("precision", 0))
    recalls.append(report.get("macro avg", {}).get("recall", 0))
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(models))
    
    ax.plot(x, accuracies, 'o-', label='Accuracy', linewidth=2, markersize=8)
    ax.plot(x, f1_scores, 's-', label='F1-Score (macro)', linewidth=2, markersize=8)
    ax.plot(x, precisions, '^-', label='Precision (macro)', linewidth=2, markersize=8)
    ax.plot(x, recalls, 'd-', label='Recall (macro)', linewidth=2, markersize=8)
    
    ax.set_xlabel('Model Configuration', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison: Accuracy, F1, Precision, Recall', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    # Add value labels on points
    for i, (acc, f1, prec, rec) in enumerate(zip(accuracies, f1_scores, precisions, recalls)):
        ax.annotate(f'{acc:.3f}', (i, acc), textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8)
        ax.annotate(f'{f1:.3f}', (i, f1), textcoords="offset points", xytext=(0, -15), ha='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Model comparison plot saved to %s", output_path)


def main(config_path: str = "config.yaml") -> None:
    """Main training pipeline."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    
    # Load config
    config = load_config(config_path)
    
    # Setup MLflow
    setup_mlflow(config)
    
    # Load and preprocess data
    df = load_data(config)
    df = preprocess_data(df, config)
    
    # Create and fit preprocessor
    preprocessor = create_preprocessor(config)
    
    # Prepare features
    X, y = prepare_features(df, preprocessor, config)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y, config)
    
    # Create TF-IDF vectorizer
    tfidf = create_tfidf_vectorizer(config)
    
    # Define model configurations to try
    # Each config will be a separate MLflow run
    model_configs = [
        # Logistic Regression variants
        {
            "model_type": "LogisticRegression",
            "model_name": "Logistic Regression",
            "params": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs", "penalty": "l2"},
            "use_scaled": False,  # TF-IDF handles scaling
        },
        {
            "model_type": "LogisticRegression",
            "model_name": "Logistic Regression",
            "params": {"C": 10.0, "max_iter": 1000, "solver": "lbfgs", "penalty": "l2"},
            "use_scaled": False,
        },
        {
            "model_type": "LogisticRegression",
            "model_name": "Logistic Regression",
            "params": {"C": 0.1, "max_iter": 1000, "solver": "lbfgs", "penalty": "l2"},
            "use_scaled": False,
        },
        # Naive Bayes variants
        {
            "model_type": "NaiveBayes",
            "model_name": "Naive Bayes",
            "params": {"alpha": 0.1},
            "use_scaled": False,
        },
        {
            "model_type": "NaiveBayes",
            "model_name": "Naive Bayes",
            "params": {"alpha": 0.5},
            "use_scaled": False,
        },
        {
            "model_type": "NaiveBayes",
            "model_name": "Naive Bayes",
            "params": {"alpha": 1.0},
            "use_scaled": False,
        },
    ]
    
    # Start parent MLflow run
    with mlflow.start_run(run_name="twitter_sentiment_training") as run:
        run_id = run.info.run_id
        logger.info("MLflow Parent Run ID: %s", run_id)
        
        # Set tags
        set_tags({
            "task": "sentiment_analysis",
            "dataset": "twitter",
            "model_types": "logistic_regression,naive_bayes,ensemble",
        })
        
        # Log data configuration
        log_params(config["data"], prefix="data_")
        log_params(config["preprocessing"], prefix="preprocessing_")
        log_params(config["tfidf"], prefix="tfidf_")
        log_params(config["training"], prefix="training_")
        
        # Log dataset info
        log_metrics({
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "num_classes": len(np.unique(y)),
        })
        
        # Train and log each model configuration
        lr_results = []
        nb_results = []
        
        for i, model_config in enumerate(model_configs):
            model_type = model_config["model_type"]
            model_name = model_config["model_name"]
            params = model_config["params"]
            run_name = f"{model_type}_{'_'.join(f'{k}{v}' for k, v in params.items())}"
            
            if model_type == "LogisticRegression":
                model = Pipeline([
                    ("tfidf", tfidf),
                    ("clf", LogisticRegression(random_state=42, **params)),
                ])
                result = train_and_log_model(
                    model, X_train, y_train, X_test, y_test,
                    config, model_name, run_name, model_type, params
                )
                lr_results.append(result)
            elif model_type == "NaiveBayes":
                model = Pipeline([
                    ("tfidf", tfidf),
                    ("clf", MultinomialNB(**params)),
                ])
                result = train_and_log_model(
                    model, X_train, y_train, X_test, y_test,
                    config, model_name, run_name, model_type, params
                )
                nb_results.append(result)
        
        # Find best individual models
        best_lr = max(lr_results, key=lambda x: x["accuracy"])
        best_nb = max(nb_results, key=lambda x: x["accuracy"])
        
        logger.info("\n" + "="*60)
        logger.info("BEST INDIVIDUAL MODELS")
        logger.info("="*60)
        logger.info("Best Logistic Regression: %.4f (run: %s)", best_lr["accuracy"], best_lr["run_id"])
        logger.info("Best Naive Bayes: %.4f (run: %s)", best_nb["accuracy"], best_nb["run_id"])
        
        # Create and evaluate ensemble
        logger.info("\n" + "="*60)
        logger.info("TRAINING AND EVALUATING ENSEMBLE")
        logger.info("="*60)
        
        ensemble = create_ensemble(lr_results, nb_results, config, n_models=3)
        
        # Train and log ensemble as a nested run (for comparison in MLflow UI)
        ensemble_params = {
            "voting": config["models"]["ensemble"].get("voting", "soft"),
            "n_models": 3,
            "lr_models": len(lr_results),
            "nb_models": len(nb_results),
        }
        ensemble_result = train_and_log_model(
            ensemble, X_train, y_train, X_test, y_test,
            config, "Ensemble", "Ensemble_Voting", "Ensemble", ensemble_params
        )
        ensemble_accuracy = ensemble_result["accuracy"]
        ensemble_report = ensemble_result["classification_report"]
        
        logger.info("Ensemble Test Accuracy: %.4f", ensemble_accuracy)
        
        # Create and log model comparison plot
        plot_path = Path("model_comparison_plot.png")
        plot_model_comparison(lr_results, nb_results, ensemble_result, plot_path)
        mlflow.log_artifact(str(plot_path), "plots")
        
        # Save models locally
        paths_config = config["paths"]
        model_dir = Path(paths_config["model_dir"])
        
        save_model(best_lr["model"], model_dir / paths_config["best_lr_model"])
        save_model(best_nb["model"], model_dir / paths_config["best_nb_model"])
        save_model(ensemble, model_dir / paths_config["best_ensemble_model"])
        preprocessor.save(model_dir / paths_config["preprocessor_path"])
        
        # Register best model to Model Registry
        experiment_name = config["mlflow"].get("experiment_name", "Twitter_Sentiment_Analysis")
        model_name = "twitter_sentiment_classifier"
        
        # Register the best overall model (ensemble if better, else best individual)
        best_overall = max(
            [("ensemble", ensemble_accuracy, ensemble), 
             ("logistic_regression", best_lr["accuracy"], best_lr["model"]),
             ("naive_bayes", best_nb["accuracy"], best_nb["model"])],
            key=lambda x: x[1]
        )
        
        logger.info("Best overall model: %s with accuracy %.4f", best_overall[0], best_overall[1])
        
        # Register best model
        register_best_model(
            experiment_name=experiment_name,
            model_name=model_name,
            metric="test_accuracy",
            alias="challenger"
        )
        
        logger.info("\n" + "="*60)
        logger.info("TRAINING COMPLETE - ALL MODELS SAVED")
        logger.info("="*60)
        logger.info("Best Logistic Regression: %.4f", best_lr["accuracy"])
        logger.info("Best Naive Bayes: %.4f", best_nb["accuracy"])
        logger.info("Ensemble: %.4f", ensemble_accuracy)


if __name__ == "__main__":
    main()