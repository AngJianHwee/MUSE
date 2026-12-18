"""
MLflow utilities for Twitter sentiment analysis.
Handles experiment setup, run management, and logging helpers.
"""

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


def setup_mlflow(config: Dict[str, Any]) -> None:
    """Initialize MLflow tracking URI and experiment."""
    mlflow_config = config.get("mlflow", {})
    
    tracking_uri = mlflow_config.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_config.get("experiment_name", "Twitter_Sentiment_Analysis")
    
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    logger.info("MLflow tracking URI: %s", tracking_uri)
    logger.info("MLflow experiment: %s", experiment_name)


def log_params(params: Dict[str, Any], prefix: str = "") -> None:
    """Log parameters to MLflow with optional prefix."""
    for key, value in params.items():
        if isinstance(value, (dict, list)):
            # Convert complex types to string
            value = str(value)
        param_name = f"{prefix}{key}" if prefix else key
        mlflow.log_param(param_name, value)


def log_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """Log metrics to MLflow with optional prefix."""
    for key, value in metrics.items():
        metric_name = f"{prefix}{key}" if prefix else key
        mlflow.log_metric(metric_name, value)


def log_model_artifact(model: Any, artifact_path: str = "model", 
                       registered_model_name: Optional[str] = None) -> None:
    """Log model as MLflow artifact."""
    mlflow.sklearn.log_model(
        model,
        artifact_path=artifact_path,
        registered_model_name=registered_model_name
    )


def log_preprocessor(preprocessor: Any, artifact_path: str = "preprocessor") -> None:
    """Log preprocessor as MLflow artifact."""
    mlflow.sklearn.log_model(preprocessor, artifact_path=artifact_path)


def set_tags(tags: Dict[str, str]) -> None:
    """Set tags for the current run."""
    for key, value in tags.items():
        mlflow.set_tag(key, value)


def get_best_run(experiment_name: str, metric: str = "test_accuracy", 
                 ascending: bool = False) -> Optional[str]:
    """Get the best run ID from an experiment based on a metric."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        logger.warning("Experiment '%s' not found", experiment_name)
        return None
    
    order_by = [f"metrics.{metric} {'ASC' if ascending else 'DESC'}"]
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=order_by,
        max_results=1
    )
    
    if runs:
        return runs[0].info.run_id
    return None


def register_best_model(experiment_name: str, model_name: str, 
                        metric: str = "test_accuracy", alias: str = "challenger") -> Optional[int]:
    """Register the best model from an experiment to Model Registry."""
    client = MlflowClient()
    best_run_id = get_best_run(experiment_name, metric)
    
    if best_run_id is None:
        logger.warning("No runs found in experiment '%s'", experiment_name)
        return None
    
    # Register the model
    result = mlflow.register_model(
        model_uri=f"runs:/{best_run_id}/model",
        name=model_name
    )
    
    # Set alias
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=result.version
    )
    
    logger.info("Registered model '%s' version %d as '%s' from run %s",
                model_name, result.version, alias, best_run_id)
    
    return result.version


def log_classification_report(report: Dict[str, Any], prefix: str = "") -> None:
    """Log classification report metrics to MLflow."""
    # Log overall metrics
    if "accuracy" in report:
        log_metrics({"accuracy": report["accuracy"]}, prefix)
    
    if "macro avg" in report:
        log_metrics({
            "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"],
            "macro_f1": report["macro avg"]["f1-score"],
        }, prefix)
    
    if "weighted avg" in report:
        log_metrics({
            "weighted_precision": report["weighted avg"]["precision"],
            "weighted_recall": report["weighted avg"]["recall"],
            "weighted_f1": report["weighted avg"]["f1-score"],
        }, prefix)
    
    # Log per-class metrics
    for class_name, metrics in report.items():
        if class_name not in ["accuracy", "macro avg", "weighted avg"] and isinstance(metrics, dict):
            class_prefix = f"{prefix}class_{class_name}_"
            log_metrics({
                "precision": metrics.get("precision", 0),
                "recall": metrics.get("recall", 0),
                "f1": metrics.get("f1-score", 0),
                "support": metrics.get("support", 0),
            }, class_prefix)


def log_grid_search_results(grid_search: Any, model_name: str) -> None:
    """Log GridSearchCV results to MLflow."""
    # Log best parameters
    log_params(grid_search.best_params_, prefix=f"best_{model_name}_")
    
    # Log best score
    log_metrics({f"best_{model_name}_cv_score": grid_search.best_score_})
    
    # Log all CV results as parameters (for comparison)
    cv_results = grid_search.cv_results_
    for i, params in enumerate(cv_results["params"]):
        run_name = f"{model_name}_cv_{i}"
        # We can't create nested runs easily, so log as params with index
        for key, value in params.items():
            mlflow.log_param(f"{model_name}_cv_{i}_{key}", value)
    
    # Log mean test scores
    for i, score in enumerate(cv_results["mean_test_score"]):
        mlflow.log_metric(f"{model_name}_cv_{i}_mean_test_score", score)
    
    if "std_test_score" in cv_results:
        for i, score in enumerate(cv_results["std_test_score"]):
            mlflow.log_metric(f"{model_name}_cv_{i}_std_test_score", score)