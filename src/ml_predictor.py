"""
Machine Learning Predictor for Langevin Simulation Outcomes

This module implements various ML models to predict simulation statistics
from input parameters.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.multioutput import MultiOutputRegressor
import joblib


class MLPredictor:
    """
    Machine learning predictor for Langevin simulation outcomes.
    """
    
    def __init__(self, output_dir: str = "models"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.scaler_X = None
        self.scaler_y = None
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None
        self.target_names = None
        
    def prepare_data(self, dataset: Dict[str, Any], 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple[np.ndarray, ...]:
        """
        Prepare data for ML training.
        
        Args:
            dataset: Dataset dictionary from DatasetGenerator
            test_size: Fraction of data for testing
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X = dataset['features']
        y = dataset['targets']
        
        self.feature_names = dataset['feature_names']
        self.target_names = dataset['target_names']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        self.scaler_X = StandardScaler()
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        
        # Scale targets
        self.scaler_y = StandardScaler()
        y_train_scaled = self.scaler_y.fit_transform(y_train)
        y_test_scaled = self.scaler_y.transform(y_test)
        
        print(f"Data prepared: {X_train.shape[0]} training, {X_test.shape[0]} testing samples")
        print(f"Features: {X.shape[1]}, Targets: {y.shape[1]}")
        
        return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled
    
    def create_models(self) -> Dict[str, Any]:
        """
        Create dictionary of ML models to test.
        
        Returns:
            Dictionary of model instances
        """
        models = {
            'random_forest': MultiOutputRegressor(
                RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            ),
            'gradient_boosting': MultiOutputRegressor(
                GradientBoostingRegressor(n_estimators=100, random_state=42)
            ),
            'ridge': MultiOutputRegressor(
                Ridge(alpha=1.0)
            ),
            'lasso': MultiOutputRegressor(
                Lasso(alpha=0.1, max_iter=2000)
            ),
            'elastic_net': MultiOutputRegressor(
                ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000)
            ),
            'svr': MultiOutputRegressor(
                SVR(kernel='rbf', C=1.0, gamma='scale')
            ),
            'neural_network': MultiOutputRegressor(
                MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, 
                           random_state=42, early_stopping=True)
            )
        }
        
        return models
    
    def train_models(self, X_train: np.ndarray, y_train: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Train multiple ML models and evaluate their performance.
        
        Args:
            X_train, X_test: Feature arrays
            y_train, y_test: Target arrays
            
        Returns:
            Dictionary of model performance metrics
        """
        self.models = self.create_models()
        results = {}
        
        print("Training models...")
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Train model
                model.fit(X_train, y_train)
                
                # Make predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                
                # Calculate metrics
                train_mse = mean_squared_error(y_train, y_train_pred)
                test_mse = mean_squared_error(y_test, y_test_pred)
                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                train_mae = mean_absolute_error(y_train, y_train_pred)
                test_mae = mean_absolute_error(y_test, y_test_pred)
                
                # Cross-validation score
                cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                          scoring='neg_mean_squared_error', n_jobs=-1)
                cv_mse = -cv_scores.mean()
                
                results[name] = {
                    'train_mse': train_mse,
                    'test_mse': test_mse,
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'train_mae': train_mae,
                    'test_mae': test_mae,
                    'cv_mse': cv_mse,
                    'cv_std': cv_scores.std()
                }
                
                print(f"  Test R²: {test_r2:.4f}, Test MSE: {test_mse:.4f}")
                
            except Exception as e:
                print(f"  Error training {name}: {e}")
                results[name] = {'error': str(e)}
        
        # Find best model based on test R²
        best_r2 = -np.inf
        for name, metrics in results.items():
            if 'test_r2' in metrics and metrics['test_r2'] > best_r2:
                best_r2 = metrics['test_r2']
                self.best_model_name = name
                self.best_model = self.models[name]
        
        if self.best_model_name:
            print(f"\nBest model: {self.best_model_name} (R² = {best_r2:.4f})")
        else:
            print("\nNo valid models were trained successfully")
        
        return results
    
    def hyperparameter_tuning(self, X_train: np.ndarray, y_train: np.ndarray,
                            model_name: str = 'random_forest') -> Dict[str, Any]:
        """
        Perform hyperparameter tuning for the specified model.
        
        Args:
            X_train, y_train: Training data
            model_name: Name of model to tune
            
        Returns:
            Best parameters and score
        """
        print(f"Hyperparameter tuning for {model_name}...")
        
        param_grids = {
            'random_forest': {
                'estimator__n_estimators': [50, 100, 200],
                'estimator__max_depth': [None, 10, 20],
                'estimator__min_samples_split': [2, 5, 10]
            },
            'ridge': {
                'estimator__alpha': [0.1, 1.0, 10.0, 100.0]
            },
            'neural_network': {
                'estimator__hidden_layer_sizes': [(50,), (100,), (100, 50), (200, 100)],
                'estimator__alpha': [0.0001, 0.001, 0.01]
            }
        }
        
        if model_name not in param_grids:
            print(f"No parameter grid defined for {model_name}")
            return {}
        
        model = self.create_models()[model_name]
        param_grid = param_grids[model_name]
        
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {-grid_search.best_score_:.4f}")
        
        # Update the model with best parameters
        self.models[model_name] = grid_search.best_estimator_
        
        return {
            'best_params': grid_search.best_params_,
            'best_score': -grid_search.best_score_,
            'cv_results': grid_search.cv_results_
        }
    
    def predict(self, X: np.ndarray, model_name: Optional[str] = None) -> np.ndarray:
        """
        Make predictions using the specified model (or best model).
        
        Args:
            X: Feature array
            model_name: Name of model to use (uses best if None)
            
        Returns:
            Predictions in original scale
        """
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)
            
        if model is None:
            raise ValueError(f"Model {model_name} not found or not trained")
        
        # Scale features
        X_scaled = self.scaler_X.transform(X)
        
        # Make predictions
        y_pred_scaled = model.predict(X_scaled)
        
        # Inverse transform predictions
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled)
        
        return y_pred
    
    def feature_importance(self, model_name: Optional[str] = None) -> Dict[str, float]:
        """
        Get feature importance for tree-based models.
        
        Args:
            model_name: Name of model (uses best if None)
            
        Returns:
            Dictionary of feature importances
        """
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)
        
        if model is None or model_name is None:
            print(f"Model {model_name} not found or no valid models trained")
            return {}
        
        # Check if model has feature_importances_
        base_estimator = model.estimators_[0] if hasattr(model, 'estimators_') else model
        
        if not hasattr(base_estimator, 'feature_importances_'):
            print(f"Model {model_name} does not support feature importance")
            return {}
        
        # Average importance across outputs
        importances = []
        for estimator in model.estimators_:
            importances.append(estimator.feature_importances_)
        
        avg_importance = np.mean(importances, axis=0)
        
        importance_dict = dict(zip(self.feature_names, avg_importance))
        
        # Sort by importance
        importance_dict = dict(sorted(importance_dict.items(), 
                                    key=lambda x: x[1], reverse=True))
        
        return importance_dict
    
    def save_model(self, model_name: Optional[str] = None, filename: Optional[str] = None):
        """Save trained model and scalers."""
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)
        
        if model is None:
            raise ValueError(f"Model {model_name} not found")
        
        if filename is None:
            filename = f"langevin_predictor_{model_name}"
        
        save_dict = {
            'model': model,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'feature_names': self.feature_names,
            'target_names': self.target_names,
            'model_name': model_name
        }
        
        filepath = self.output_dir / f"{filename}.pkl"
        joblib.dump(save_dict, filepath)
        
        print(f"Model saved to {filepath}")
        return filepath
    
    def load_model(self, filename: str):
        """Load trained model and scalers."""
        filepath = self.output_dir / f"{filename}.pkl"
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file {filepath} not found")
        
        save_dict = joblib.load(filepath)
        
        self.best_model = save_dict['model']
        self.scaler_X = save_dict['scaler_X']
        self.scaler_y = save_dict['scaler_y']
        self.feature_names = save_dict['feature_names']
        self.target_names = save_dict['target_names']
        self.best_model_name = save_dict['model_name']
        
        print(f"Model loaded from {filepath}")
    
    def plot_results(self, results: Dict[str, Dict[str, float]], 
                    save_path: Optional[str] = None):
        """
        Plot model comparison results.
        
        Args:
            results: Results from train_models()
            save_path: Path to save plot
        """
        # Filter out models with errors
        valid_results = {name: metrics for name, metrics in results.items() 
                        if 'test_r2' in metrics}
        
        if not valid_results:
            print("No valid results to plot")
            return
        
        models = list(valid_results.keys())
        test_r2 = [valid_results[model]['test_r2'] for model in models]
        test_mse = [valid_results[model]['test_mse'] for model in models]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # R² score plot
        bars1 = ax1.bar(models, test_r2, color='skyblue', alpha=0.7)
        ax1.set_title('Model Performance Comparison (R² Score)')
        ax1.set_ylabel('R² Score')
        ax1.set_ylim(0, 1)
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, score in zip(bars1, test_r2):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        # MSE plot
        bars2 = ax2.bar(models, test_mse, color='lightcoral', alpha=0.7)
        ax2.set_title('Model Performance Comparison (MSE)')
        ax2.set_ylabel('Mean Squared Error')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, mse in zip(bars2, test_mse):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(test_mse)*0.01,
                    f'{mse:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
