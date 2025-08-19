#!/usr/bin/env python3
"""
Main script for Langevin simulation and ML prediction pipeline.

This script orchestrates the entire workflow:
1. Generate parameter combinations
2. Run Langevin simulations
3. Create dataset
4. Train ML models
5. Evaluate predictions
6. Generate visualizations
"""

import numpy as np
import sys
from pathlib import Path
import argparse
import json
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.langevin_simulator import SimulationParameters, LangevinSimulator
from src.parameter_generator import ParameterRanges, ParameterGenerator, DatasetGenerator
from src.ml_predictor import MLPredictor
from src.visualization import LangevinVisualizer


def run_sample_simulations(n_samples: int = 5) -> None:
    """Run a few sample simulations to demonstrate functionality."""
    print("=== Running Sample Simulations ===")
    
    # Create sample parameters
    param_ranges = ParameterRanges(
        mass_range=(0.5, 2.0),
        gamma_range=(0.5, 1.5),
        temperature_range=(1.0, 2.0),
        force_types=['harmonic', 'double_well']
    )
    
    param_gen = ParameterGenerator(param_ranges)
    parameters = param_gen.generate_random_parameters(n_samples, seed=42)
    
    # Run simulations and collect results
    trajectories = []
    labels = []
    
    for i, params in enumerate(parameters):
        print(f"Running simulation {i+1}/{n_samples}...")
        
        simulator = LangevinSimulator(params)
        trajectory = simulator.run_simulation()
        stats = simulator.calculate_statistics(trajectory)
        
        trajectories.append(trajectory)
        labels.append(f"m={params.mass:.1f}, γ={params.gamma:.1f}, T={params.temperature:.1f}")
        
        print(f"  Stats: pos_std={stats['std_position']:.3f}, "
              f"vel_std={stats['std_velocity']:.3f}, "
              f"diffusion={stats['diffusion_coefficient']:.3f}")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    visualizer = LangevinVisualizer()
    
    # Plot first trajectory in detail
    visualizer.plot_trajectory(trajectories[0], "sample_trajectory.png")
    
    # Compare multiple trajectories
    visualizer.plot_multiple_trajectories(trajectories, labels, "trajectory_comparison.png")
    
    print("Sample simulations completed!")


def generate_full_dataset(n_samples: int = 500) -> str:
    """Generate full dataset for ML training."""
    print(f"=== Generating Dataset ({n_samples} samples) ===")
    
    # Define parameter ranges
    param_ranges = ParameterRanges(
        mass_range=(0.5, 3.0),
        gamma_range=(0.2, 3.0),
        temperature_range=(0.5, 3.0),
        dt_range=(0.01, 0.02),
        n_steps_range=(8000, 12000),
        force_types=['harmonic', 'double_well', 'quartic']
    )
    
    # Generate parameters
    param_gen = ParameterGenerator(param_ranges)
    
    # Mix of random and grid parameters
    random_params = param_gen.generate_random_parameters(n_samples - 50, seed=42)
    grid_params = param_gen.generate_grid_parameters(n_points_per_dim=2)
    
    all_parameters = random_params + grid_params
    print(f"Generated {len(all_parameters)} parameter combinations")
    
    # Generate dataset
    dataset_gen = DatasetGenerator()
    dataset = dataset_gen.generate_dataset(all_parameters, save_trajectories=False)
    
    # Save dataset
    dataset_path = dataset_gen.save_dataset(dataset, "langevin_dataset")
    
    print(f"Dataset generated with {dataset['n_samples']} samples")
    print(f"Features shape: {dataset['features'].shape}")
    print(f"Targets shape: {dataset['targets'].shape}")
    
    return dataset_path


def train_ml_models(dataset_path: str) -> None:
    """Train and evaluate ML models."""
    print("=== Training ML Models ===")
    
    # Load dataset
    dataset_gen = DatasetGenerator()
    dataset = dataset_gen.load_dataset("langevin_dataset")
    
    # Initialize ML predictor
    predictor = MLPredictor()
    
    # Prepare data
    X_train, X_test, y_train, y_test = predictor.prepare_data(dataset)
    
    # Train models
    results = predictor.train_models(X_train, y_train, X_test, y_test)
    
    # Print results
    print("\n=== Model Performance ===")
    for model_name, metrics in results.items():
        if 'test_r2' in metrics:
            print(f"{model_name:15s}: R² = {metrics['test_r2']:.4f}, "
                  f"MSE = {metrics['test_mse']:.4f}, MAE = {metrics['test_mae']:.4f}")
        else:
            print(f"{model_name:15s}: {metrics.get('error', 'Failed')}")
    
    # Only proceed with further analysis if we have a valid model
    if predictor.best_model_name:
        # Hyperparameter tuning for best model
        print(f"\n=== Hyperparameter Tuning for {predictor.best_model_name} ===")
        tuning_results = predictor.hyperparameter_tuning(X_train, y_train, 
                                                        predictor.best_model_name)
        
        # Feature importance
        importance = predictor.feature_importance()
        if importance:
            print(f"\n=== Feature Importance ({predictor.best_model_name}) ===")
            for feature, imp in list(importance.items())[:5]:  # Top 5
                print(f"{feature:20s}: {imp:.4f}")
        
        # Save best model
        model_path = predictor.save_model()
        print(f"\nBest model saved to: {model_path}")
        
        # Generate predictions for test set
        y_pred = predictor.predict(predictor.scaler_X.transform(X_test))
        y_test_orig = predictor.scaler_y.inverse_transform(y_test)
    else:
        print("\nSkipping advanced analysis - no valid models trained")
        return
    
    # Create visualizations
    print("\nGenerating ML visualizations...")
    visualizer = LangevinVisualizer()
    
    # Plot model comparison
    predictor.plot_results(results, "plots/model_comparison.png")
    
    # Plot prediction accuracy
    visualizer.plot_prediction_accuracy(y_test_orig, y_pred, 
                                      dataset['target_names'],
                                      "prediction_accuracy.png")
    
    # Plot feature importance
    if importance:
        visualizer.plot_feature_importance(importance, "feature_importance.png")
    
    # Plot correlation matrix
    visualizer.plot_correlation_matrix(dataset, "correlation_matrix.png")
    
    print("ML training and evaluation completed!")


def analyze_parameter_effects(dataset_path: str) -> None:
    """Analyze how different parameters affect simulation outcomes."""
    print("=== Parameter Effect Analysis ===")
    
    # Load dataset
    dataset_gen = DatasetGenerator()
    dataset = dataset_gen.load_dataset("langevin_dataset")
    
    visualizer = LangevinVisualizer()
    
    # Analyze key parameter-target relationships
    important_pairs = [
        (0, 1),  # mass vs std_position
        (1, 9),  # gamma vs diffusion_coefficient
        (2, 4),  # temperature vs mean_energy
        (2, 1),  # temperature vs std_position
    ]
    
    for param_idx, target_idx in important_pairs:
        param_name = dataset['feature_names'][param_idx]
        target_name = dataset['target_names'][target_idx]
        filename = f"param_effect_{param_name}_{target_name}.png"
        
        print(f"Analyzing {param_name} vs {target_name}")
        visualizer.plot_parameter_effects(dataset, param_idx, target_idx, filename)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Langevin Simulation ML Pipeline")
    parser.add_argument("--mode", choices=["sample", "full", "ml", "analysis", "all"],
                       default="all", help="Execution mode")
    parser.add_argument("--n_samples", type=int, default=500,
                       help="Number of samples for dataset generation")
    parser.add_argument("--n_demo", type=int, default=5,
                       help="Number of demo simulations")
    
    args = parser.parse_args()
    
    # Create output directories
    Path("data").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)
    
    start_time = time.time()
    
    if args.mode in ["sample", "all"]:
        run_sample_simulations(args.n_demo)
        print()
    
    if args.mode in ["full", "all"]:
        dataset_path = generate_full_dataset(args.n_samples)
        print()
    else:
        dataset_path = "data/langevin_dataset.pkl"
    
    if args.mode in ["ml", "all"]:
        if Path(dataset_path).exists():
            train_ml_models(dataset_path)
        else:
            print(f"Dataset not found at {dataset_path}. Run with --mode full first.")
        print()
    
    if args.mode in ["analysis", "all"]:
        if Path(dataset_path).exists():
            analyze_parameter_effects(dataset_path)
        else:
            print(f"Dataset not found at {dataset_path}. Run with --mode full first.")
    
    elapsed_time = time.time() - start_time
    print(f"\nTotal execution time: {elapsed_time:.2f} seconds")
    
    # Print summary
    print("\n=== Execution Summary ===")
    print("Files generated:")
    
    for directory in ["data", "models", "plots"]:
        dir_path = Path(directory)
        if dir_path.exists():
            files = list(dir_path.glob("*"))
            if files:
                print(f"\n{directory}/:")
                for file in sorted(files):
                    print(f"  {file.name}")


if __name__ == "__main__":
    main()
