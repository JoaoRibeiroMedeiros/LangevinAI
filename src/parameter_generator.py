"""
Parameter Generation and Dataset Creation

This module handles generating different parameter combinations for
Langevin simulations and creating datasets for ML training.
"""

import numpy as np
import itertools
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
import json
import pickle
from pathlib import Path

from .langevin_simulator import SimulationParameters, LangevinSimulator, create_force_functions


@dataclass
class ParameterRanges:
    """Define ranges for parameter sweeps."""
    mass_range: Tuple[float, float] = (0.5, 2.0)
    gamma_range: Tuple[float, float] = (0.2, 2.0)  # Avoid very low friction
    temperature_range: Tuple[float, float] = (0.5, 3.0)
    dt_range: Tuple[float, float] = (0.01, 0.02)  # More stable timestep range
    n_steps_range: Tuple[int, int] = (8000, 12000)  # Sufficient for statistics
    force_types: List[str] = None
    
    def __post_init__(self):
        if self.force_types is None:
            self.force_types = ['harmonic', 'double_well', 'quartic']


class ParameterGenerator:
    """Generate parameter combinations for simulation studies."""
    
    def __init__(self, param_ranges: ParameterRanges):
        self.param_ranges = param_ranges
        self.force_functions = create_force_functions()
        
    def generate_random_parameters(self, n_samples: int, seed: int = 42) -> List[SimulationParameters]:
        """
        Generate random parameter combinations.
        
        Args:
            n_samples: Number of parameter sets to generate
            seed: Random seed for reproducibility
            
        Returns:
            List of SimulationParameters objects
        """
        np.random.seed(seed)
        
        parameters = []
        for _ in range(n_samples):
            mass = np.random.uniform(*self.param_ranges.mass_range)
            gamma = np.random.uniform(*self.param_ranges.gamma_range)
            temperature = np.random.uniform(*self.param_ranges.temperature_range)
            dt = np.random.uniform(*self.param_ranges.dt_range)
            n_steps = np.random.randint(*self.param_ranges.n_steps_range)
            
            # Random initial conditions
            initial_pos = np.random.uniform(-1.0, 1.0)
            initial_vel = np.random.uniform(-1.0, 1.0)
            
            # Random force type
            force_type = np.random.choice(self.param_ranges.force_types)
            force_func = self.force_functions[force_type]
            
            params = SimulationParameters(
                mass=mass,
                gamma=gamma,
                temperature=temperature,
                dt=dt,
                n_steps=n_steps,
                initial_position=initial_pos,
                initial_velocity=initial_vel,
                force_function=force_func
            )
            
            # Store force type as attribute for later use
            params.force_type = force_type
            
            parameters.append(params)
            
        return parameters
    
    def generate_grid_parameters(self, n_points_per_dim: int = 3) -> List[SimulationParameters]:
        """
        Generate parameters on a regular grid.
        
        Args:
            n_points_per_dim: Number of points per parameter dimension
            
        Returns:
            List of SimulationParameters objects
        """
        mass_values = np.linspace(*self.param_ranges.mass_range, n_points_per_dim)
        gamma_values = np.linspace(*self.param_ranges.gamma_range, n_points_per_dim)
        temp_values = np.linspace(*self.param_ranges.temperature_range, n_points_per_dim)
        
        # Fixed values for other parameters
        dt = np.mean(self.param_ranges.dt_range)
        n_steps = int(np.mean(self.param_ranges.n_steps_range))
        
        parameters = []
        for mass, gamma, temp, force_type in itertools.product(
            mass_values, gamma_values, temp_values, self.param_ranges.force_types
        ):
            force_func = self.force_functions[force_type]
            
            params = SimulationParameters(
                mass=mass,
                gamma=gamma,
                temperature=temp,
                dt=dt,
                n_steps=n_steps,
                initial_position=0.0,
                initial_velocity=0.0,
                force_function=force_func
            )
            
            params.force_type = force_type
            parameters.append(params)
            
        return parameters


class DatasetGenerator:
    """Generate datasets from Langevin simulations."""
    
    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def generate_dataset(self, parameter_list: List[SimulationParameters], 
                        save_trajectories: bool = False) -> Dict[str, Any]:
        """
        Run simulations for all parameter combinations and create dataset.
        
        Args:
            parameter_list: List of simulation parameters
            save_trajectories: Whether to save full trajectory data
            
        Returns:
            Dataset dictionary with features and targets
        """
        features = []
        targets = []
        trajectories = [] if save_trajectories else None
        
        print(f"Generating dataset with {len(parameter_list)} simulations...")
        
        for i, params in enumerate(parameter_list):
            if i % 50 == 0:
                print(f"Progress: {i}/{len(parameter_list)}")
                
            try:
                # Run simulation
                simulator = LangevinSimulator(params)
                trajectory = simulator.run_simulation()
                stats = simulator.calculate_statistics(trajectory)
                
                # Create feature vector (input parameters)
                feature_vector = [
                    params.mass,
                    params.gamma,
                    params.temperature,
                    params.dt,
                    params.n_steps,
                    params.initial_position,
                    params.initial_velocity,
                    self._encode_force_type(params.force_type)
                ]
                
                # Create target vector (simulation outcomes)
                target_vector = [
                    stats['mean_position'],
                    stats['std_position'],
                    stats['mean_velocity'],
                    stats['std_velocity'],
                    stats['mean_energy'],
                    stats['std_energy'],
                    stats['max_displacement'],
                    stats['position_variance'],
                    stats['velocity_variance'],
                    stats['diffusion_coefficient']
                ]
                
                # Check for NaN values
                if any(np.isnan(val) or np.isinf(val) for val in target_vector):
                    print(f"  Skipping simulation {i} due to NaN/Inf values")
                    continue
                
                features.append(feature_vector)
                targets.append(target_vector)
                
                if save_trajectories:
                    trajectories.append(trajectory)
                    
            except Exception as e:
                print(f"Error in simulation {i}: {e}")
                continue
        
        # Convert to numpy arrays
        features = np.array(features)
        targets = np.array(targets)
        
        dataset = {
            'features': features,
            'targets': targets,
            'feature_names': [
                'mass', 'gamma', 'temperature', 'dt', 'n_steps',
                'initial_position', 'initial_velocity', 'force_type_encoded'
            ],
            'target_names': [
                'mean_position', 'std_position', 'mean_velocity', 'std_velocity',
                'mean_energy', 'std_energy', 'max_displacement', 
                'position_variance', 'velocity_variance', 'diffusion_coefficient'
            ],
            'n_samples': len(features)
        }
        
        if save_trajectories:
            dataset['trajectories'] = trajectories
            
        print(f"Dataset generated with {dataset['n_samples']} samples")
        return dataset
    
    def _encode_force_type(self, force_type: str) -> float:
        """Encode force type as numerical value."""
        encoding = {
            'harmonic': 0.0,
            'double_well': 1.0,
            'quartic': 2.0,
            'linear': 3.0,
            'zero': 4.0
        }
        return encoding.get(force_type, 0.0)
    
    def save_dataset(self, dataset: Dict[str, Any], filename: str = "langevin_dataset"):
        """Save dataset to disk."""
        # Save as pickle for full data
        pickle_path = self.output_dir / f"{filename}.pkl"
        with open(pickle_path, 'wb') as f:
            pickle.dump(dataset, f)
        
        # Save metadata as JSON
        metadata = {
            'feature_names': dataset['feature_names'],
            'target_names': dataset['target_names'],
            'n_samples': dataset['n_samples'],
            'features_shape': dataset['features'].shape,
            'targets_shape': dataset['targets'].shape
        }
        
        json_path = self.output_dir / f"{filename}_metadata.json"
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2)
            
        print(f"Dataset saved to {pickle_path}")
        print(f"Metadata saved to {json_path}")
        
        return pickle_path
    
    def load_dataset(self, filename: str = "langevin_dataset") -> Dict[str, Any]:
        """Load dataset from disk."""
        pickle_path = self.output_dir / f"{filename}.pkl"
        
        if not pickle_path.exists():
            raise FileNotFoundError(f"Dataset file {pickle_path} not found")
            
        with open(pickle_path, 'rb') as f:
            dataset = pickle.load(f)
            
        print(f"Dataset loaded from {pickle_path}")
        print(f"Shape: {dataset['features'].shape} -> {dataset['targets'].shape}")
        
        return dataset
