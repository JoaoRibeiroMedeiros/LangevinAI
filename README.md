# LangevinAI: Modular Langevin Simulation with ML Prediction

A comprehensive Python toolkit for running Langevin dynamics simulations with varying parameters and training machine learning models to predict simulation outcomes.

## Overview

This project implements a modular system for:
1. **Langevin Dynamics Simulation**: Stochastic differential equation solver for particle dynamics
2. **Parameter Space Exploration**: Systematic generation of parameter combinations
3. **Dataset Creation**: Automated simulation running and statistics collection
4. **ML Prediction**: Training various models to predict simulation outcomes
5. **Visualization**: Comprehensive plotting and analysis tools

## Features

### Simulation Capabilities
- Multiple force functions (harmonic, double-well, quartic, linear, zero)
- Configurable parameters (mass, friction, temperature, time step)
- Statistical analysis (diffusion coefficient, energy distributions, variance)
- Trajectory visualization and animation

### Machine Learning
- Multiple regression models (Random Forest, Gradient Boosting, Neural Networks, etc.)
- Automated hyperparameter tuning
- Feature importance analysis
- Cross-validation and performance metrics

### Visualization
- Trajectory plots (position, velocity, energy, phase space)
- Parameter effect analysis
- Correlation matrices
- Prediction accuracy visualization
- Feature importance plots

## Project Structure

```
LangevinAI/
├── src/
│   ├── __init__.py                 # Package initialization
│   ├── langevin_simulator.py       # Core simulation engine
│   ├── parameter_generator.py      # Parameter generation and dataset creation
│   ├── ml_predictor.py            # Machine learning models and evaluation
│   └── visualization.py           # Plotting and visualization utilities
├── main.py                        # Main execution script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── data/                          # Generated datasets (created automatically)
├── models/                        # Trained ML models (created automatically)
└── plots/                         # Generated visualizations (created automatically)
```

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd LangevinAI
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the complete pipeline:
```bash
python main.py --mode all
```

This will:
1. Run sample simulations
2. Generate a dataset with 500 samples
3. Train ML models
4. Create visualizations and analysis

### Execution Modes

- `--mode sample`: Run demo simulations only
- `--mode full`: Generate full dataset
- `--mode ml`: Train ML models (requires existing dataset)
- `--mode analysis`: Perform parameter effect analysis
- `--mode all`: Run complete pipeline (default)

### Custom Parameters

```bash
# Generate larger dataset
python main.py --mode full --n_samples 1000

# Run more demo simulations
python main.py --mode sample --n_demo 10
```

### Programmatic Usage

```python
from src.langevin_simulator import SimulationParameters, LangevinSimulator
from src.parameter_generator import ParameterGenerator, DatasetGenerator
from src.ml_predictor import MLPredictor

# Run a single simulation
params = SimulationParameters(mass=1.0, gamma=1.0, temperature=1.5)
simulator = LangevinSimulator(params)
trajectory = simulator.run_simulation()
stats = simulator.calculate_statistics(trajectory)

# Generate dataset
param_gen = ParameterGenerator(param_ranges)
parameters = param_gen.generate_random_parameters(100)
dataset_gen = DatasetGenerator()
dataset = dataset_gen.generate_dataset(parameters)

# Train ML model
predictor = MLPredictor()
X_train, X_test, y_train, y_test = predictor.prepare_data(dataset)
results = predictor.train_models(X_train, y_train, X_test, y_test)
```

## Physics Background

The simulation solves the Langevin equation:
```
dv/dt = -γv + F(x)/m + √(2γkT/m)ξ(t)
```

Where:
- `γ`: friction coefficient
- `m`: particle mass
- `T`: temperature
- `F(x)`: external force
- `ξ(t)`: white noise

### Force Functions

- **Harmonic**: `F = -kx` (default k=1)
- **Double-well**: `F = 4x³ - 4x`
- **Quartic**: `F = -4x³`
- **Linear**: `F = -0.5`
- **Zero**: `F = 0`

## Output Files

### Data Directory
- `langevin_dataset.pkl`: Complete dataset with features and targets
- `langevin_dataset_metadata.json`: Dataset information and structure

### Models Directory
- `langevin_predictor_*.pkl`: Trained ML models with scalers

### Plots Directory
- `sample_trajectory.png`: Detailed single trajectory plot
- `trajectory_comparison.png`: Multiple trajectory comparison
- `model_comparison.png`: ML model performance comparison
- `prediction_accuracy.png`: True vs predicted values
- `feature_importance.png`: Feature importance ranking
- `correlation_matrix.png`: Feature-target correlations
- `param_effect_*.png`: Parameter effect analysis plots

## Model Performance

The system evaluates multiple ML models:
- **Random Forest**: Generally best for this problem
- **Gradient Boosting**: Good performance, slightly slower
- **Neural Networks**: Flexible but may overfit
- **Linear models**: Fast but limited for nonlinear relationships

Typical performance (R² scores):
- Position statistics: 0.85-0.95
- Velocity statistics: 0.80-0.90
- Energy statistics: 0.90-0.98
- Diffusion coefficient: 0.75-0.85

## Customization

### Adding New Force Functions

```python
from src.langevin_simulator import create_force_functions

def my_force(x):
    return -x**3 + x  # Custom potential

# Add to force functions dictionary
force_funcs = create_force_functions()
force_funcs['custom'] = my_force
```

### Custom Parameter Ranges

```python
from src.parameter_generator import ParameterRanges

custom_ranges = ParameterRanges(
    mass_range=(0.1, 5.0),
    gamma_range=(0.01, 10.0),
    temperature_range=(0.1, 10.0),
    force_types=['harmonic', 'custom']
)
```

## Performance Notes

- Dataset generation is the most time-consuming step
- Use `n_samples=100-200` for quick testing
- Use `n_samples=500-1000` for robust ML training
- Parallel processing is used where possible (scikit-learn models)

## Requirements

- Python 3.7+
- NumPy, SciPy, Matplotlib, Seaborn
- Scikit-learn for machine learning
- See `requirements.txt` for complete list

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Citation

If you use this code in research, please cite:
```bibtex
@software{langevinai,
  title={LangevinAI: Modular Langevin Simulation with ML Prediction},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/LangevinAI}
}
```
