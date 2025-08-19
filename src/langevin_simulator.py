"""
Langevin Dynamics Simulator

This module implements the core Langevin dynamics simulation using the
stochastic differential equation:
dv/dt = -γv + √(2γkT/m)ξ(t) + F(x)/m

Where:
- γ is the friction coefficient
- m is the particle mass
- T is the temperature
- k is Boltzmann constant
- ξ(t) is white noise
- F(x) is external force
"""

import numpy as np
from typing import Dict, Tuple, Optional, Callable
from dataclasses import dataclass


@dataclass
class SimulationParameters:
    """Parameters for Langevin simulation."""
    mass: float = 1.0           # Particle mass
    gamma: float = 1.0          # Friction coefficient  
    temperature: float = 1.0    # Temperature (in units where k_B = 1)
    dt: float = 0.01           # Time step
    n_steps: int = 10000       # Number of simulation steps
    initial_position: float = 0.0
    initial_velocity: float = 0.0
    force_function: Optional[Callable[[float], float]] = None


class LangevinSimulator:
    """
    Langevin dynamics simulator using Euler-Maruyama method.
    """
    
    def __init__(self, params: SimulationParameters):
        self.params = params
        self.kb = 1.0  # Boltzmann constant (normalized)
        
    def _default_force(self, x: float) -> float:
        """Default harmonic potential: F = -kx with k=1."""
        return -x
    
    def _noise_term(self) -> float:
        """Generate noise term for Langevin equation."""
        variance = 2 * self.params.gamma * self.kb * self.params.temperature / self.params.mass
        return np.sqrt(variance / self.params.dt) * np.random.normal()
    
    def run_simulation(self) -> Dict[str, np.ndarray]:
        """
        Run Langevin simulation and return trajectory data.
        
        Returns:
            Dictionary containing time, position, velocity, and energy arrays
        """
        # Initialize arrays
        times = np.zeros(self.params.n_steps)
        positions = np.zeros(self.params.n_steps)
        velocities = np.zeros(self.params.n_steps)
        energies = np.zeros(self.params.n_steps)
        
        # Set initial conditions
        positions[0] = self.params.initial_position
        velocities[0] = self.params.initial_velocity
        
        # Choose force function
        force_func = self.params.force_function or self._default_force
        
        # Run simulation
        for i in range(1, self.params.n_steps):
            x, v = positions[i-1], velocities[i-1]
            t = times[i-1]
            
            # Calculate force
            force = force_func(x)
            
            # Langevin equation: dv/dt = -γv + F/m + noise
            dv_dt = (-self.params.gamma * v + 
                    force / self.params.mass + 
                    self._noise_term())
            
            # Update velocity and position using Euler method
            velocities[i] = v + dv_dt * self.params.dt
            positions[i] = x + velocities[i] * self.params.dt
            times[i] = t + self.params.dt
            
            # Calculate total energy (kinetic + potential)
            kinetic_energy = 0.5 * self.params.mass * velocities[i]**2
            potential_energy = 0.5 * positions[i]**2  # For harmonic potential
            energies[i] = kinetic_energy + potential_energy
        
        return {
            'time': times,
            'position': positions,
            'velocity': velocities,
            'energy': energies,
            'parameters': {
                'mass': self.params.mass,
                'gamma': self.params.gamma,
                'temperature': self.params.temperature,
                'dt': self.params.dt,
                'n_steps': self.params.n_steps
            }
        }
    
    def calculate_statistics(self, trajectory: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Calculate statistical properties of the trajectory.
        
        Args:
            trajectory: Result from run_simulation()
            
        Returns:
            Dictionary of statistical measures
        """
        positions = trajectory['position']
        velocities = trajectory['velocity']
        energies = trajectory['energy']
        
        # Skip initial equilibration (first 20% of data)
        eq_idx = len(positions) // 5
        pos_eq = positions[eq_idx:]
        vel_eq = velocities[eq_idx:]
        energy_eq = energies[eq_idx:]
        
        stats = {
            'mean_position': np.mean(pos_eq),
            'std_position': np.std(pos_eq),
            'mean_velocity': np.mean(vel_eq),
            'std_velocity': np.std(vel_eq),
            'mean_energy': np.mean(energy_eq),
            'std_energy': np.std(energy_eq),
            'max_displacement': np.max(np.abs(pos_eq)),
            'position_variance': np.var(pos_eq),
            'velocity_variance': np.var(vel_eq),
            'diffusion_coefficient': self._estimate_diffusion(pos_eq, trajectory['time'][eq_idx:])
        }
        
        return stats
    
    def _estimate_diffusion(self, positions: np.ndarray, times: np.ndarray) -> float:
        """Estimate diffusion coefficient from mean squared displacement."""
        if len(positions) < 100:
            return 0.0
            
        # Calculate MSD for different lag times
        max_lag = min(len(positions) // 4, 1000)
        msd_values = []
        lag_times = []
        
        for lag in range(1, max_lag, 10):
            if lag >= len(positions):
                break
            displacements = positions[lag:] - positions[:-lag]
            msd = np.mean(displacements**2)
            if np.isfinite(msd):  # Only add finite values
                msd_values.append(msd)
                lag_times.append(times[lag] - times[0])
        
        if len(msd_values) < 2:
            return 0.0
            
        # Linear fit: MSD = 2Dt (for 1D)
        try:
            slope, _ = np.polyfit(lag_times, msd_values, 1)
            if np.isfinite(slope):
                return max(0.0, slope / 2.0)  # Ensure non-negative
            else:
                return 0.0
        except:
            return 0.0


def create_force_functions() -> Dict[str, Callable[[float], float]]:
    """
    Create different force functions for various potentials.
    
    Returns:
        Dictionary of force functions
    """
    return {
        'harmonic': lambda x: -x,
        'double_well': lambda x: 4*x**3 - 4*x,
        'quartic': lambda x: -4*x**3,
        'linear': lambda x: -0.5,
        'zero': lambda x: 0.0
    }
