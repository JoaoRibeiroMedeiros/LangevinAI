"""
Visualization utilities for Langevin simulations and ML results.

This module provides functions to create plots and visualizations for
trajectory data, parameter relationships, and ML model performance.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
from matplotlib.animation import FuncAnimation
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class LangevinVisualizer:
    """Visualization tools for Langevin simulation data."""
    
    def __init__(self, output_dir: str = "plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def plot_trajectory(self, trajectory: Dict[str, np.ndarray], 
                       save_path: Optional[str] = None) -> None:
        """
        Plot simulation trajectory (position, velocity, energy vs time).
        
        Args:
            trajectory: Result from LangevinSimulator.run_simulation()
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Langevin Dynamics Trajectory', fontsize=16)
        
        time = trajectory['time']
        
        # Position vs time
        axes[0, 0].plot(time, trajectory['position'], 'b-', alpha=0.7, linewidth=1)
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Position')
        axes[0, 0].set_title('Position Evolution')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Velocity vs time
        axes[0, 1].plot(time, trajectory['velocity'], 'r-', alpha=0.7, linewidth=1)
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Velocity')
        axes[0, 1].set_title('Velocity Evolution')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Energy vs time
        axes[1, 0].plot(time, trajectory['energy'], 'g-', alpha=0.7, linewidth=1)
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Energy')
        axes[1, 0].set_title('Energy Evolution')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Phase space plot
        axes[1, 1].plot(trajectory['position'], trajectory['velocity'], 
                       'purple', alpha=0.6, linewidth=1)
        axes[1, 1].set_xlabel('Position')
        axes[1, 1].set_ylabel('Velocity')
        axes[1, 1].set_title('Phase Space')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add parameter info
        params = trajectory['parameters']
        param_text = f"m={params['mass']:.2f}, γ={params['gamma']:.2f}, T={params['temperature']:.2f}"
        fig.text(0.02, 0.02, param_text, fontsize=10, alpha=0.7)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
    
    def plot_multiple_trajectories(self, trajectories: List[Dict[str, np.ndarray]], 
                                 labels: Optional[List[str]] = None,
                                 save_path: Optional[str] = None) -> None:
        """
        Plot multiple trajectories for comparison.
        
        Args:
            trajectories: List of trajectory dictionaries
            labels: Labels for each trajectory
            save_path: Path to save plot
        """
        if labels is None:
            labels = [f"Trajectory {i+1}" for i in range(len(trajectories))]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Multiple Trajectory Comparison', fontsize=16)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(trajectories)))
        
        for i, (traj, label) in enumerate(zip(trajectories, labels)):
            time = traj['time']
            color = colors[i]
            
            # Position
            axes[0, 0].plot(time, traj['position'], color=color, 
                          label=label, alpha=0.7, linewidth=1)
            
            # Velocity
            axes[0, 1].plot(time, traj['velocity'], color=color, 
                          label=label, alpha=0.7, linewidth=1)
            
            # Energy
            axes[1, 0].plot(time, traj['energy'], color=color, 
                          label=label, alpha=0.7, linewidth=1)
            
            # Phase space
            axes[1, 1].plot(traj['position'], traj['velocity'], color=color, 
                          label=label, alpha=0.7, linewidth=1)
        
        # Set labels and titles
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Position')
        axes[0, 0].set_title('Position Evolution')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('Time')
        axes[0, 1].set_ylabel('Velocity')
        axes[0, 1].set_title('Velocity Evolution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Energy')
        axes[1, 0].set_title('Energy Evolution')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_xlabel('Position')
        axes[1, 1].set_ylabel('Velocity')
        axes[1, 1].set_title('Phase Space')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
    
    def plot_parameter_effects(self, dataset: Dict[str, Any], 
                             param_idx: int = 0, target_idx: int = 0,
                             save_path: Optional[str] = None) -> None:
        """
        Plot how a parameter affects a target variable.
        
        Args:
            dataset: Dataset from DatasetGenerator
            param_idx: Index of parameter to analyze
            target_idx: Index of target variable to analyze
            save_path: Path to save plot
        """
        features = dataset['features']
        targets = dataset['targets']
        feature_names = dataset['feature_names']
        target_names = dataset['target_names']
        
        param_values = features[:, param_idx]
        target_values = targets[:, target_idx]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Scatter plot
        ax1.scatter(param_values, target_values, alpha=0.6, s=20)
        ax1.set_xlabel(feature_names[param_idx])
        ax1.set_ylabel(target_names[target_idx])
        ax1.set_title(f'{target_names[target_idx]} vs {feature_names[param_idx]}')
        ax1.grid(True, alpha=0.3)
        
        # Binned statistics
        n_bins = 20
        bin_edges = np.linspace(param_values.min(), param_values.max(), n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_means = []
        bin_stds = []
        
        for i in range(n_bins):
            mask = (param_values >= bin_edges[i]) & (param_values < bin_edges[i + 1])
            if np.sum(mask) > 0:
                bin_means.append(np.mean(target_values[mask]))
                bin_stds.append(np.std(target_values[mask]))
            else:
                bin_means.append(np.nan)
                bin_stds.append(np.nan)
        
        bin_means = np.array(bin_means)
        bin_stds = np.array(bin_stds)
        
        # Plot binned statistics
        ax2.errorbar(bin_centers, bin_means, yerr=bin_stds, 
                    fmt='o-', capsize=5, capthick=2, alpha=0.8)
        ax2.set_xlabel(feature_names[param_idx])
        ax2.set_ylabel(f'Mean {target_names[target_idx]}')
        ax2.set_title(f'Binned {target_names[target_idx]} vs {feature_names[param_idx]}')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
    
    def plot_correlation_matrix(self, dataset: Dict[str, Any], 
                              save_path: Optional[str] = None) -> None:
        """
        Plot correlation matrix between all features and targets.
        
        Args:
            dataset: Dataset from DatasetGenerator
            save_path: Path to save plot
        """
        features = dataset['features']
        targets = dataset['targets']
        feature_names = dataset['feature_names']
        target_names = dataset['target_names']
        
        # Combine features and targets
        all_data = np.hstack([features, targets])
        all_names = feature_names + target_names
        
        # Calculate correlation matrix
        corr_matrix = np.corrcoef(all_data.T)
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(range(len(all_names)))
        ax.set_yticks(range(len(all_names)))
        ax.set_xticklabels(all_names, rotation=45, ha='right')
        ax.set_yticklabels(all_names)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation Coefficient')
        
        # Add correlation values as text
        for i in range(len(all_names)):
            for j in range(len(all_names)):
                text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                             ha='center', va='center', 
                             color='white' if abs(corr_matrix[i, j]) > 0.5 else 'black',
                             fontsize=8)
        
        ax.set_title('Feature-Target Correlation Matrix')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
    
    def plot_prediction_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray,
                               target_names: List[str],
                               save_path: Optional[str] = None) -> None:
        """
        Plot prediction accuracy for multiple targets.
        
        Args:
            y_true: True target values
            y_pred: Predicted target values
            target_names: Names of target variables
            save_path: Path to save plot
        """
        n_targets = y_true.shape[1]
        n_cols = 3
        n_rows = (n_targets + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_targets):
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col]
            
            # Scatter plot of true vs predicted
            ax.scatter(y_true[:, i], y_pred[:, i], alpha=0.6, s=20)
            
            # Perfect prediction line
            min_val = min(y_true[:, i].min(), y_pred[:, i].min())
            max_val = max(y_true[:, i].max(), y_pred[:, i].max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            
            # Calculate R²
            r2 = 1 - np.sum((y_true[:, i] - y_pred[:, i])**2) / np.sum((y_true[:, i] - np.mean(y_true[:, i]))**2)
            
            ax.set_xlabel(f'True {target_names[i]}')
            ax.set_ylabel(f'Predicted {target_names[i]}')
            ax.set_title(f'{target_names[i]} (R² = {r2:.3f})')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_targets, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
    
    def plot_feature_importance(self, importance_dict: Dict[str, float],
                              save_path: Optional[str] = None) -> None:
        """
        Plot feature importance as a horizontal bar chart.
        
        Args:
            importance_dict: Dictionary of feature importances
            save_path: Path to save plot
        """
        if not importance_dict:
            print("No feature importance data to plot")
            return
        
        features = list(importance_dict.keys())
        importances = list(importance_dict.values())
        
        # Sort by importance
        sorted_idx = np.argsort(importances)
        sorted_features = [features[i] for i in sorted_idx]
        sorted_importances = [importances[i] for i in sorted_idx]
        
        fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.4)))
        
        bars = ax.barh(range(len(sorted_features)), sorted_importances, 
                      color='skyblue', alpha=0.7)
        
        ax.set_yticks(range(len(sorted_features)))
        ax.set_yticklabels(sorted_features)
        ax.set_xlabel('Feature Importance')
        ax.set_title('Feature Importance Ranking')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, importance) in enumerate(zip(bars, sorted_importances)):
            ax.text(bar.get_width() + max(sorted_importances) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{importance:.3f}', va='center', ha='left', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(self.output_dir / save_path, dpi=300, bbox_inches='tight')
            
        plt.show()
    
    def create_animation(self, trajectory: Dict[str, np.ndarray], 
                        save_path: Optional[str] = None) -> None:
        """
        Create animation of particle motion.
        
        Args:
            trajectory: Result from LangevinSimulator.run_simulation()
            save_path: Path to save animation (as GIF)
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        time = trajectory['time']
        position = trajectory['position']
        velocity = trajectory['velocity']
        
        # Set up plots
        ax1.set_xlim(time.min(), time.max())
        ax1.set_ylim(position.min() * 1.1, position.max() * 1.1)
        ax1.set_xlabel('Time')
        ax1.set_ylabel('Position')
        ax1.set_title('Position vs Time')
        ax1.grid(True, alpha=0.3)
        
        ax2.set_xlim(position.min() * 1.1, position.max() * 1.1)
        ax2.set_ylim(velocity.min() * 1.1, velocity.max() * 1.1)
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Velocity')
        ax2.set_title('Phase Space')
        ax2.grid(True, alpha=0.3)
        
        # Initialize empty lines
        line1, = ax1.plot([], [], 'b-', alpha=0.7)
        point1, = ax1.plot([], [], 'ro', markersize=8)
        
        line2, = ax2.plot([], [], 'purple', alpha=0.7)
        point2, = ax2.plot([], [], 'ro', markersize=8)
        
        def animate(frame):
            # Update position vs time plot
            line1.set_data(time[:frame+1], position[:frame+1])
            point1.set_data([time[frame]], [position[frame]])
            
            # Update phase space plot
            line2.set_data(position[:frame+1], velocity[:frame+1])
            point2.set_data([position[frame]], [velocity[frame]])
            
            return line1, point1, line2, point2
        
        # Create animation (sample every 10th frame for speed)
        frames = range(0, len(time), 10)
        anim = FuncAnimation(fig, animate, frames=frames, 
                           interval=50, blit=True, repeat=True)
        
        if save_path:
            anim.save(self.output_dir / save_path, writer='pillow', fps=20)
            print(f"Animation saved to {self.output_dir / save_path}")
        
        plt.tight_layout()
        plt.show()
        
        return anim
