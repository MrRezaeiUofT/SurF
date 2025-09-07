import json
import matplotlib.pyplot as plt
import numpy as np
import os

def load_and_plot_results(json_filename):
    """
    Load JSON file and create bar plots comparing time_rmse and type_accuracy across trials
    
    Args:
        json_filename (str): Path to the JSON file containing trial results
    """
    
    # Load JSON data
    with open(json_filename, 'r') as f:
        data = json.load(f)
    
    # Extract data for plotting
    trial_numbers = [trial['trial_number'] for trial in data]
    time_rmse_values = [trial['test_metrics']['time_rmse'] for trial in data]
    type_accuracy_values = [trial['test_metrics']['type_accuracy'] for trial in data]
    
    # Create configuration labels for x-axis
    config_labels = []
    for trial in data:
        params = trial['optimized_params']
        label = f"Trial {trial['trial_number']}\n"
        label += f"dim:{params['hidden_dim']}, layers:{params['num_layers']}\n"
        label += f"bs:{params['batch_size']}, lr:{params['learning_rate']:.1e}"
        config_labels.append(label)
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Time RMSE comparison
    bars1 = ax1.bar(range(len(trial_numbers)), time_rmse_values, 
                    color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(trial_numbers)],
                    alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax1.set_title('Time RMSE Across Different Configurations', fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlabel('Trial Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Time RMSE', fontsize=12, fontweight='bold')
    ax1.set_xticks(range(len(trial_numbers)))
    ax1.set_xticklabels(config_labels, rotation=45, ha='right', fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars1, time_rmse_values)):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Type Accuracy comparison
    bars2 = ax2.bar(range(len(trial_numbers)), type_accuracy_values,
                    color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(trial_numbers)],
                    alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax2.set_title('Type Prediction Accuracy Across Different Configurations', fontsize=14, fontweight='bold', pad=20)
    ax2.set_xlabel('Trial Configuration', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Type Accuracy', fontsize=12, fontweight='bold')
    ax2.set_xticks(range(len(trial_numbers)))
    ax2.set_xticklabels(config_labels, rotation=45, ha='right', fontsize=8)
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, 1)  # Set y-axis from 0 to 1 for accuracy
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars2, type_accuracy_values)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save the plot in the same directory as the JSON file
    json_dir = os.path.dirname(os.path.abspath(json_filename))
    output_filename = os.path.join(json_dir, 'hyperparameter_comparison_plots.png')
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    
    print(f"Plots saved to: {output_filename}")
    
    # Display summary statistics
    print("\nSummary Statistics:")
    print(f"Best Time RMSE: {min(time_rmse_values):.4f} (Trial {trial_numbers[time_rmse_values.index(min(time_rmse_values))]})")
    print(f"Best Type Accuracy: {max(type_accuracy_values):.4f} (Trial {trial_numbers[type_accuracy_values.index(max(type_accuracy_values))]})")
    
    # Show the plot
    plt.show()

# Main execution
if __name__ == "__main__":
    # Replace 'your_file.json' with the actual filename
    json_file = 'hyperopt_results/surf_hyperopt_taxi/all_trials_taxi.json'  # Change this to your actual JSON filename
    
    try:
        load_and_plot_results(json_file)
    except FileNotFoundError:
        print(f"Error: Could not find the file '{json_file}'")
        print("Please make sure the JSON file is in the current directory and update the filename in the script.")
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in '{json_file}'")
    except KeyError as e:
        print(f"Error: Missing expected key in JSON data: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")