"""
Stacking Ensemble Prediction Framework - Main Entry Point

This script provides a unified interface to run all modules in the framework.
Run individual modules or the entire pipeline.

Usage:
    python main.py --module arima_difficult
    python main.py --module lstm
    python main.py --module all
"""

import argparse
import sys
import os

MODULES = {
    'arima_difficult': 'ARIMAdifficult.py',
    'arima_easy': 'ARIMAeasy.py',
    'lstm': 'LSTM.py',
    'lstm_sensitivity': 'LSTMkeshihua1.py',
    'pca': 'PCA.py',
    'pca_easy': 'PCAEasy.py',
    'bp': 'bp.py',
    'random_forest': 'sjslGSRF.py',
    'xgboost': 'xg.py',
}


def run_module(module_name):
    """Run a specific module by name."""
    if module_name not in MODULES:
        print(f"Error: Unknown module '{module_name}'")
        print(f"Available modules: {', '.join(MODULES.keys())}")
        sys.exit(1)

    script_path = MODULES[module_name]
    if not os.path.exists(script_path):
        print(f"Error: Script '{script_path}' not found")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"Running module: {module_name}")
    print(f"Script: {script_path}")
    print(f"{'='*60}\n")

    os.system(f"python {script_path}")


def run_all():
    """Run all modules sequentially."""
    print("\n" + "="*60)
    print("Stacking Ensemble Prediction Framework - Full Pipeline")
    print("="*60 + "\n")

    for module_name in MODULES:
        try:
            run_module(module_name)
        except KeyboardInterrupt:
            print(f"\nInterrupted by user at module: {module_name}")
            sys.exit(0)
        except Exception as e:
            print(f"\nError running {module_name}: {e}")
            continue

    print("\n" + "="*60)
    print("All modules completed!")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Stacking Ensemble Prediction Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available modules:
  arima_difficult    ARIMA auto-parameter search prediction
  arima_easy         ARIMA fixed-parameter quick prediction
  lstm               LSTM time series prediction
  lstm_sensitivity   LSTM hyperparameter sensitivity analysis
  pca                PCA dimensionality reduction + KMeans + LSTM
  pca_easy           PCA factor weight analysis
  bp                 BP neural network classification
  random_forest      Random Forest grid search optimization
  xgboost            XGBoost regression prediction
        """
    )

    parser.add_argument(
        '--module', '-m',
        type=str,
        default='all',
        help='Module to run (default: all)'
    )

    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List all available modules'
    )

    args = parser.parse_args()

    if args.list:
        print("Available modules:")
        for name, script in MODULES.items():
            print(f"  {name:20s} -> {script}")
        return

    if args.module == 'all':
        run_all()
    else:
        run_module(args.module)


if __name__ == '__main__':
    main()
