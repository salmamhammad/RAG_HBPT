# analytics/__init__.py

from .analysis_json import convert_to_json_serializable, generate_analysis_json, save_analysis_json
from .clustering import run_kmeans
from .correlation import compute_correlations
from .dataframe_profiler import profile_dataframe
from .descriptive_stats import compute_descriptive_stats
from .feature_importance import compute_feature_importance
from .hypothesis_testing import run_hypothesis_tests
from .regression import run_linear_regression
from .survival import run_survival_analysis
from .visualization import plot_numeric_histograms


__all__ = [
    'convert_to_json_serializable',
    'generate_analysis_json',
    'save_analysis_json',
    'run_kmeans',
    'compute_correlations',
    'profile_dataframe',
    'compute_descriptive_stats',
    'compute_feature_importance',
    'run_hypothesis_tests',   
    'run_linear_regression', 
    'run_survival_analysis', 
    'plot_numeric_histograms'
]