"""
Package src pour la détection du cancer du sein
"""

from .data_preprocessing import (
    load_and_clean_data,
    prepare_features,
    detect_outliers_iqr,
    save_processed_data
)

from .models import BreastCancerModels
# Note: get_model_config est optionnel
try:
    from .models import get_model_config
except ImportError:
    # Fonction non critique, on peut continuer sans
    def get_model_config():
        return {}

from .visualization import (
    create_comparison_chart,
    create_summary_report,
    plot_confusion_matrices
)

__version__ = '1.0.0'
__author__ = 'Équipe de Data Science'
__email__ = 'contact@breastcancerdetection.ai'

__all__ = [
    'load_and_clean_data',
    'prepare_features',
    'detect_outliers_iqr',
    'save_processed_data',
    'BreastCancerModels',
    'get_model_config',
    'create_comparison_chart',
    'create_summary_report',
    'plot_confusion_matrices'
]