__version__ = "0.5.1"

from .explainers import ClassifierExplainer, RegressionExplainer  # noqa
from .dashboards import ExplainerDashboard, ExplainerHub, InlineExplainer  # noqa

# Deep Learning Explainers for PyTorch and TensorFlow
try:
    from .deep_explainers import (  # noqa
        DeepLearningExplainer,
        TextClassificationExplainer,
        TextGenerationExplainer,
        ImageClassificationExplainer,
        ImageSegmentationExplainer,
        ObjectDetectionExplainer,
    )
except ImportError as e:
    import warnings
    warnings.warn(
        f"Deep learning explainers not available. "
        f"Install PyTorch/TensorFlow and additional dependencies: {e}"
    )
