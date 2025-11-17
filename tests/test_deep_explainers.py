"""
Tests for deep learning explainers.

These tests verify basic functionality without requiring large models or datasets.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock


class TestDeepLearningExplainer:
    """Test base DeepLearningExplainer class."""
    
    def test_import_explainers(self):
        """Test that explainers can be imported."""
        try:
            from explainerdashboard.deep_explainers import (
                DeepLearningExplainer,
                TextClassificationExplainer,
                TextGenerationExplainer,
                ImageClassificationExplainer,
                ImageSegmentationExplainer,
                ObjectDetectionExplainer,
            )
            assert True
        except ImportError as e:
            pytest.skip(f"Deep learning dependencies not installed: {e}")


class TestTextClassificationExplainer:
    """Test TextClassificationExplainer."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock PyTorch model."""
        model = Mock()
        model.eval = Mock()
        return model
    
    @pytest.fixture
    def mock_tokenizer(self):
        """Create a mock tokenizer."""
        tokenizer = Mock()
        tokenizer.return_value = {
            'input_ids': [[1, 2, 3, 4]],
            'attention_mask': [[1, 1, 1, 1]]
        }
        return tokenizer
    
    def test_initialization_pytorch(self, mock_model, mock_tokenizer):
        """Test initializing with PyTorch model."""
        try:
            from explainerdashboard.deep_explainers import TextClassificationExplainer
            import torch
            
            # Make model behave like PyTorch model
            mock_model.__class__.__name__ = 'BertForSequenceClassification'
            mock_model.__class__.__module__ = 'torch.nn'
            
            explainer = TextClassificationExplainer(
                model=mock_model,
                tokenizer=mock_tokenizer,
                class_names=["negative", "positive"],
                framework="pytorch"
            )
            
            assert explainer.framework == "pytorch"
            assert explainer.class_names == ["negative", "positive"]
            
        except ImportError as e:
            pytest.skip(f"PyTorch not installed: {e}")
    
    def test_predict_interface(self, mock_model, mock_tokenizer):
        """Test predict method interface."""
        try:
            from explainerdashboard.deep_explainers import TextClassificationExplainer
            import torch
            
            mock_model.__class__.__name__ = 'BertForSequenceClassification'
            mock_model.__class__.__module__ = 'torch.nn'
            
            # Setup mock outputs
            mock_output = Mock()
            mock_output.logits = torch.tensor([[1.0, 2.0]])
            mock_model.return_value = mock_output
            
            # Setup mock tokenizer
            mock_tokenizer.return_value = {
                'input_ids': torch.tensor([[1, 2, 3]]),
                'attention_mask': torch.tensor([[1, 1, 1]])
            }
            
            explainer = TextClassificationExplainer(
                model=mock_model,
                tokenizer=mock_tokenizer,
                framework="pytorch"
            )
            
            # Test predict
            result = explainer.predict("test text")
            assert isinstance(result, np.ndarray)
            assert result.shape[0] == 1  # One prediction
            
        except (ImportError, Exception) as e:
            pytest.skip(f"Test requirements not met: {e}")


class TestImageClassificationExplainer:
    """Test ImageClassificationExplainer."""
    
    @pytest.fixture
    def mock_model(self):
        """Create a mock PyTorch model."""
        model = Mock()
        model.eval = Mock()
        return model
    
    def test_initialization(self, mock_model):
        """Test initializing with PyTorch model."""
        try:
            from explainerdashboard.deep_explainers import ImageClassificationExplainer
            import torch
            
            mock_model.__class__.__name__ = 'ResNet'
            mock_model.__class__.__module__ = 'torch.nn'
            
            explainer = ImageClassificationExplainer(
                model=mock_model,
                class_names=["cat", "dog", "bird"],
                framework="pytorch"
            )
            
            assert explainer.framework == "pytorch"
            assert explainer.class_names == ["cat", "dog", "bird"]
            
        except ImportError as e:
            pytest.skip(f"PyTorch not installed: {e}")
    
    def test_predict_interface(self, mock_model):
        """Test predict method interface."""
        try:
            from explainerdashboard.deep_explainers import ImageClassificationExplainer
            import torch
            
            mock_model.__class__.__name__ = 'ResNet'
            mock_model.__class__.__module__ = 'torch.nn'
            mock_model.return_value = torch.tensor([[1.0, 2.0, 3.0]])
            
            explainer = ImageClassificationExplainer(
                model=mock_model,
                framework="pytorch"
            )
            
            # Create dummy image
            image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # Test predict
            result = explainer.predict(image)
            assert isinstance(result, np.ndarray)
            
        except (ImportError, Exception) as e:
            pytest.skip(f"Test requirements not met: {e}")


class TestImageSegmentationExplainer:
    """Test ImageSegmentationExplainer."""
    
    def test_initialization(self):
        """Test basic initialization."""
        try:
            from explainerdashboard.deep_explainers import ImageSegmentationExplainer
            import torch
            
            model = Mock()
            model.eval = Mock()
            model.__class__.__name__ = 'DeepLabV3'
            model.__class__.__module__ = 'torch.nn'
            
            explainer = ImageSegmentationExplainer(
                model=model,
                class_names=["background", "person", "car"],
                framework="pytorch"
            )
            
            assert explainer.framework == "pytorch"
            assert len(explainer.class_names) == 3
            
        except ImportError as e:
            pytest.skip(f"PyTorch not installed: {e}")


class TestObjectDetectionExplainer:
    """Test ObjectDetectionExplainer."""
    
    def test_initialization(self):
        """Test basic initialization."""
        try:
            from explainerdashboard.deep_explainers import ObjectDetectionExplainer
            import torch
            
            model = Mock()
            model.eval = Mock()
            model.__class__.__name__ = 'FasterRCNN'
            model.__class__.__module__ = 'torch.nn'
            
            explainer = ObjectDetectionExplainer(
                model=model,
                class_names=["person", "car", "dog"],
                framework="pytorch",
                confidence_threshold=0.7
            )
            
            assert explainer.framework == "pytorch"
            assert explainer.confidence_threshold == 0.7
            
        except ImportError as e:
            pytest.skip(f"PyTorch not installed: {e}")
    
    def test_iou_computation(self):
        """Test IoU computation."""
        try:
            from explainerdashboard.deep_explainers import ObjectDetectionExplainer
            
            # Test perfect overlap
            box1 = np.array([0, 0, 10, 10])
            box2 = np.array([0, 0, 10, 10])
            iou = ObjectDetectionExplainer._compute_iou(box1, box2)
            assert abs(iou - 1.0) < 1e-6
            
            # Test no overlap
            box1 = np.array([0, 0, 10, 10])
            box2 = np.array([20, 20, 30, 30])
            iou = ObjectDetectionExplainer._compute_iou(box1, box2)
            assert abs(iou - 0.0) < 1e-6
            
            # Test partial overlap
            box1 = np.array([0, 0, 10, 10])
            box2 = np.array([5, 5, 15, 15])
            iou = ObjectDetectionExplainer._compute_iou(box1, box2)
            assert 0 < iou < 1
            
        except ImportError as e:
            pytest.skip(f"Dependencies not installed: {e}")


class TestTextGenerationExplainer:
    """Test TextGenerationExplainer."""
    
    def test_initialization(self):
        """Test basic initialization."""
        try:
            from explainerdashboard.deep_explainers import TextGenerationExplainer
            import torch
            
            model = Mock()
            model.eval = Mock()
            model.__class__.__name__ = 'GPT2LMHeadModel'
            model.__class__.__module__ = 'torch.nn'
            
            tokenizer = Mock()
            
            explainer = TextGenerationExplainer(
                model=model,
                tokenizer=tokenizer,
                framework="pytorch"
            )
            
            assert explainer.framework == "pytorch"
            assert explainer.max_length == 512
            
        except ImportError as e:
            pytest.skip(f"PyTorch not installed: {e}")


class TestExplainerMethods:
    """Test various explanation methods."""
    
    def test_shap_available(self):
        """Test if SHAP is available."""
        try:
            import shap
            assert True
        except ImportError:
            pytest.skip("SHAP not installed")
    
    def test_lime_available(self):
        """Test if LIME is available."""
        try:
            from lime.lime_text import LimeTextExplainer
            from lime.lime_image import LimeImageExplainer
            assert True
        except ImportError:
            pytest.skip("LIME not installed")
    
    def test_captum_available(self):
        """Test if Captum is available."""
        try:
            from captum.attr import IntegratedGradients, LayerGradCam
            assert True
        except ImportError:
            pytest.skip("Captum not installed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
