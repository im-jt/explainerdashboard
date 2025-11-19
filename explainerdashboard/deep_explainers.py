"""
Deep Learning Explainers for PyTorch and TensorFlow models.

This module provides explainability support for:
- Text Classification
- Text Generation
- Image Classification
- Image Segmentation
- Object Detection
"""

__all__ = [
    "DeepLearningExplainer",
    "TextClassificationExplainer",
    "TextGenerationExplainer", 
    "ImageClassificationExplainer",
    "ImageSegmentationExplainer",
    "ObjectDetectionExplainer",
]

import warnings
from abc import ABC, abstractmethod
from typing import Dict, List, Union, Callable, Optional, Tuple, Any
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    warnings.warn("PyTorch not available. Install with: pip install torch")

try:
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    warnings.warn("TensorFlow not available. Install with: pip install tensorflow")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not available. Install with: pip install shap")

try:
    from lime.lime_text import LimeTextExplainer
    from lime.lime_image import LimeImageExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    warnings.warn("LIME not available. Install with: pip install lime")

try:
    from captum.attr import (
        IntegratedGradients,
        LayerGradCam,
        LayerAttribution,
        Saliency,
        DeepLift,
        GradientShap,
        Occlusion,
        LayerActivation,
        LayerConductance,
    )
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    warnings.warn("Captum not available. Install with: pip install captum")

from .explainer_methods import safe_isinstance


class DeepLearningExplainer(ABC):
    """Base class for deep learning model explainers."""
    
    def __init__(
        self,
        model: Union['torch.nn.Module', 'tf.keras.Model'],
        framework: str = "auto",
        device: str = "cpu",
        target_layer: Optional[Union[str, Any]] = None,
    ):
        """
        Initialize Deep Learning Explainer.
        
        Args:
            model: PyTorch nn.Module or TensorFlow/Keras Model
            framework: 'pytorch', 'tensorflow', or 'auto' to detect automatically
            device: Device to run computations on ('cpu', 'cuda', etc.)
            target_layer: Target layer for layer-based explanations (e.g., Grad-CAM)
        """
        self.model = model
        self.device = device
        self.target_layer = target_layer
        
        # Auto-detect framework
        if framework == "auto":
            if PYTORCH_AVAILABLE and isinstance(model, nn.Module):
                self.framework = "pytorch"
            elif TENSORFLOW_AVAILABLE and isinstance(model, (tf.keras.Model, tf.Module)):
                self.framework = "tensorflow"
            else:
                raise ValueError(
                    "Could not auto-detect framework. Please specify 'pytorch' or 'tensorflow'"
                )
        else:
            self.framework = framework.lower()
            
        if self.framework not in ["pytorch", "tensorflow"]:
            raise ValueError("Framework must be 'pytorch' or 'tensorflow'")
            
        # Setup model for evaluation
        self._setup_model()
        
    def _setup_model(self):
        """Setup model for evaluation mode."""
        if self.framework == "pytorch":
            self.model.eval()
            if self.device == "cuda" and torch.cuda.is_available():
                self.model = self.model.to(self.device)
        elif self.framework == "tensorflow":
            # TensorFlow models are already in inference mode by default
            pass
            
    @abstractmethod
    def explain(self, inputs, **kwargs):
        """Generate explanations for inputs."""
        pass
    
    @abstractmethod
    def predict(self, inputs):
        """Generate predictions for inputs."""
        pass


class TextClassificationExplainer(DeepLearningExplainer):
    """
    Explainer for text classification models (PyTorch/TensorFlow).
    
    Supports:
    - SHAP text explanations
    - LIME text explanations  
    - Attention weight visualization
    - Integrated Gradients
    """
    
    def __init__(
        self,
        model: Union['torch.nn.Module', 'tf.keras.Model'],
        tokenizer: Optional[Any] = None,
        class_names: Optional[List[str]] = None,
        framework: str = "auto",
        device: str = "cpu",
        max_length: int = 512,
    ):
        """
        Initialize Text Classification Explainer.
        
        Args:
            model: Text classification model
            tokenizer: Tokenizer for text preprocessing
            class_names: Names of output classes
            framework: 'pytorch', 'tensorflow', or 'auto'
            device: Device for computation
            max_length: Maximum sequence length
        """
        super().__init__(model, framework, device)
        self.tokenizer = tokenizer
        self.class_names = class_names or []
        self.max_length = max_length
        
    def predict(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Generate predictions for text inputs.
        
        Args:
            texts: Single text or list of texts
            
        Returns:
            Prediction probabilities
        """
        if isinstance(texts, str):
            texts = [texts]
            
        if self.framework == "pytorch":
            return self._predict_pytorch(texts)
        else:
            return self._predict_tensorflow(texts)
            
    def _predict_pytorch(self, texts: List[str]) -> np.ndarray:
        """PyTorch prediction."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required for this functionality")
            
        # Tokenize
        if self.tokenizer is not None:
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        else:
            raise ValueError("Tokenizer is required for text classification")
            
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs
            probs = torch.softmax(logits, dim=-1)
            
        return probs.cpu().numpy()
        
    def _predict_tensorflow(self, texts: List[str]) -> np.ndarray:
        """TensorFlow prediction."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for this functionality")
            
        # Tokenize
        if self.tokenizer is not None:
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="tf"
            )
        else:
            raise ValueError("Tokenizer is required for text classification")
            
        # Predict
        outputs = self.model(inputs, training=False)
        if hasattr(outputs, 'logits'):
            logits = outputs.logits
        else:
            logits = outputs
        probs = tf.nn.softmax(logits, axis=-1)
        
        return probs.numpy()
        
    def explain(
        self,
        text: str,
        method: str = "shap",
        target_class: Optional[int] = None,
        num_samples: int = 100,
    ) -> Dict[str, Any]:
        """
        Generate explanations for text classification.
        
        Args:
            text: Input text to explain
            method: Explanation method ('shap', 'lime', 'attention', 'integrated_gradients')
            target_class: Target class to explain (None for predicted class)
            num_samples: Number of samples for perturbation-based methods
            
        Returns:
            Dictionary with explanation results
        """
        if method == "shap":
            return self._explain_shap(text, target_class, num_samples)
        elif method == "lime":
            return self._explain_lime(text, target_class, num_samples)
        elif method == "attention":
            return self._explain_attention(text)
        elif method == "integrated_gradients":
            return self._explain_integrated_gradients(text, target_class)
        elif method == "embedding":
            return self._explain_embedding(text)
        else:
            raise ValueError(f"Unknown explanation method: {method}")

    def get_embeddings(self, text: str) -> np.ndarray:
        """Extract embeddings (CLS token) for text."""
        if self.framework != "pytorch":
            raise NotImplementedError("Embeddings currently only supported for PyTorch")
            
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass to get hidden states
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
            
        # Get last hidden state
        if hasattr(outputs, 'hidden_states'):
            last_hidden_state = outputs.hidden_states[-1]
        elif hasattr(outputs, 'last_hidden_state'):
            last_hidden_state = outputs.last_hidden_state
        else:
            # Fallback: try to find hidden states in output
            # This depends heavily on the model architecture
            raise ValueError("Could not find hidden states in model output")
            
        # Get CLS token (first token) embedding
        cls_embedding = last_hidden_state[:, 0, :].cpu().numpy()
        
        return cls_embedding[0]

    def _explain_embedding(self, text: str) -> Dict:
        """Visualize text embedding."""
        embedding = self.get_embeddings(text)
        
        # Get prediction for context
        pred = self.predict(text)[0]
        pred_class = np.argmax(pred)
        
        return {
            "method": "embedding",
            "text": text,
            "prediction": pred,
            "predicted_class": pred_class,
            "embedding": embedding,
            "class_names": self.class_names,
        }
            
    def _explain_shap(self, text: str, target_class: Optional[int], num_samples: int) -> Dict:
        """Generate SHAP explanations."""
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required. Install with: pip install shap")
            
        # Create prediction wrapper
        def predict_fn(texts):
            return self.predict(texts)
            
        # Create SHAP explainer
        explainer = shap.Explainer(predict_fn, algorithm="permutation")
        
        # Generate explanation
        shap_values = explainer([text])
        
        # Get prediction
        pred = self.predict(text)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        return {
            "method": "shap",
            "text": text,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "shap_values": shap_values.values[0, :, target_class],
            "tokens": text.split(),  # Simple tokenization
            "class_names": self.class_names,
        }
        
    def _explain_lime(self, text: str, target_class: Optional[int], num_samples: int) -> Dict:
        """Generate LIME explanations."""
        if not LIME_AVAILABLE:
            raise ImportError("LIME is required. Install with: pip install lime")
            
        # Create prediction wrapper
        def predict_fn(texts):
            return self.predict(texts)
            
        # Create LIME explainer
        explainer = LimeTextExplainer(class_names=self.class_names)
        
        # Generate explanation
        exp = explainer.explain_instance(
            text,
            predict_fn,
            num_features=20,
            num_samples=num_samples,
            labels=[target_class] if target_class is not None else None
        )
        
        # Get prediction
        pred = self.predict(text)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        return {
            "method": "lime",
            "text": text,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "lime_explanation": exp,
            "word_importances": dict(exp.as_list(label=target_class)),
            "class_names": self.class_names,
        }
        
    def _explain_attention(self, text: str) -> Dict:
        """Extract and visualize attention weights."""
        if self.framework != "pytorch":
            raise NotImplementedError("Attention visualization currently only supported for PyTorch")
            
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass with attention
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
            
        attentions = outputs.attentions if hasattr(outputs, 'attentions') else None
        
        if attentions is None:
            raise ValueError("Model does not output attention weights")
            
        # Average attention across heads and layers
        avg_attention = torch.stack(attentions).mean(dim=(0, 1, 2))
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        return {
            "method": "attention",
            "text": text,
            "tokens": tokens,
            "attention_weights": avg_attention.cpu().numpy(),
            "all_layer_attentions": [att.cpu().numpy() for att in attentions],
        }
        
    def _explain_integrated_gradients(self, text: str, target_class: Optional[int]) -> Dict:
        """Generate Integrated Gradients explanations."""
        if self.framework != "pytorch":
            raise NotImplementedError("Integrated Gradients currently only supported for PyTorch")
            
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum is required. Install with: pip install captum")
            
        # Get prediction
        pred = self.predict(text)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        input_ids = inputs['input_ids'].to(self.device)
        
        # Create baseline (all padding tokens)
        baseline = torch.zeros_like(input_ids)
        
        # Define forward function
        def forward_func(input_ids):
            outputs = self.model(input_ids)
            if hasattr(outputs, 'logits'):
                return outputs.logits
            return outputs
            
        # Compute integrated gradients
        ig = IntegratedGradients(forward_func)
        attributions = ig.attribute(
            input_ids,
            baselines=baseline,
            target=target_class,
            n_steps=50
        )
        
        # Get tokens
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        return {
            "method": "integrated_gradients",
            "text": text,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "tokens": tokens,
            "attributions": attributions[0].cpu().numpy(),
            "class_names": self.class_names,
        }


class TextGenerationExplainer(DeepLearningExplainer):
    """
    Explainer for text generation models (GPT, T5, BART, etc.).
    
    Supports:
    - Token-level attribution
    - Attention visualization
    - Layer-wise relevance propagation
    """
    
    def __init__(
        self,
        model: Union['torch.nn.Module', 'tf.keras.Model'],
        tokenizer: Optional[Any] = None,
        framework: str = "auto",
        device: str = "cpu",
        max_length: int = 512,
    ):
        """
        Initialize Text Generation Explainer.
        
        Args:
            model: Text generation model
            tokenizer: Tokenizer for text preprocessing
            framework: 'pytorch', 'tensorflow', or 'auto'
            device: Device for computation
            max_length: Maximum sequence length
        """
        super().__init__(model, framework, device)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def predict(self, text: str, max_new_tokens: int = 50) -> str:
        """
        Generate text continuation.
        
        Args:
            text: Input prompt
            max_new_tokens: Maximum number of tokens to generate
            
        Returns:
            Generated text
        """
        if self.framework == "pytorch":
            return self._generate_pytorch(text, max_new_tokens)
        else:
            return self._generate_tensorflow(text, max_new_tokens)
            
    def _generate_pytorch(self, text: str, max_new_tokens: int) -> str:
        """PyTorch text generation."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False
            )
            
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
    def _generate_tensorflow(self, text: str, max_new_tokens: int) -> str:
        """TensorFlow text generation."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required")
            
        inputs = self.tokenizer(text, return_tensors="tf")
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
    def explain(
        self,
        text: str,
        method: str = "attention",
        generated_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Explain text generation.
        
        Args:
            text: Input prompt
            method: Explanation method ('attention', 'token_attribution')
            generated_text: Pre-generated text (if None, will generate)
            
        Returns:
            Dictionary with explanation results
        """
        if method == "attention":
            return self._explain_attention(text, generated_text)
        elif method == "token_attribution":
            return self._explain_token_attribution(text, generated_text)
        elif method == "next_token_probs":
            return self.explain_next_token(text)
        else:
            raise ValueError(f"Unknown explanation method: {method}")

    def explain_next_token(self, text: str, top_k: int = 10) -> Dict:
        """Explain next token probabilities."""
        if self.framework != "pytorch":
            raise NotImplementedError("Next token probabilities currently only supported for PyTorch")
            
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # Get logits for the last token
        if hasattr(outputs, 'logits'):
            next_token_logits = outputs.logits[0, -1, :]
        else:
            next_token_logits = outputs[0, -1, :]
            
        probs = torch.softmax(next_token_logits, dim=-1)
        
        # Get top k
        top_probs, top_indices = torch.topk(probs, top_k)
        
        top_probs = top_probs.cpu().numpy()
        top_indices = top_indices.cpu().numpy()
        
        top_tokens = [self.tokenizer.decode([idx]) for idx in top_indices]
        
        return {
            "method": "next_token_probs",
            "input_text": text,
            "top_tokens": top_tokens,
            "top_probs": top_probs,
        }
            
    def _explain_attention(self, text: str, generated_text: Optional[str]) -> Dict:
        """Visualize attention patterns in generation."""
        if self.framework != "pytorch":
            raise NotImplementedError("Currently only supported for PyTorch")
            
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        # Generate if not provided
        if generated_text is None:
            generated_text = self.predict(text)
            
        # Tokenize full sequence
        full_text = text + " " + generated_text
        inputs = self.tokenizer(full_text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass with attention
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
            
        attentions = outputs.attentions if hasattr(outputs, 'attentions') else None
        
        if attentions is None:
            raise ValueError("Model does not output attention weights")
            
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        return {
            "method": "attention",
            "input_text": text,
            "generated_text": generated_text,
            "full_text": full_text,
            "tokens": tokens,
            "attention_weights": [att.cpu().numpy() for att in attentions],
        }
        
    def _explain_token_attribution(self, text: str, generated_text: Optional[str]) -> Dict:
        """Compute token-level attributions for generation."""
        # Generate if not provided
        if generated_text is None:
            generated_text = self.predict(text)
            
        # This is a simplified version - full implementation would require
        # computing gradients for each generated token
        return {
            "method": "token_attribution",
            "input_text": text,
            "generated_text": generated_text,
            "note": "Token attribution for generation requires gradient computation per token",
        }


class ImageClassificationExplainer(DeepLearningExplainer):
    """
    Explainer for image classification models.
    
    Supports:
    - Grad-CAM
    - Saliency maps
    - Integrated Gradients
    - SHAP
    - LIME
    - Occlusion
    """
    
    def __init__(
        self,
        model: Union['torch.nn.Module', 'tf.keras.Model'],
        class_names: Optional[List[str]] = None,
        framework: str = "auto",
        device: str = "cpu",
        target_layer: Optional[Any] = None,
        preprocess_fn: Optional[Callable] = None,
    ):
        """
        Initialize Image Classification Explainer.
        
        Args:
            model: Image classification model
            class_names: Names of output classes
            framework: 'pytorch', 'tensorflow', or 'auto'
            device: Device for computation
            target_layer: Target layer for Grad-CAM (typically last conv layer)
            preprocess_fn: Function to preprocess images
        """
        super().__init__(model, framework, device, target_layer)
        self.class_names = class_names or []
        self.preprocess_fn = preprocess_fn
        
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Generate predictions for image.
        
        Args:
            image: Input image (H, W, C) or batch (B, H, W, C)
            
        Returns:
            Prediction probabilities
        """
        if self.framework == "pytorch":
            return self._predict_pytorch(image)
        else:
            return self._predict_tensorflow(image)
            
    def _predict_pytorch(self, image: np.ndarray) -> np.ndarray:
        """PyTorch prediction."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        # Preprocess
        if self.preprocess_fn is not None:
            image = self.preprocess_fn(image)
            
        # Convert to tensor
        if len(image.shape) == 3:
            image = np.expand_dims(image, 0)
            
        # Convert to CHW format if needed
        if image.shape[-1] == 3:
            image = np.transpose(image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(image, dtype=torch.float32).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.softmax(outputs, dim=-1)
            
        return probs.cpu().numpy()
        
    def _predict_tensorflow(self, image: np.ndarray) -> np.ndarray:
        """TensorFlow prediction."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required")
            
        # Preprocess
        if self.preprocess_fn is not None:
            image = self.preprocess_fn(image)
            
        if len(image.shape) == 3:
            image = np.expand_dims(image, 0)
            
        # Predict
        outputs = self.model(image, training=False)
        probs = tf.nn.softmax(outputs, axis=-1)
        
        return probs.numpy()
        
    def explain(
        self,
        image: np.ndarray,
        method: str = "gradcam",
        target_class: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate explanations for image classification.
        
        Args:
            image: Input image to explain
            method: Explanation method ('gradcam', 'saliency', 'integrated_gradients', 
                    'shap', 'lime', 'occlusion')
            target_class: Target class to explain (None for predicted class)
            
        Returns:
            Dictionary with explanation results
        """
        if method == "gradcam":
            return self._explain_gradcam(image, target_class)
        elif method == "saliency":
            return self._explain_saliency(image, target_class)
        elif method == "integrated_gradients":
            return self._explain_integrated_gradients_image(image, target_class)
        elif method == "shap":
            return self._explain_shap_image(image, target_class)
        elif method == "lime":
            return self._explain_lime_image(image, target_class)
        elif method == "occlusion":
            return self._explain_occlusion(image, target_class)
        elif method == "feature_maps":
            return self._explain_feature_maps(image, target_class)
        else:
            raise ValueError(f"Unknown explanation method: {method}")
            
    def _explain_gradcam(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Generate Grad-CAM visualization."""
        if self.framework != "pytorch":
            raise NotImplementedError("Grad-CAM currently only supported for PyTorch")
            
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum is required. Install with: pip install captum")
            
        if self.target_layer is None:
            raise ValueError("target_layer must be specified for Grad-CAM")
            
        # Get prediction
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # Prepare image
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        image_tensor.requires_grad = True
        
        # Compute Grad-CAM
        layer_gc = LayerGradCam(self.model, self.target_layer)
        attributions = layer_gc.attribute(image_tensor, target=target_class)
        
        # Upsample to original image size
        attributions_upsampled = LayerAttribution.interpolate(
            attributions, 
            (image.shape[0], image.shape[1])
        )
        
        return {
            "method": "gradcam",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "heatmap": attributions_upsampled[0, 0].cpu().detach().numpy(),
            "class_names": self.class_names,
        }
        
    def _explain_saliency(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Generate saliency map."""
        if self.framework != "pytorch":
            raise NotImplementedError("Saliency maps currently only supported for PyTorch")
            
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum is required")
            
        # Get prediction
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # Prepare image
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        image_tensor.requires_grad = True
        
        # Compute saliency
        saliency = Saliency(self.model)
        attributions = saliency.attribute(image_tensor, target=target_class)
        
        return {
            "method": "saliency",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "saliency_map": attributions[0].cpu().detach().numpy().transpose(1, 2, 0),
            "class_names": self.class_names,
        }
        
    def _explain_integrated_gradients_image(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Generate Integrated Gradients for image."""
        if self.framework != "pytorch":
            raise NotImplementedError("Integrated Gradients currently only supported for PyTorch")
            
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum is required")
            
        # Get prediction
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # Prepare image
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        image_tensor.requires_grad = True
        
        # Create baseline (black image)
        baseline = torch.zeros_like(image_tensor)
        
        # Compute Integrated Gradients
        ig = IntegratedGradients(self.model)
        attributions = ig.attribute(image_tensor, baselines=baseline, target=target_class, n_steps=50)
        
        return {
            "method": "integrated_gradients",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "attributions": attributions[0].cpu().detach().numpy().transpose(1, 2, 0),
            "class_names": self.class_names,
        }
        
    def _explain_shap_image(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Generate SHAP explanations for image."""
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required")
            
        # Get prediction
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # This is a placeholder - SHAP for images requires background samples
        return {
            "method": "shap",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "note": "SHAP for images requires background samples. Use GradientExplainer or DeepExplainer.",
            "class_names": self.class_names,
        }
        
    def _explain_lime_image(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Generate LIME explanations for image."""
        if not LIME_AVAILABLE:
            raise ImportError("LIME is required")
            
        # Get prediction
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # Create LIME explainer
        explainer = LimeImageExplainer()
        
        # Define prediction function
        def predict_fn(images):
            return self.predict(images)
            
        # Generate explanation
        explanation = explainer.explain_instance(
            image,
            predict_fn,
            top_labels=5,
            hide_color=0,
            num_samples=1000
        )
        
        return {
            "method": "lime",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "lime_explanation": explanation,
            "class_names": self.class_names,
        }
        
    def _explain_occlusion(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Generate occlusion-based explanation."""
        if self.framework != "pytorch":
            raise NotImplementedError("Occlusion currently only supported for PyTorch")
            
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum is required")
            
        # Get prediction
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        if target_class is None:
            target_class = pred_class
            
        # Prepare image
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        
        # Compute occlusion
        occlusion = Occlusion(self.model)
        
        # Use sliding window of size 15x15 with stride 8
        attributions = occlusion.attribute(
            image_tensor,
            strides=(3, 8, 8),
            target=target_class,
            sliding_window_shapes=(3, 15, 15),
        )
        
        return {
            "method": "occlusion",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "target_class": target_class,
            "occlusion_map": attributions[0].cpu().detach().numpy().transpose(1, 2, 0),
            "class_names": self.class_names,
        }


    def _explain_feature_maps(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Visualize feature maps from target layer."""
        if self.framework != "pytorch":
            raise NotImplementedError("Feature maps currently only supported for PyTorch")
            
        if self.target_layer is None:
            raise ValueError("target_layer must be specified for Feature Maps")
            
        # Prepare image
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        
        # Hook to capture feature maps
        feature_maps = []
        def hook_fn(module, input, output):
            feature_maps.append(output.detach())
            
        handle = self.target_layer.register_forward_hook(hook_fn)
        
        # Forward pass
        with torch.no_grad():
            self.model(image_tensor)
            
        handle.remove()
        
        if not feature_maps:
            raise ValueError("Failed to capture feature maps")
            
        # Get first batch item
        fmaps = feature_maps[0][0].cpu().numpy()
        
        # Get prediction for context
        pred = self.predict(image)[0]
        pred_class = np.argmax(pred)
        
        return {
            "method": "feature_maps",
            "image": image,
            "prediction": pred,
            "predicted_class": pred_class,
            "feature_maps": fmaps,
            "class_names": self.class_names,
        }


class ImageSegmentationExplainer(DeepLearningExplainer):
    """
    Explainer for image segmentation models (semantic/instance segmentation).
    
    Supports:
    - Per-pixel attribution
    - Class-specific visualizations
    - Uncertainty maps
    """
    
    def __init__(
        self,
        model: Union['torch.nn.Module', 'tf.keras.Model'],
        class_names: Optional[List[str]] = None,
        framework: str = "auto",
        device: str = "cpu",
        preprocess_fn: Optional[Callable] = None,
    ):
        """
        Initialize Image Segmentation Explainer.
        
        Args:
            model: Segmentation model
            class_names: Names of segmentation classes
            framework: 'pytorch', 'tensorflow', or 'auto'
            device: Device for computation
            preprocess_fn: Function to preprocess images
        """
        super().__init__(model, framework, device)
        self.class_names = class_names or []
        self.preprocess_fn = preprocess_fn
        
    def predict(self, image: np.ndarray) -> np.ndarray:
        """
        Generate segmentation mask.
        
        Args:
            image: Input image
            
        Returns:
            Segmentation mask (H, W, C) with class probabilities
        """
        if self.framework == "pytorch":
            return self._predict_pytorch(image)
        else:
            return self._predict_tensorflow(image)
            
    def _predict_pytorch(self, image: np.ndarray) -> np.ndarray:
        """PyTorch segmentation prediction."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        # Preprocess
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            probs = torch.softmax(outputs, dim=1)
            
        # Convert to HWC format
        probs_np = probs[0].cpu().numpy().transpose(1, 2, 0)
        return probs_np
        
    def _predict_tensorflow(self, image: np.ndarray) -> np.ndarray:
        """TensorFlow segmentation prediction."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required")
            
        # Preprocess
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        # Predict
        outputs = self.model(processed_image, training=False)
        probs = tf.nn.softmax(outputs, axis=-1)
        
        return probs[0].numpy()
        
    def explain(
        self,
        image: np.ndarray,
        method: str = "class_activation",
        target_class: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Explain segmentation predictions.
        
        Args:
            image: Input image
            method: Explanation method ('class_activation', 'uncertainty')
            target_class: Target class to visualize
            
        Returns:
            Dictionary with explanation results
        """
        if method == "class_activation":
            return self._explain_class_activation(image, target_class)
        elif method == "uncertainty":
            return self._explain_uncertainty(image)
        else:
            raise ValueError(f"Unknown explanation method: {method}")
            
    def _explain_class_activation(self, image: np.ndarray, target_class: Optional[int]) -> Dict:
        """Visualize class activations in segmentation."""
        # Get segmentation
        seg_probs = self.predict(image)
        seg_mask = np.argmax(seg_probs, axis=-1)
        
        if target_class is None:
            # Find most common class (excluding background if class 0)
            unique, counts = np.unique(seg_mask, return_counts=True)
            if len(unique) > 1 and unique[0] == 0:
                target_class = unique[1]
            else:
                target_class = unique[0]
                
        # Get probability map for target class
        class_prob_map = seg_probs[:, :, target_class]
        
        return {
            "method": "class_activation",
            "image": image,
            "segmentation_mask": seg_mask,
            "segmentation_probs": seg_probs,
            "target_class": target_class,
            "class_probability_map": class_prob_map,
            "class_names": self.class_names,
        }
        
    def _explain_uncertainty(self, image: np.ndarray) -> Dict:
        """Compute uncertainty map for segmentation."""
        # Get segmentation probabilities
        seg_probs = self.predict(image)
        
        # Compute entropy as uncertainty measure
        epsilon = 1e-10
        entropy = -np.sum(seg_probs * np.log(seg_probs + epsilon), axis=-1)
        
        # Compute max probability
        max_prob = np.max(seg_probs, axis=-1)
        
        # Variance across classes
        variance = np.var(seg_probs, axis=-1)
        
        return {
            "method": "uncertainty",
            "image": image,
            "segmentation_probs": seg_probs,
            "entropy_map": entropy,
            "confidence_map": max_prob,
            "variance_map": variance,
            "class_names": self.class_names,
        }


class ObjectDetectionExplainer(DeepLearningExplainer):
    """
    Explainer for object detection models (YOLO, Faster R-CNN, etc.).
    
    Supports:
    - Bounding box explanations
    - Class-specific attribution
    - Region-based feature importance
    """
    
    def __init__(
        self,
        model: Union['torch.nn.Module', 'tf.keras.Model'],
        class_names: Optional[List[str]] = None,
        framework: str = "auto",
        device: str = "cpu",
        confidence_threshold: float = 0.5,
        preprocess_fn: Optional[Callable] = None,
    ):
        """
        Initialize Object Detection Explainer.
        
        Args:
            model: Object detection model
            class_names: Names of object classes
            framework: 'pytorch', 'tensorflow', or 'auto'
            device: Device for computation
            confidence_threshold: Minimum confidence for detections
            preprocess_fn: Function to preprocess images
        """
        super().__init__(model, framework, device)
        self.class_names = class_names or []
        self.confidence_threshold = confidence_threshold
        self.preprocess_fn = preprocess_fn
        
    def predict(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Detect objects in image.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with 'boxes', 'scores', 'labels'
        """
        if self.framework == "pytorch":
            return self._predict_pytorch(image)
        else:
            return self._predict_tensorflow(image)
            
    def _predict_pytorch(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """PyTorch object detection."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch is required")
            
        # Preprocess
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        if processed_image.shape[-1] == 3:
            processed_image = np.transpose(processed_image, (0, 3, 1, 2))
            
        image_tensor = torch.tensor(processed_image, dtype=torch.float32).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            
        # Parse outputs (format depends on model)
        if isinstance(outputs, list):
            outputs = outputs[0]
            
        # Filter by confidence
        if isinstance(outputs, dict):
            boxes = outputs['boxes'].cpu().numpy()
            scores = outputs['scores'].cpu().numpy()
            labels = outputs['labels'].cpu().numpy()
        else:
            # Default parsing
            boxes = outputs[:, :4].cpu().numpy()
            scores = outputs[:, 4].cpu().numpy()
            labels = outputs[:, 5].cpu().numpy().astype(int)
            
        # Filter by threshold
        mask = scores >= self.confidence_threshold
        
        return {
            "boxes": boxes[mask],
            "scores": scores[mask],
            "labels": labels[mask],
        }
        
    def _predict_tensorflow(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """TensorFlow object detection."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required")
            
        # Preprocess
        if self.preprocess_fn is not None:
            processed_image = self.preprocess_fn(image)
        else:
            processed_image = image
            
        if len(processed_image.shape) == 3:
            processed_image = np.expand_dims(processed_image, 0)
            
        # Predict
        outputs = self.model(processed_image, training=False)
        
        # Parse outputs (format depends on model)
        if isinstance(outputs, dict):
            boxes = outputs['detection_boxes'][0].numpy()
            scores = outputs['detection_scores'][0].numpy()
            labels = outputs['detection_classes'][0].numpy().astype(int)
        else:
            boxes = outputs[0, :, :4].numpy()
            scores = outputs[0, :, 4].numpy()
            labels = outputs[0, :, 5].numpy().astype(int)
            
        # Filter by threshold
        mask = scores >= self.confidence_threshold
        
        return {
            "boxes": boxes[mask],
            "scores": scores[mask],
            "labels": labels[mask],
        }
        
    def explain(
        self,
        image: np.ndarray,
        method: str = "bbox_importance",
        detection_idx: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Explain object detections.
        
        Args:
            image: Input image
            method: Explanation method ('bbox_importance', 'occlusion')
            detection_idx: Index of detection to explain (None for all)
            
        Returns:
            Dictionary with explanation results
        """
        if method == "bbox_importance":
            return self._explain_bbox_importance(image, detection_idx)
        elif method == "occlusion":
            return self._explain_detection_occlusion(image, detection_idx)
        else:
            raise ValueError(f"Unknown explanation method: {method}")
            
    def _explain_bbox_importance(self, image: np.ndarray, detection_idx: Optional[int]) -> Dict:
        """Visualize detection bounding boxes with confidence."""
        # Get detections
        detections = self.predict(image)
        
        if detection_idx is not None:
            # Filter to specific detection
            detections = {
                "boxes": detections["boxes"][detection_idx:detection_idx+1],
                "scores": detections["scores"][detection_idx:detection_idx+1],
                "labels": detections["labels"][detection_idx:detection_idx+1],
            }
            
        return {
            "method": "bbox_importance",
            "image": image,
            "detections": detections,
            "num_detections": len(detections["boxes"]),
            "class_names": self.class_names,
        }
        
    def _explain_detection_occlusion(self, image: np.ndarray, detection_idx: int) -> Dict:
        """Use occlusion to explain specific detection."""
        if detection_idx is None:
            raise ValueError("detection_idx must be specified for occlusion method")
            
        # Get initial detections
        initial_detections = self.predict(image)
        
        if detection_idx >= len(initial_detections["boxes"]):
            raise ValueError(f"detection_idx {detection_idx} out of range")
            
        target_box = initial_detections["boxes"][detection_idx]
        target_label = initial_detections["labels"][detection_idx]
        target_score = initial_detections["scores"][detection_idx]
        
        # Create occlusion map
        occlusion_map = np.zeros(image.shape[:2])
        patch_size = 32
        
        for i in range(0, image.shape[0], patch_size):
            for j in range(0, image.shape[1], patch_size):
                # Occlude patch
                occluded_image = image.copy()
                occluded_image[i:i+patch_size, j:j+patch_size] = 0
                
                # Get new detections
                new_detections = self.predict(occluded_image)
                
                # Check if target detection still present
                detection_present = False
                for k, (box, label, score) in enumerate(zip(
                    new_detections["boxes"],
                    new_detections["labels"],
                    new_detections["scores"]
                )):
                    if label == target_label:
                        # Check IoU with target box
                        iou = self._compute_iou(box, target_box)
                        if iou > 0.5:
                            detection_present = True
                            break
                            
                # Record importance (score drop)
                if not detection_present:
                    importance = target_score
                else:
                    importance = target_score - score
                    
                occlusion_map[i:i+patch_size, j:j+patch_size] = importance
                
        return {
            "method": "occlusion",
            "image": image,
            "detection_idx": detection_idx,
            "target_box": target_box,
            "target_label": target_label,
            "target_score": target_score,
            "occlusion_map": occlusion_map,
            "class_names": self.class_names,
        }
        
    @staticmethod
    def _compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute Intersection over Union between two boxes."""
        # Box format: [x1, y1, x2, y2]
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
