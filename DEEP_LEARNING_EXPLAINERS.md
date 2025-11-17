# Deep Learning Explainers for PyTorch and TensorFlow

This document describes the new deep learning explainability features added to explainerdashboard, supporting PyTorch and TensorFlow models for text and image use cases.

## Overview

The deep learning explainers extend explainerdashboard's capabilities to support:

1. **Text Classification** - Sentiment analysis, topic classification, intent detection
2. **Text Generation** - GPT-like models, summarization, translation
3. **Image Classification** - Object recognition, scene classification
4. **Image Segmentation** - Semantic and instance segmentation
5. **Object Detection** - Bounding box detection, multi-object recognition

## Installation

### For PyTorch models:
```bash
pip install explainerdashboard[deeplearning]
```

### For TensorFlow models:
```bash
pip install explainerdashboard[deeplearning-tf]
```

### For both frameworks:
```bash
pip install explainerdashboard[deeplearning-all]
```

## Quick Start

### Text Classification

```python
from explainerdashboard import TextClassificationExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)
tokenizer = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)

# Create explainer
explainer = TextClassificationExplainer(
    model=model,
    tokenizer=tokenizer,
    class_names=["negative", "positive"],
    framework="pytorch"
)

# Get prediction
text = "This movie was absolutely fantastic!"
prediction = explainer.predict(text)
print(f"Prediction: {prediction}")

# Generate explanations
shap_exp = explainer.explain(text, method="shap")
lime_exp = explainer.explain(text, method="lime")
attention_exp = explainer.explain(text, method="attention")
ig_exp = explainer.explain(text, method="integrated_gradients")
```

### Image Classification

```python
from explainerdashboard import ImageClassificationExplainer
import torchvision.models as models
import numpy as np

# Load model
model = models.resnet50(pretrained=True)
model.eval()

# Get target layer for Grad-CAM
target_layer = model.layer4[-1]

# Create explainer
explainer = ImageClassificationExplainer(
    model=model,
    class_names=["cat", "dog", "car", "airplane"],
    framework="pytorch",
    target_layer=target_layer
)

# Load image
image = np.array(Image.open("image.jpg"))

# Get prediction
prediction = explainer.predict(image)

# Generate explanations
gradcam_exp = explainer.explain(image, method="gradcam")
saliency_exp = explainer.explain(image, method="saliency")
ig_exp = explainer.explain(image, method="integrated_gradients")
lime_exp = explainer.explain(image, method="lime")
occlusion_exp = explainer.explain(image, method="occlusion")
```

## Detailed Usage

### 1. Text Classification Explainer

**Supported Models:**
- BERT, DistilBERT, RoBERTa
- ALBERT, ELECTRA
- Any Hugging Face transformer for sequence classification

**Explanation Methods:**

#### SHAP (SHapley Additive exPlanations)
```python
shap_exp = explainer.explain(text, method="shap", num_samples=100)
# Returns: tokens, shap_values, prediction, predicted_class
```

#### LIME (Local Interpretable Model-agnostic Explanations)
```python
lime_exp = explainer.explain(text, method="lime", num_samples=500)
# Returns: word_importances, lime_explanation, prediction
```

#### Attention Weights
```python
attention_exp = explainer.explain(text, method="attention")
# Returns: tokens, attention_weights, all_layer_attentions
```

#### Integrated Gradients
```python
ig_exp = explainer.explain(text, method="integrated_gradients", target_class=1)
# Returns: tokens, attributions, prediction
```

**Parameters:**
- `model`: PyTorch or TensorFlow text classification model
- `tokenizer`: Tokenizer compatible with the model
- `class_names`: List of class names (optional)
- `framework`: "pytorch", "tensorflow", or "auto"
- `device`: "cpu", "cuda", etc.
- `max_length`: Maximum sequence length (default: 512)

### 2. Text Generation Explainer

**Supported Models:**
- GPT-2, GPT-3, GPT-Neo
- T5, BART
- Any autoregressive or seq2seq model

**Explanation Methods:**

#### Attention Visualization
```python
attention_exp = explainer.explain(prompt, method="attention")
# Returns: tokens, attention_weights (per layer), generated_text
```

#### Token Attribution
```python
attribution_exp = explainer.explain(prompt, method="token_attribution")
# Returns: token-level contributions to generation
```

**Parameters:**
- `model`: PyTorch or TensorFlow text generation model
- `tokenizer`: Tokenizer compatible with the model
- `framework`: "pytorch", "tensorflow", or "auto"
- `device`: Device for computation
- `max_length`: Maximum sequence length

### 3. Image Classification Explainer

**Supported Models:**
- ResNet, VGG, Inception
- EfficientNet, MobileNet
- Vision Transformers (ViT)
- Any CNN or vision model

**Explanation Methods:**

#### Grad-CAM (Gradient-weighted Class Activation Mapping)
```python
gradcam_exp = explainer.explain(image, method="gradcam", target_class=0)
# Returns: heatmap, prediction, predicted_class
```

#### Saliency Maps
```python
saliency_exp = explainer.explain(image, method="saliency", target_class=0)
# Returns: saliency_map, prediction
```

#### Integrated Gradients
```python
ig_exp = explainer.explain(image, method="integrated_gradients")
# Returns: attributions (per pixel), prediction
```

#### LIME for Images
```python
lime_exp = explainer.explain(image, method="lime")
# Returns: lime_explanation, superpixel importances
```

#### Occlusion Sensitivity
```python
occlusion_exp = explainer.explain(image, method="occlusion")
# Returns: occlusion_map showing important regions
```

**Parameters:**
- `model`: PyTorch or TensorFlow image classification model
- `class_names`: List of class names (optional)
- `framework`: "pytorch", "tensorflow", or "auto"
- `device`: Device for computation
- `target_layer`: Layer for Grad-CAM (typically last conv layer)
- `preprocess_fn`: Function to preprocess images

### 4. Image Segmentation Explainer

**Supported Models:**
- DeepLabV3, FCN
- U-Net, SegNet
- Mask R-CNN (segmentation branch)
- Any semantic/instance segmentation model

**Explanation Methods:**

#### Class Activation Maps
```python
class_exp = explainer.explain(image, method="class_activation", target_class=1)
# Returns: segmentation_mask, class_probability_map
```

#### Uncertainty Analysis
```python
uncertainty_exp = explainer.explain(image, method="uncertainty")
# Returns: entropy_map, confidence_map, variance_map
```

**Parameters:**
- `model`: Segmentation model
- `class_names`: List of segmentation classes
- `framework`: "pytorch", "tensorflow", or "auto"
- `device`: Device for computation
- `preprocess_fn`: Image preprocessing function

### 5. Object Detection Explainer

**Supported Models:**
- Faster R-CNN, YOLO
- SSD, RetinaNet
- DETR, EfficientDet
- Any object detection model

**Explanation Methods:**

#### Bounding Box Importance
```python
bbox_exp = explainer.explain(image, method="bbox_importance")
# Returns: detections with boxes, scores, labels
```

#### Detection-specific Occlusion
```python
occlusion_exp = explainer.explain(
    image, 
    method="occlusion", 
    detection_idx=0
)
# Returns: occlusion_map showing regions important for specific detection
```

**Parameters:**
- `model`: Object detection model
- `class_names`: List of object classes
- `framework`: "pytorch", "tensorflow", or "auto"
- `device`: Device for computation
- `confidence_threshold`: Minimum confidence for detections (default: 0.5)
- `preprocess_fn`: Image preprocessing function

## Advanced Features

### Custom Preprocessing

You can provide custom preprocessing functions:

```python
import torchvision.transforms as transforms

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225]),
])

def preprocess_fn(img):
    return preprocess(img).unsqueeze(0).numpy()

explainer = ImageClassificationExplainer(
    model=model,
    preprocess_fn=preprocess_fn
)
```

### GPU Support

For faster explanations, use GPU:

```python
explainer = TextClassificationExplainer(
    model=model,
    tokenizer=tokenizer,
    device="cuda"  # Use GPU
)
```

### Target Layer Selection (Grad-CAM)

For best Grad-CAM results, select the last convolutional layer:

```python
# For ResNet
target_layer = model.layer4[-1]

# For VGG
target_layer = model.features[-1]

# For Inception
target_layer = model.Mixed_7c

explainer = ImageClassificationExplainer(
    model=model,
    target_layer=target_layer
)
```

## Framework Compatibility

### PyTorch Models
- Native `torch.nn.Module` support
- Hugging Face Transformers (PyTorch models)
- Torchvision models
- Custom PyTorch models

### TensorFlow Models
- `tf.keras.Model` support
- Hugging Face Transformers (TensorFlow models)
- TensorFlow Hub models
- Custom Keras models

### Auto-detection

The explainer can automatically detect the framework:

```python
explainer = TextClassificationExplainer(
    model=model,  # Can be PyTorch or TensorFlow
    framework="auto"  # Automatically detects
)
```

## Visualization

Explanation results can be visualized using standard Python libraries:

### Text Explanations
```python
import matplotlib.pyplot as plt

# Visualize SHAP values
explanation = explainer.explain(text, method="shap")
tokens = explanation['tokens']
values = explanation['shap_values']

plt.barh(tokens, values)
plt.xlabel('SHAP Value')
plt.ylabel('Token')
plt.title('Token Importance')
plt.show()
```

### Image Explanations
```python
import matplotlib.pyplot as plt
import numpy as np

# Visualize Grad-CAM
explanation = explainer.explain(image, method="gradcam")
heatmap = explanation['heatmap']

# Overlay heatmap on original image
plt.imshow(image)
plt.imshow(heatmap, alpha=0.5, cmap='jet')
plt.colorbar()
plt.title('Grad-CAM Visualization')
plt.show()
```

## Performance Considerations

### Computation Time

Some explanation methods are more computationally expensive:

- **Fast**: Attention weights, saliency maps
- **Medium**: Grad-CAM, LIME (with default samples)
- **Slow**: Integrated Gradients, SHAP, occlusion

### Memory Usage

For large images or long sequences:
- Use smaller batch sizes
- Reduce number of samples for perturbation-based methods
- Use GPU with sufficient memory

### Optimization Tips

```python
# Reduce samples for LIME/SHAP
explainer.explain(text, method="lime", num_samples=100)  # Instead of 1000

# Use lower resolution for images
image_small = cv2.resize(image, (224, 224))

# Batch processing for multiple explanations
predictions = [explainer.predict(text) for text in batch_texts]
```

## Integration with ExplainerDashboard

The deep learning explainers are designed to integrate with the existing ExplainerDashboard framework. Full dashboard integration is planned for future releases.

Currently, you can use the explainers standalone and create custom dashboards using the explanation results.

## Examples

See `examples/deep_learning_examples.py` for comprehensive examples of all explainer types.

## Troubleshooting

### ImportError: No module named 'torch'
Install PyTorch: `pip install torch torchvision`

### ImportError: No module named 'tensorflow'
Install TensorFlow: `pip install tensorflow`

### ImportError: No module named 'captum'
Install Captum: `pip install captum`

### ImportError: No module named 'transformers'
Install Transformers: `pip install transformers`

### CUDA out of memory
- Use smaller images/sequences
- Reduce batch size
- Use CPU instead: `device="cpu"`

### Attention weights not available
Not all models output attention weights. Check model documentation.

## Citation

If you use these deep learning explainers in your research, please cite:

```bibtex
@software{explainerdashboard_deep,
  title = {ExplainerDashboard: Deep Learning Explainability},
  author = {ExplainerDashboard Contributors},
  year = {2025},
  url = {https://github.com/oegedijk/explainerdashboard}
}
```

## Contributing

Contributions are welcome! Areas for improvement:
- Additional explanation methods
- Dashboard component integration
- Performance optimizations
- Support for more model architectures

## License

Same as explainerdashboard main package (MIT License).

## Support

For issues, questions, or feature requests, please open an issue on GitHub:
https://github.com/oegedijk/explainerdashboard/issues
