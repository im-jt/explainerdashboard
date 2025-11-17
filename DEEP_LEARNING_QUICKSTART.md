# Deep Learning Explainers - Quick Start Guide

Get started with explainability for PyTorch and TensorFlow models in minutes!

## Installation

```bash
# For PyTorch models
pip install explainerdashboard[deeplearning]

# For TensorFlow models  
pip install explainerdashboard[deeplearning-tf]

# For both
pip install explainerdashboard[deeplearning-all]
```

## 5-Minute Examples

### Text Classification (Sentiment Analysis)

```python
from explainerdashboard import TextClassificationExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load pretrained model
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
model = AutoModelForSequenceClassification.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Create explainer
explainer = TextClassificationExplainer(
    model=model,
    tokenizer=tokenizer,
    class_names=["negative", "positive"]
)

# Explain a prediction
text = "This movie was absolutely fantastic!"
explanation = explainer.explain(text, method="lime")

print(f"Prediction: {explainer.class_names[explanation['predicted_class']]}")
print(f"Word importances: {explanation['word_importances']}")
```

### Image Classification

```python
from explainerdashboard import ImageClassificationExplainer
import torchvision.models as models
from PIL import Image
import numpy as np

# Load pretrained ResNet
model = models.resnet50(pretrained=True)
target_layer = model.layer4[-1]  # Last conv layer for Grad-CAM

# Create explainer
explainer = ImageClassificationExplainer(
    model=model,
    target_layer=target_layer,
    class_names=["cat", "dog", "car", "airplane"]  # Your classes
)

# Load and explain an image
image = np.array(Image.open("your_image.jpg"))
explanation = explainer.explain(image, method="gradcam")

# Visualize
import matplotlib.pyplot as plt
plt.imshow(image)
plt.imshow(explanation['heatmap'], alpha=0.5, cmap='jet')
plt.title(f"Predicted: {explanation['predicted_class']}")
plt.show()
```

### Object Detection

```python
from explainerdashboard import ObjectDetectionExplainer
import torchvision.models.detection as detection

# Load pretrained Faster R-CNN
model = detection.fasterrcnn_resnet50_fpn(pretrained=True)

# Create explainer
explainer = ObjectDetectionExplainer(
    model=model,
    class_names=["person", "car", "dog", "cat"],
    confidence_threshold=0.5
)

# Detect objects
image = np.array(Image.open("your_image.jpg"))
detections = explainer.predict(image)

print(f"Found {len(detections['boxes'])} objects")
print(f"Classes: {detections['labels']}")
print(f"Confidence: {detections['scores']}")

# Visualize detections
explanation = explainer.explain(image, method="bbox_importance")
```

### Image Segmentation

```python
from explainerdashboard import ImageSegmentationExplainer
import torchvision.models.segmentation as segmentation

# Load pretrained DeepLabV3
model = segmentation.deeplabv3_resnet50(pretrained=True)

# Create explainer
explainer = ImageSegmentationExplainer(
    model=model,
    class_names=["background", "person", "car", "bike"]
)

# Get segmentation
image = np.array(Image.open("your_image.jpg"))
segmentation_probs = explainer.predict(image)

# Analyze uncertainty
uncertainty = explainer.explain(image, method="uncertainty")
plt.imshow(uncertainty['entropy_map'], cmap='hot')
plt.title("Prediction Uncertainty")
plt.colorbar()
plt.show()
```

### Text Generation

```python
from explainerdashboard import TextGenerationExplainer
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load GPT-2
model = AutoModelForCausalLM.from_pretrained("gpt2")
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Create explainer
explainer = TextGenerationExplainer(
    model=model,
    tokenizer=tokenizer
)

# Generate and explain
prompt = "Once upon a time"
generated = explainer.predict(prompt, max_new_tokens=50)
print(f"Generated: {generated}")

# Visualize attention
attention = explainer.explain(prompt, method="attention")
print(f"Attention shape: {len(attention['attention_weights'])}")
```

## Explanation Methods Quick Reference

### Text Classification
- `method="shap"` - SHAP values for token importance
- `method="lime"` - LIME word-level explanations
- `method="attention"` - Attention weight visualization
- `method="integrated_gradients"` - Gradient-based attribution

### Image Classification
- `method="gradcam"` - Grad-CAM heatmaps (requires target_layer)
- `method="saliency"` - Gradient saliency maps
- `method="integrated_gradients"` - Integrated Gradients attribution
- `method="lime"` - LIME superpixel explanations
- `method="occlusion"` - Occlusion sensitivity analysis

### Image Segmentation
- `method="class_activation"` - Per-class probability maps
- `method="uncertainty"` - Uncertainty/confidence maps

### Object Detection
- `method="bbox_importance"` - Bounding box visualizations
- `method="occlusion"` - Region importance for detections

### Text Generation
- `method="attention"` - Attention pattern visualization
- `method="token_attribution"` - Token-level generation attribution

## Tips for Best Results

### Grad-CAM for Images
Always specify the last convolutional layer:
```python
# ResNet
target_layer = model.layer4[-1]

# VGG
target_layer = model.features[-1]

# EfficientNet
target_layer = model.features[-1]
```

### GPU Acceleration
For faster explanations:
```python
explainer = ImageClassificationExplainer(
    model=model,
    device="cuda"  # or "cuda:0" for specific GPU
)
```

### Custom Preprocessing
Provide preprocessing functions for better compatibility:
```python
import torchvision.transforms as transforms

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225]),
])

explainer = ImageClassificationExplainer(
    model=model,
    preprocess_fn=lambda img: preprocess(img).unsqueeze(0).numpy()
)
```

### Reducing Computation Time
For LIME/SHAP, reduce samples:
```python
# Faster but less accurate
explanation = explainer.explain(text, method="lime", num_samples=100)

# Slower but more accurate
explanation = explainer.explain(text, method="lime", num_samples=1000)
```

## Common Issues

### "ImportError: No module named 'torch'"
Install PyTorch: `pip install torch torchvision`

### "ImportError: No module named 'captum'"
Install Captum: `pip install captum`

### "Attention weights not available"
Not all models output attention. Use other methods like SHAP or Integrated Gradients.

### "CUDA out of memory"
- Use smaller images: `image = cv2.resize(image, (224, 224))`
- Use CPU: `device="cpu"`
- Reduce batch size

## Next Steps

- See [DEEP_LEARNING_EXPLAINERS.md](DEEP_LEARNING_EXPLAINERS.md) for full documentation
- Check [examples/deep_learning_examples.py](examples/deep_learning_examples.py) for complete examples
- Read about specific explanation methods in the full documentation

## Framework Support

| Framework | Text | Image | Segmentation | Detection | Generation |
|-----------|------|-------|--------------|-----------|------------|
| PyTorch   | ✅   | ✅    | ✅           | ✅        | ✅         |
| TensorFlow| ✅   | ✅    | ✅           | ✅        | ✅         |

All explainers support automatic framework detection with `framework="auto"`.

## Support

For issues or questions:
- GitHub Issues: https://github.com/oegedijk/explainerdashboard/issues
- Documentation: https://explainerdashboard.readthedocs.io/

Happy explaining! 🎉
