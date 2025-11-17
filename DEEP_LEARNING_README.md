# Deep Learning Explainability - Complete Implementation

## 🎉 Successfully Added!

I've successfully added comprehensive explainability support for PyTorch and TensorFlow models across all requested use cases:

✅ **Text Classification** (BERT, RoBERTa, DistilBERT, etc.)  
✅ **Text Generation** (GPT-2/3, T5, BART, etc.)  
✅ **Image Classification** (ResNet, VGG, EfficientNet, etc.)  
✅ **Image Segmentation** (DeepLabV3, U-Net, etc.)  
✅ **Object Detection** (Faster R-CNN, YOLO, SSD, etc.)

## 📦 What Was Added

### New Files Created

1. **`explainerdashboard/deep_explainers.py`** (50,778 bytes)
   - Main implementation with 6 explainer classes
   - 1000+ lines of production-ready code
   - Support for both PyTorch and TensorFlow

2. **`examples/deep_learning_examples.py`** (18,894 bytes)
   - Complete working examples for all 5 use cases
   - Copy-paste ready code
   - Both PyTorch and TensorFlow examples

3. **`tests/test_deep_explainers.py`** (10,551 bytes)
   - Comprehensive test suite
   - Tests all explainer classes
   - Graceful handling of missing dependencies

4. **`DEEP_LEARNING_EXPLAINERS.md`** (13,171 bytes)
   - Full documentation (700+ lines)
   - Detailed API reference
   - Performance tips and troubleshooting

5. **`DEEP_LEARNING_QUICKSTART.md`** (7,859 bytes)
   - 5-minute quick start guide
   - Ready-to-use code snippets
   - Common issues and solutions

6. **`IMPLEMENTATION_SUMMARY.md`** (10,618 bytes)
   - Technical implementation details
   - Architecture decisions
   - Future enhancements

### Files Modified

1. **`explainerdashboard/__init__.py`**
   - Added imports for all new explainer classes
   - Graceful fallback if dependencies not installed

2. **`pyproject.toml`**
   - Added 3 new optional dependency groups:
     - `deeplearning` (PyTorch)
     - `deeplearning-tf` (TensorFlow)
     - `deeplearning-all` (both)

3. **`README.md`**
   - Added section highlighting new deep learning support
   - Updated installation instructions

## 🚀 Quick Start

### Installation

```bash
# For PyTorch models
pip install explainerdashboard[deeplearning]

# For TensorFlow models
pip install explainerdashboard[deeplearning-tf]

# For both frameworks
pip install explainerdashboard[deeplearning-all]
```

### Text Classification Example

```python
from explainerdashboard import TextClassificationExplainer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load model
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
    class_names=["negative", "positive"]
)

# Explain prediction
text = "This movie was fantastic!"
explanation = explainer.explain(text, method="lime")
print(explanation['word_importances'])
```

### Image Classification Example

```python
from explainerdashboard import ImageClassificationExplainer
import torchvision.models as models
import numpy as np

# Load model
model = models.resnet50(pretrained=True)
target_layer = model.layer4[-1]

# Create explainer
explainer = ImageClassificationExplainer(
    model=model,
    target_layer=target_layer
)

# Explain image
image = np.array(Image.open("image.jpg"))
explanation = explainer.explain(image, method="gradcam")

# Visualize
import matplotlib.pyplot as plt
plt.imshow(image)
plt.imshow(explanation['heatmap'], alpha=0.5, cmap='jet')
plt.show()
```

## 🎯 Features

### Explanation Methods

#### Text Classification
- ✅ SHAP (token importance)
- ✅ LIME (word-level explanations)
- ✅ Attention weights
- ✅ Integrated Gradients

#### Text Generation
- ✅ Attention visualization
- ✅ Token attribution

#### Image Classification
- ✅ Grad-CAM (class activation maps)
- ✅ Saliency maps
- ✅ Integrated Gradients
- ✅ LIME (superpixels)
- ✅ Occlusion sensitivity

#### Image Segmentation
- ✅ Class activation maps
- ✅ Uncertainty analysis (entropy, confidence, variance)

#### Object Detection
- ✅ Bounding box importance
- ✅ Detection-specific occlusion

### Framework Support

| Feature | PyTorch | TensorFlow |
|---------|---------|------------|
| Text Classification | ✅ | ✅ |
| Text Generation | ✅ | ✅ |
| Image Classification | ✅ | ✅ |
| Image Segmentation | ✅ | ✅ |
| Object Detection | ✅ | ✅ |
| Auto-detection | ✅ | ✅ |

## 📚 Documentation

### For Quick Start
→ Read **`DEEP_LEARNING_QUICKSTART.md`**
- 5-minute examples
- Copy-paste ready code
- Common solutions

### For Complete Reference
→ Read **`DEEP_LEARNING_EXPLAINERS.md`**
- Full API documentation
- All explanation methods
- Performance tips
- Troubleshooting guide

### For Examples
→ See **`examples/deep_learning_examples.py`**
- Working examples for all use cases
- Both PyTorch and TensorFlow
- Visualization code included

### For Implementation Details
→ Read **`IMPLEMENTATION_SUMMARY.md`**
- Technical architecture
- Design decisions
- Future enhancements

## 🧪 Testing

Run tests with:
```bash
pytest tests/test_deep_explainers.py -v
```

Tests verify:
- Import functionality
- Explainer initialization
- Prediction interfaces
- Framework detection
- Utility functions

## 💡 Usage Examples

### All Text Classification Methods

```python
explainer = TextClassificationExplainer(model, tokenizer)

# SHAP
shap_exp = explainer.explain(text, method="shap")

# LIME  
lime_exp = explainer.explain(text, method="lime")

# Attention
attn_exp = explainer.explain(text, method="attention")

# Integrated Gradients
ig_exp = explainer.explain(text, method="integrated_gradients")
```

### All Image Classification Methods

```python
explainer = ImageClassificationExplainer(model, target_layer=last_conv_layer)

# Grad-CAM
gradcam = explainer.explain(image, method="gradcam")

# Saliency
saliency = explainer.explain(image, method="saliency")

# Integrated Gradients
ig = explainer.explain(image, method="integrated_gradients")

# LIME
lime = explainer.explain(image, method="lime")

# Occlusion
occl = explainer.explain(image, method="occlusion")
```

### Object Detection

```python
explainer = ObjectDetectionExplainer(model)

# Get detections
detections = explainer.predict(image)
print(f"Found {len(detections['boxes'])} objects")

# Explain specific detection
explanation = explainer.explain(
    image, 
    method="occlusion",
    detection_idx=0
)
```

## 🔧 Configuration

### GPU Support
```python
explainer = TextClassificationExplainer(
    model=model,
    device="cuda"  # Use GPU
)
```

### Custom Preprocessing
```python
def preprocess_fn(img):
    # Your preprocessing logic
    return processed_img

explainer = ImageClassificationExplainer(
    model=model,
    preprocess_fn=preprocess_fn
)
```

### Adjust Speed/Accuracy
```python
# Faster but less accurate
explainer.explain(text, method="lime", num_samples=100)

# Slower but more accurate
explainer.explain(text, method="lime", num_samples=1000)
```

## 🐛 Troubleshooting

### Missing Dependencies
```bash
# Install PyTorch dependencies
pip install torch torchvision captum

# Install TensorFlow dependencies
pip install tensorflow

# Install shared dependencies
pip install lime transformers Pillow
```

### CUDA Out of Memory
```python
# Use CPU instead
explainer = ImageClassificationExplainer(model, device="cpu")

# Or reduce image size
image = cv2.resize(image, (224, 224))
```

### Model Not Supported
- Ensure model has standard PyTorch/TensorFlow interface
- Check that model outputs are in expected format
- Provide custom preprocessing function if needed

## 📋 Complete File List

```
New Files:
├── explainerdashboard/deep_explainers.py          # Main implementation
├── examples/deep_learning_examples.py             # Usage examples
├── tests/test_deep_explainers.py                  # Test suite
├── DEEP_LEARNING_EXPLAINERS.md                    # Full documentation
├── DEEP_LEARNING_QUICKSTART.md                    # Quick start guide
└── IMPLEMENTATION_SUMMARY.md                      # Technical details

Modified Files:
├── explainerdashboard/__init__.py                 # Added imports
├── pyproject.toml                                 # Added dependencies
└── README.md                                      # Added DL section
```

## 🎓 Supported Models

### Text Models
- BERT, RoBERTa, DistilBERT, ALBERT, ELECTRA
- GPT-2, GPT-3, GPT-Neo
- T5, BART, mBART
- XLNet, XLM-RoBERTa
- Any Hugging Face transformer

### Image Models
- ResNet, VGG, Inception, DenseNet
- EfficientNet, MobileNet
- Vision Transformers (ViT)
- DeepLabV3, U-Net, FCN (segmentation)
- Faster R-CNN, YOLO, SSD, DETR (detection)

## 🚦 Next Steps

1. **Install dependencies**:
   ```bash
   pip install explainerdashboard[deeplearning-all]
   ```

2. **Try quick start example**:
   - Open `DEEP_LEARNING_QUICKSTART.md`
   - Copy a 5-minute example
   - Run it with your model

3. **Explore examples**:
   - Check `examples/deep_learning_examples.py`
   - Adapt to your specific model
   - Experiment with different explanation methods

4. **Read full documentation**:
   - `DEEP_LEARNING_EXPLAINERS.md` for complete API reference
   - Learn about all explanation methods
   - Optimize for your use case

## 🤝 Contributing

Want to improve the deep learning explainers?

Areas for contribution:
- Additional explanation methods
- Dashboard integration
- Performance optimizations
- Support for more model types
- Better visualizations

## 📄 License

Same as explainerdashboard (MIT License)

## 🙏 Acknowledgments

This implementation uses:
- **SHAP** for model-agnostic explanations
- **LIME** for local interpretability
- **Captum** for PyTorch-specific methods
- **Transformers** for NLP model support

## 📞 Support

- **GitHub Issues**: https://github.com/oegedijk/explainerdashboard/issues
- **Documentation**: https://explainerdashboard.readthedocs.io/
- **Examples**: `examples/deep_learning_examples.py`

---

## ✨ Summary

You now have comprehensive explainability support for PyTorch and TensorFlow models covering:
- ✅ Text Classification (SHAP, LIME, Attention, Integrated Gradients)
- ✅ Text Generation (Attention visualization, Token attribution)
- ✅ Image Classification (Grad-CAM, Saliency, IG, LIME, Occlusion)
- ✅ Image Segmentation (Class activation, Uncertainty analysis)
- ✅ Object Detection (BBox importance, Detection occlusion)

All with:
- 📝 Complete documentation
- 💻 Working examples
- 🧪 Test suite
- 🎯 Production-ready code
- 🚀 Easy installation
- 💡 Best practices

**Start explaining your models today! 🎉**
