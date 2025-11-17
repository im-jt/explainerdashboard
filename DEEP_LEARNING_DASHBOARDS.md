# Deep Learning Dashboards with Plotly

## Overview

The ExplainerDashboard library now includes comprehensive dashboard components for deep learning models with beautiful Plotly visualizations. These components provide interactive explanations for:

- **Text Classification** (BERT, RoBERTa, DistilBERT, etc.)
- **Text Generation** (GPT-2/3, T5, BART, etc.)
- **Image Classification** (ResNet, VGG, EfficientNet, etc.)
- **Image Segmentation** (DeepLabV3, U-Net, etc.)
- **Object Detection** (Faster R-CNN, YOLO, etc.)

All visualizations use **Plotly** for interactive, production-ready charts.

---

## 🚀 Quick Start

### Text Classification Dashboard

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from explainerdashboard import TextClassificationExplainer, ExplainerDashboard
from explainerdashboard.dashboard_components import TextClassificationComponent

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

# Create dashboard component with Plotly visualizations
component = TextClassificationComponent(
    explainer,
    title="Sentiment Analysis Dashboard",
    method="lime"  # or 'shap', 'attention', 'integrated_gradients'
)

# Build dashboard
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    title="Text Classification Explainer"
)

# Run!
dashboard.run(port=8050)
```

Open http://localhost:8050 to view your interactive dashboard!

---

## 📊 Available Components

### 1. TextClassificationComponent

Interactive text classification explainer with multiple methods:

```python
from explainerdashboard.dashboard_components import TextClassificationComponent

component = TextClassificationComponent(
    explainer,
    title="Text Explainer",
    subtitle="Explain predictions with LIME, SHAP, Attention, and Integrated Gradients",
    method="lime",  # Default method
    text="Sample text",  # Initial text
    target_class=None,  # Target class (None = predicted class)
    hide_method_selector=False,  # Show/hide method dropdown
    hide_class_selector=False,  # Show/hide class selector
)
```

**Features:**
- ✅ Interactive text input
- ✅ Multiple explanation methods (LIME, SHAP, Attention, Integrated Gradients)
- ✅ Plotly bar charts for word/token importance
- ✅ Real-time predictions
- ✅ Color-coded importance (green=positive, red=negative)

**Explanation Methods:**

| Method | Description | Visualization |
|--------|-------------|---------------|
| LIME | Word-level importance | Horizontal bar chart |
| SHAP | Token-level SHAP values | Horizontal bar chart |
| Attention | Model attention weights | Horizontal bar chart |
| Integrated Gradients | Gradient-based attribution | Horizontal bar chart |

---

### 2. ImageClassificationComponent

Interactive image classification explainer with visual heatmaps:

```python
from explainerdashboard.dashboard_components import ImageClassificationComponent

component = ImageClassificationComponent(
    explainer,
    title="Image Explainer",
    subtitle="Explain predictions with Grad-CAM, Saliency, IG, and Occlusion",
    method="gradcam",  # Default method
    target_class=None,
    hide_method_selector=False,
)
```

**Features:**
- ✅ Drag-and-drop image upload
- ✅ Multiple explanation methods
- ✅ Plotly heatmaps overlaid on images
- ✅ Top-k predictions display
- ✅ Side-by-side original and explanation view

**Explanation Methods:**

| Method | Description | Visualization |
|--------|-------------|---------------|
| Grad-CAM | Class activation mapping | Jet colorscale heatmap |
| Saliency | Gradient-based saliency | Hot colorscale heatmap |
| Integrated Gradients | Path-based attribution | Viridis colorscale heatmap |
| Occlusion | Occlusion sensitivity | RdBu colorscale heatmap |

---

### 3. TextGenerationComponent

Explain text generation with attention visualization:

```python
from explainerdashboard.dashboard_components import TextGenerationComponent

component = TextGenerationComponent(
    explainer,
    title="Text Generation Explainer",
    subtitle="Visualize attention in text generation"
)
```

**Features:**
- ✅ Interactive prompt input
- ✅ Generated text display
- ✅ Attention pattern analysis
- ✅ Token-level attributions

---

### 4. ImageSegmentationComponent

Visualize segmentation masks and uncertainty:

```python
from explainerdashboard.dashboard_components import ImageSegmentationComponent

component = ImageSegmentationComponent(
    explainer,
    title="Segmentation Explainer",
    subtitle="Visualize segmentation masks"
)
```

**Features:**
- ✅ Image upload interface
- ✅ Segmentation mask overlay
- ✅ Class-specific visualizations
- ✅ Uncertainty heatmaps

---

### 5. ObjectDetectionComponent

Display detected objects and bounding boxes:

```python
from explainerdashboard.dashboard_components import ObjectDetectionComponent

component = ObjectDetectionComponent(
    explainer,
    title="Object Detection Explainer",
    subtitle="Visualize detected objects"
)
```

**Features:**
- ✅ Image upload interface
- ✅ Bounding box visualization
- ✅ Detection confidence scores
- ✅ Object-specific explanations

---

## 🎨 Plotly Visualizations

All components use Plotly for high-quality, interactive visualizations:

### Text Explanations
- **Bar Charts**: Word/token importance with color coding
- **Hover Info**: Detailed values on hover
- **Zoom/Pan**: Interactive exploration
- **Export**: Save charts as images

### Image Explanations
- **Heatmaps**: Grad-CAM, saliency, attribution maps
- **Colorscales**: Jet, Hot, Viridis, RdBu
- **Overlays**: Transparent overlays on original images
- **Interactive**: Zoom, pan, and explore regions

---

## 🔧 Configuration Options

### Common Options for All Components

```python
component = AnyComponent(
    explainer,
    title="Component Title",  # Main title
    name="unique-name",  # Unique ID (auto-generated if None)
    subtitle="Component subtitle",  # Subtitle text
    hide_title=False,  # Hide title
    hide_subtitle=False,  # Hide subtitle
    description="Tooltip text",  # Hover tooltip
)
```

### Text Classification Options

```python
TextClassificationComponent(
    explainer,
    method="lime",  # 'lime', 'shap', 'attention', 'integrated_gradients'
    text="Initial text",  # Default text to explain
    target_class=None,  # Target class (None = predicted)
    hide_method_selector=False,  # Show method dropdown
    hide_class_selector=False,  # Show class dropdown
)
```

### Image Classification Options

```python
ImageClassificationComponent(
    explainer,
    method="gradcam",  # 'gradcam', 'saliency', 'integrated_gradients', 'occlusion'
    target_class=None,  # Target class (None = predicted)
    hide_method_selector=False,  # Show method dropdown
    hide_class_selector=False,  # Show class dropdown
)
```

---

## 🏗️ Multi-Tab Dashboards

Create dashboards with multiple components:

```python
from explainerdashboard import ExplainerDashboard
from explainerdashboard.dashboard_components import (
    TextClassificationComponent,
    ImageClassificationComponent
)

# Create multiple components
text_tab = TextClassificationComponent(
    text_explainer,
    title="Text Analysis",
    name="text-tab"
)

image_tab = ImageClassificationComponent(
    image_explainer,
    title="Image Analysis",
    name="image-tab"
)

# Combine in dashboard
dashboard = ExplainerDashboard(
    explainer=None,  # Handle per tab
    tabs=[text_tab, image_tab],
    title="Multi-Model AI Dashboard"
)

dashboard.run(port=8050)
```

---

## 🎯 Custom Layouts

Create fully custom layouts:

```python
from explainerdashboard.custom import ExplainerComponent
from explainerdashboard.dashboard_components import TextClassificationComponent
import dash_bootstrap_components as dbc
from dash import html

class CustomDashboard(ExplainerComponent):
    def __init__(self, explainer):
        super().__init__(explainer, title="Custom Dashboard")
        
        self.text_comp = TextClassificationComponent(
            explainer,
            name="text",
            hide_title=True
        )
    
    def layout(self):
        return dbc.Container([
            dbc.Row([
                dbc.Col([
                    html.H1("🤖 My Custom AI Dashboard"),
                    html.Hr(),
                ])
            ]),
            dbc.Row([
                dbc.Col([
                    self.text_comp.layout()
                ])
            ])
        ], fluid=True)

# Use custom dashboard
custom_dash = CustomDashboard(explainer)
```

---

## 📱 Responsive Design

All components are built with Bootstrap 5 and are mobile-responsive:

```python
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    fluid=True,  # Stretch to full width
    responsive=True,  # Enable responsive design
)
```

---

## 🚀 Deployment

### Development Server

```python
dashboard.run(port=8050)
```

### Production with Gunicorn

```bash
# Install Gunicorn
pip install gunicorn

# Run with Gunicorn
gunicorn app:dashboard.app.server -b 0.0.0.0:8050 --workers 4
```

### Production with Waitress (Windows)

```bash
# Install Waitress
pip install waitress

# Run with Waitress
waitress-serve --port=8050 app:dashboard.app.server
```

---

## 💾 Save and Load Configurations

### Save Dashboard Configuration

```python
# Save explainer and configuration
explainer.dump("explainer.joblib")
dashboard.to_yaml("dashboard.yaml", explainerfile="explainer.joblib")
```

### Load Dashboard

```python
from explainerdashboard import ExplainerDashboard

# Load from configuration
dashboard = ExplainerDashboard.from_config("dashboard.yaml")
dashboard.run(port=8050)
```

---

## 🎨 Styling and Theming

### Bootstrap Themes

```python
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    bootstrap="cosmo",  # Or: 'flatly', 'darkly', 'cyborg', etc.
)
```

### Custom CSS

```python
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    external_stylesheets=[
        "https://example.com/custom.css",
        "/assets/my-styles.css"
    ]
)
```

---

## 🔐 Authentication

### Basic Authentication

```python
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    logins=[
        ['user1', 'password1'],
        ['user2', 'password2']
    ]
)
```

---

## 📊 Complete Example

Here's a complete, production-ready example:

```python
"""
Production Text Classification Dashboard
with Plotly Visualizations
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer
from explainerdashboard import TextClassificationExplainer, ExplainerDashboard
from explainerdashboard.dashboard_components import TextClassificationComponent

# Configuration
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
PORT = 8050
DEVICE = "cuda"  # Use GPU

# Load model
print("Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Create explainer
print("Creating explainer...")
explainer = TextClassificationExplainer(
    model=model,
    tokenizer=tokenizer,
    class_names=["negative", "positive"],
    framework="pytorch",
    device=DEVICE
)

# Create component
print("Building dashboard component...")
component = TextClassificationComponent(
    explainer,
    title="Sentiment Analysis Explainer",
    subtitle="Analyze movie reviews with AI",
    method="lime",
    text="This movie was absolutely fantastic!",
    hide_method_selector=False,
    hide_class_selector=False
)

# Create dashboard
print("Creating dashboard...")
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    title="🎬 Movie Review Analyzer",
    mode="dash",
    fluid=True,
    responsive=True,
    bootstrap="flatly",  # Modern theme
    hide_poweredby=False,
)

# Run
if __name__ == "__main__":
    print(f"Starting dashboard on port {PORT}...")
    print(f"Open: http://localhost:{PORT}")
    dashboard.run(port=PORT, use_waitress=True)
```

---

## 🐛 Troubleshooting

### Import Errors

```python
# Install dependencies
pip install explainerdashboard[deeplearning]
pip install transformers torch torchvision
```

### Plotly Not Displaying

```python
# Ensure Plotly is installed
pip install plotly>=5.0.0

# Check Plotly version
import plotly
print(plotly.__version__)
```

### Dashboard Not Loading

```python
# Check port availability
dashboard.run(port=8051)  # Try different port

# Check firewall settings
# Allow incoming connections on the port
```

### GPU Out of Memory

```python
# Use CPU instead
explainer = TextClassificationExplainer(
    model=model,
    device="cpu"
)
```

---

## 📚 Additional Resources

- **Full Documentation**: `DEEP_LEARNING_EXPLAINERS.md`
- **Quick Start**: `DEEP_LEARNING_QUICKSTART.md`
- **API Examples**: `examples/deep_learning_examples.py`
- **Dashboard Examples**: `examples/deep_learning_dashboard_example.py`
- **Components Source**: `explainerdashboard/dashboard_components/deeplearning_components.py`

---

## 🎓 Best Practices

### 1. Component Organization

```python
# Organize components by model type
text_components = [
    TextClassificationComponent(explainer1, name="sentiment"),
    TextClassificationComponent(explainer2, name="intent"),
]

image_components = [
    ImageClassificationComponent(explainer3, name="classify"),
]

all_tabs = text_components + image_components
```

### 2. Performance Optimization

```python
# Use GPU for faster inference
explainer = TextClassificationExplainer(
    model=model,
    device="cuda"
)

# Cache explanations (coming soon)
# explainer.enable_cache(max_size=1000)
```

### 3. Error Handling

```python
# Wrap in try-except for robustness
try:
    dashboard = ExplainerDashboard(explainer, tabs=[component])
    dashboard.run(port=8050)
except Exception as e:
    print(f"Error: {e}")
    # Fallback or logging
```

---

## 🌟 Features Summary

✅ **Interactive Plotly Visualizations**
- Bar charts for text importance
- Heatmaps for image attributions
- Hover tooltips and zooming
- Export to images

✅ **Multiple Explanation Methods**
- LIME, SHAP, Attention, Integrated Gradients
- Grad-CAM, Saliency, Occlusion
- Method comparison in single dashboard

✅ **Production-Ready**
- Gunicorn/Waitress deployment
- Authentication support
- Responsive design
- Custom theming

✅ **Easy Integration**
- Works with existing explainers
- Compatible with Hugging Face models
- Supports PyTorch and TensorFlow
- Minimal code required

---

## 🚀 Get Started Now!

1. **Install**:
   ```bash
   pip install explainerdashboard[deeplearning]
   ```

2. **Copy example**:
   ```bash
   cp examples/deep_learning_dashboard_example.py my_dashboard.py
   ```

3. **Run**:
   ```bash
   python my_dashboard.py
   ```

4. **Open**: http://localhost:8050

---

## 📞 Support

- **GitHub Issues**: Report bugs and request features
- **Documentation**: Full API reference in `DEEP_LEARNING_EXPLAINERS.md`
- **Examples**: Working code in `examples/` directory

---

**Happy Explaining! 🎉**
