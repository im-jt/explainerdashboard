"""
Deep Learning Dashboard Examples
=================================

This file demonstrates how to create interactive dashboards for deep learning
models using the new dashboard components with Plotly visualizations.

Author: ExplainerDashboard
"""

# ============================================================================
# Example 1: Text Classification Dashboard
# ============================================================================

def text_classification_dashboard_example():
    """
    Create a dashboard for text classification model (e.g., sentiment analysis)
    """
    print("=" * 70)
    print("Text Classification Dashboard Example")
    print("=" * 70)
    
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from explainerdashboard import TextClassificationExplainer, ExplainerDashboard
        from explainerdashboard.dashboard_components import TextClassificationComponent
        
        print("\nLoading pre-trained sentiment analysis model...")
        model = AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased-finetuned-sst-2-english"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            "distilbert-base-uncased-finetuned-sst-2-english"
        )
        
        print("Creating explainer...")
        explainer = TextClassificationExplainer(
            model=model,
            tokenizer=tokenizer,
            class_names=["negative", "positive"],
            framework="pytorch",
            device="cpu"
        )
        
        print("Building dashboard with TextClassificationComponent...")
        
        # Option 1: Use the component directly in a custom dashboard
        text_component = TextClassificationComponent(
            explainer,
            title="Sentiment Analysis Explainer",
            subtitle="Explain text classification with LIME, SHAP, Attention, and Integrated Gradients",
            method="lime",
            text="This movie was absolutely fantastic! Great acting and plot.",
        )
        
        # Option 2: Create full dashboard with tabs
        dashboard = ExplainerDashboard(
            explainer,
            tabs=[text_component],
            title="Text Classification Dashboard",
            mode="inline",  # For Jupyter notebooks
            # mode="dash",  # For standalone app
        )
        
        print("\nDashboard created successfully!")
        print("\nTo run the dashboard:")
        print("  dashboard.run(port=8050)")
        print("\nThen open: http://localhost:8050")
        
        print("\n✅ Text Classification Dashboard Example Complete!")
        print("\nFeatures:")
        print("  - Multiple explanation methods (LIME, SHAP, Attention, Integrated Gradients)")
        print("  - Interactive text input")
        print("  - Plotly visualizations for word/token importance")
        print("  - Real-time predictions")
        
        return dashboard
        
    except ImportError as e:
        print(f"\n❌ Missing dependencies: {e}")
        print("\nInstall with:")
        print("  pip install explainerdashboard[deeplearning]")
        print("  pip install transformers")
        return None


# ============================================================================
# Example 2: Image Classification Dashboard
# ============================================================================

def image_classification_dashboard_example():
    """
    Create a dashboard for image classification model (e.g., ImageNet)
    """
    print("\n" + "=" * 70)
    print("Image Classification Dashboard Example")
    print("=" * 70)
    
    try:
        import torch
        import torchvision.models as models
        from explainerdashboard import ImageClassificationExplainer, ExplainerDashboard
        from explainerdashboard.dashboard_components import ImageClassificationComponent
        
        print("\nLoading pre-trained ResNet50 model...")
        model = models.resnet50(pretrained=True)
        model.eval()
        
        # Get the last convolutional layer for Grad-CAM
        target_layer = model.layer4[-1]
        
        # ImageNet class names (simplified - you'd want the full 1000 classes)
        class_names = ["class_" + str(i) for i in range(1000)]
        
        print("Creating explainer...")
        explainer = ImageClassificationExplainer(
            model=model,
            class_names=class_names,
            target_layer=target_layer,
            framework="pytorch",
            device="cpu"
        )
        
        print("Building dashboard with ImageClassificationComponent...")
        
        # Create image classification component
        image_component = ImageClassificationComponent(
            explainer,
            title="Image Classification Explainer",
            subtitle="Explain predictions with Grad-CAM, Saliency, Integrated Gradients, and Occlusion",
            method="gradcam"
        )
        
        # Create dashboard
        dashboard = ExplainerDashboard(
            explainer,
            tabs=[image_component],
            title="Image Classification Dashboard",
            mode="dash",
        )
        
        print("\nDashboard created successfully!")
        print("\nTo run the dashboard:")
        print("  dashboard.run(port=8050)")
        
        print("\n✅ Image Classification Dashboard Example Complete!")
        print("\nFeatures:")
        print("  - Upload images via drag-and-drop")
        print("  - Multiple explanation methods (Grad-CAM, Saliency, IG, Occlusion)")
        print("  - Heatmap overlays with Plotly")
        print("  - Top-k predictions display")
        
        return dashboard
        
    except ImportError as e:
        print(f"\n❌ Missing dependencies: {e}")
        print("\nInstall with:")
        print("  pip install explainerdashboard[deeplearning]")
        print("  pip install torchvision")
        return None


# ============================================================================
# Example 3: Multi-Model Dashboard with All Components
# ============================================================================

def multi_model_dashboard_example():
    """
    Create a comprehensive dashboard with multiple deep learning models
    """
    print("\n" + "=" * 70)
    print("Multi-Model Deep Learning Dashboard Example")
    print("=" * 70)
    
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torchvision.models as models
        from explainerdashboard import (
            TextClassificationExplainer,
            ImageClassificationExplainer,
            ExplainerDashboard
        )
        from explainerdashboard.dashboard_components import (
            TextClassificationComponent,
            ImageClassificationComponent,
        )
        
        print("\nSetting up text classification model...")
        text_model = AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased-finetuned-sst-2-english"
        )
        text_tokenizer = AutoTokenizer.from_pretrained(
            "distilbert-base-uncased-finetuned-sst-2-english"
        )
        
        text_explainer = TextClassificationExplainer(
            model=text_model,
            tokenizer=text_tokenizer,
            class_names=["negative", "positive"],
        )
        
        print("Setting up image classification model...")
        image_model = models.resnet50(pretrained=True)
        image_model.eval()
        
        image_explainer = ImageClassificationExplainer(
            model=image_model,
            target_layer=image_model.layer4[-1],
        )
        
        print("Creating dashboard tabs...")
        
        # Create tabs for different models
        tabs = [
            TextClassificationComponent(
                text_explainer,
                title="Text Sentiment Analysis",
                name="text-tab"
            ),
            ImageClassificationComponent(
                image_explainer,
                title="Image Classification",
                name="image-tab"
            ),
        ]
        
        # Create multi-tab dashboard
        dashboard = ExplainerDashboard(
            explainer=None,  # We'll handle explainers per tab
            tabs=tabs,
            title="Multi-Model AI Dashboard",
            hide_header=False,
        )
        
        print("\n✅ Multi-Model Dashboard Example Complete!")
        print("\nFeatures:")
        print("  - Multiple model types in one dashboard")
        print("  - Tabbed interface for easy navigation")
        print("  - Consistent Plotly-based visualizations")
        print("  - Responsive design")
        
        return dashboard
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None


# ============================================================================
# Example 4: Custom Dashboard Layout
# ============================================================================

def custom_dashboard_layout_example():
    """
    Create a custom dashboard layout with deep learning components
    """
    print("\n" + "=" * 70)
    print("Custom Dashboard Layout Example")
    print("=" * 70)
    
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from explainerdashboard import TextClassificationExplainer
        from explainerdashboard.dashboard_components import TextClassificationComponent
        from explainerdashboard.custom import ExplainerComponent
        import dash_bootstrap_components as dbc
        from dash import html
        
        # Load model
        model = AutoModelForSequenceClassification.from_pretrained(
            "distilbert-base-uncased-finetuned-sst-2-english"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            "distilbert-base-uncased-finetuned-sst-2-english"
        )
        
        explainer = TextClassificationExplainer(
            model=model,
            tokenizer=tokenizer,
            class_names=["negative", "positive"]
        )
        
        # Create custom layout
        class CustomDLDashboard(ExplainerComponent):
            def __init__(self, explainer, **kwargs):
                super().__init__(explainer, title="Custom DL Dashboard")
                
                self.text_component = TextClassificationComponent(
                    explainer,
                    name="custom-text",
                    hide_title=True
                )
                
            def layout(self):
                return dbc.Container([
                    dbc.Row([
                        dbc.Col([
                            html.H1("🤖 Custom Deep Learning Dashboard"),
                            html.P("Powered by Plotly & ExplainerDashboard"),
                        ])
                    ], className="mb-4"),
                    dbc.Row([
                        dbc.Col([
                            self.text_component.layout()
                        ])
                    ]),
                ], fluid=True)
        
        custom_dashboard = CustomDLDashboard(explainer)
        
        print("\n✅ Custom Dashboard Layout Example Complete!")
        print("\nFeatures:")
        print("  - Fully customizable layout")
        print("  - Integrate with existing Dash components")
        print("  - Flexible design options")
        
        return custom_dashboard
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return None


# ============================================================================
# Example 5: Deployment-Ready Dashboard
# ============================================================================

def deployment_dashboard_example():
    """
    Create a production-ready dashboard configuration
    """
    print("\n" + "=" * 70)
    print("Deployment-Ready Dashboard Example")
    print("=" * 70)
    
    code_example = """
# deployment_config.py
# =====================

from explainerdashboard import (
    TextClassificationExplainer,
    ExplainerDashboard
)
from explainerdashboard.dashboard_components import TextClassificationComponent
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Load model
model = AutoModelForSequenceClassification.from_pretrained("model_path")
tokenizer = AutoTokenizer.from_pretrained("model_path")

# Create explainer
explainer = TextClassificationExplainer(
    model=model,
    tokenizer=tokenizer,
    class_names=["negative", "positive"],
    device="cuda"  # Use GPU in production
)

# Create component
component = TextClassificationComponent(
    explainer,
    title="Production Sentiment Analyzer",
    method="lime",
    hide_method_selector=False  # Allow users to switch methods
)

# Create dashboard
dashboard = ExplainerDashboard(
    explainer,
    tabs=[component],
    title="Sentiment Analysis API",
    mode="dash",
    server=True,  # Enable Flask server
    port=8050,
)

# Run with production server (Gunicorn)
if __name__ == "__main__":
    # For development
    dashboard.run(port=8050, use_waitress=True)
    
    # For production, use:
    # gunicorn deployment_config:dashboard.app.server -b 0.0.0.0:8050
"""
    
    print(code_example)
    
    print("\n✅ Deployment Dashboard Configuration!")
    print("\nDeployment Steps:")
    print("  1. Save configuration to deployment_config.py")
    print("  2. Install production dependencies:")
    print("     pip install gunicorn waitress")
    print("  3. Run with Gunicorn:")
    print("     gunicorn deployment_config:dashboard.app.server -b 0.0.0.0:8050")
    print("  4. Or use Waitress on Windows:")
    print("     waitress-serve --port=8050 deployment_config:dashboard.app.server")


# ============================================================================
# Main Runner
# ============================================================================

def main():
    """
    Main function to run all examples
    """
    print("\n" + "=" * 70)
    print("DEEP LEARNING DASHBOARD EXAMPLES")
    print("=" * 70)
    print("\nThis script demonstrates various ways to create dashboards")
    print("for deep learning models with Plotly visualizations.")
    print("\n" + "=" * 70)
    
    # Run examples
    examples = {
        "1": ("Text Classification Dashboard", text_classification_dashboard_example),
        "2": ("Image Classification Dashboard", image_classification_dashboard_example),
        "3": ("Multi-Model Dashboard", multi_model_dashboard_example),
        "4": ("Custom Dashboard Layout", custom_dashboard_layout_example),
        "5": ("Deployment Configuration", deployment_dashboard_example),
    }
    
    print("\nAvailable Examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    
    print("\nTo run a specific example, import and call it:")
    print("  from examples.deep_learning_dashboard_example import text_classification_dashboard_example")
    print("  dashboard = text_classification_dashboard_example()")
    print("  dashboard.run(port=8050)")
    
    print("\n" + "=" * 70)
    print("Quick Start:")
    print("=" * 70)
    
    quick_start = """
# Basic usage:
from explainerdashboard import TextClassificationExplainer, ExplainerDashboard
from explainerdashboard.dashboard_components import TextClassificationComponent
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# 1. Load your model
model = AutoModelForSequenceClassification.from_pretrained("your-model")
tokenizer = AutoTokenizer.from_pretrained("your-model")

# 2. Create explainer
explainer = TextClassificationExplainer(model, tokenizer)

# 3. Create component with Plotly visualizations
component = TextClassificationComponent(explainer)

# 4. Create dashboard
dashboard = ExplainerDashboard(explainer, tabs=[component])

# 5. Run!
dashboard.run(port=8050)
"""
    
    print(quick_start)
    
    print("\n📚 For more information:")
    print("  - Documentation: See DEEP_LEARNING_EXPLAINERS.md")
    print("  - Examples: See examples/deep_learning_examples.py")
    print("  - Components: See explainerdashboard/dashboard_components/deeplearning_components.py")
    
    print("\n" + "=" * 70)
    print("✅ All examples loaded successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
    
    # Uncomment to run a specific example:
    # dashboard = text_classification_dashboard_example()
    # dashboard.run(port=8050)
