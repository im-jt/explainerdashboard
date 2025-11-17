"""
Examples of using Deep Learning Explainers for PyTorch and TensorFlow models.

This file demonstrates usage for:
1. Text Classification
2. Text Generation
3. Image Classification
4. Image Segmentation
5. Object Detection
"""

import numpy as np
from explainerdashboard import (
    TextClassificationExplainer,
    TextGenerationExplainer,
    ImageClassificationExplainer,
    ImageSegmentationExplainer,
    ObjectDetectionExplainer,
)

# ============================================================================
# 1. TEXT CLASSIFICATION EXAMPLE
# ============================================================================

def text_classification_example_pytorch():
    """Example using a PyTorch text classification model (e.g., BERT)."""
    
    # Load a pretrained model and tokenizer (example with Hugging Face)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create explainer
    explainer = TextClassificationExplainer(
        model=model,
        tokenizer=tokenizer,
        class_names=["negative", "positive"],
        framework="pytorch",
        device="cpu"
    )
    
    # Example text
    text = "This movie was absolutely fantastic! I loved every minute of it."
    
    # Get prediction
    prediction = explainer.predict(text)
    print(f"Prediction: {prediction}")
    print(f"Predicted class: {explainer.class_names[np.argmax(prediction)]}")
    
    # Generate SHAP explanation
    shap_explanation = explainer.explain(text, method="shap")
    print("\nSHAP Explanation:")
    print(f"Tokens: {shap_explanation['tokens']}")
    print(f"SHAP values: {shap_explanation['shap_values']}")
    
    # Generate LIME explanation
    lime_explanation = explainer.explain(text, method="lime", num_samples=100)
    print("\nLIME Explanation:")
    print(f"Word importances: {lime_explanation['word_importances']}")
    
    # Visualize attention (if model supports it)
    try:
        attention_explanation = explainer.explain(text, method="attention")
        print("\nAttention Weights:")
        print(f"Average attention: {attention_explanation['attention_weights']}")
    except Exception as e:
        print(f"Attention visualization not available: {e}")
    
    # Generate Integrated Gradients explanation
    try:
        ig_explanation = explainer.explain(text, method="integrated_gradients")
        print("\nIntegrated Gradients:")
        print(f"Attributions: {ig_explanation['attributions']}")
    except Exception as e:
        print(f"Integrated Gradients not available: {e}")


def text_classification_example_tensorflow():
    """Example using a TensorFlow text classification model."""
    
    import tensorflow as tf
    from transformers import TFAutoModelForSequenceClassification, AutoTokenizer
    
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    model = TFAutoModelForSequenceClassification.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create explainer
    explainer = TextClassificationExplainer(
        model=model,
        tokenizer=tokenizer,
        class_names=["negative", "positive"],
        framework="tensorflow"
    )
    
    # Example text
    text = "This product is terrible. I want my money back!"
    
    # Get prediction
    prediction = explainer.predict(text)
    print(f"Prediction: {prediction}")
    print(f"Predicted class: {explainer.class_names[np.argmax(prediction)]}")
    
    # Generate explanations
    lime_explanation = explainer.explain(text, method="lime")
    print("\nLIME Explanation:")
    print(f"Word importances: {lime_explanation['word_importances']}")


# ============================================================================
# 2. TEXT GENERATION EXAMPLE
# ============================================================================

def text_generation_example_pytorch():
    """Example using a PyTorch text generation model (e.g., GPT-2)."""
    
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model_name = "gpt2"
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Create explainer
    explainer = TextGenerationExplainer(
        model=model,
        tokenizer=tokenizer,
        framework="pytorch",
        device="cpu"
    )
    
    # Example prompt
    prompt = "Once upon a time, in a land far away,"
    
    # Generate text
    generated_text = explainer.predict(prompt, max_new_tokens=50)
    print(f"Generated text: {generated_text}")
    
    # Explain generation with attention
    attention_explanation = explainer.explain(prompt, method="attention")
    print("\nAttention Explanation:")
    print(f"Tokens: {attention_explanation['tokens'][:20]}")  # First 20 tokens
    
    # Token attribution
    attribution_explanation = explainer.explain(prompt, method="token_attribution")
    print("\nToken Attribution:")
    print(attribution_explanation)


# ============================================================================
# 3. IMAGE CLASSIFICATION EXAMPLE
# ============================================================================

def image_classification_example_pytorch():
    """Example using a PyTorch image classification model (e.g., ResNet)."""
    
    import torch
    import torchvision.models as models
    import torchvision.transforms as transforms
    from PIL import Image
    
    # Load pretrained ResNet
    model = models.resnet50(pretrained=True)
    model.eval()
    
    # ImageNet class names (first 5 for demo)
    class_names = ["tench", "goldfish", "great white shark", "tiger shark", "hammerhead"]
    
    # Preprocessing function
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    def preprocess_fn(img):
        if isinstance(img, np.ndarray):
            return preprocess(img).unsqueeze(0).numpy()
        return img
    
    # Get target layer for Grad-CAM (last conv layer)
    target_layer = model.layer4[-1]
    
    # Create explainer
    explainer = ImageClassificationExplainer(
        model=model,
        class_names=class_names,
        framework="pytorch",
        device="cpu",
        target_layer=target_layer,
        preprocess_fn=preprocess_fn
    )
    
    # Create a random image (in practice, load a real image)
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Get prediction
    prediction = explainer.predict(image)
    print(f"Prediction: {prediction[0][:5]}")  # First 5 class probabilities
    
    # Generate Grad-CAM explanation
    try:
        gradcam_explanation = explainer.explain(image, method="gradcam")
        print("\nGrad-CAM Explanation:")
        print(f"Heatmap shape: {gradcam_explanation['heatmap'].shape}")
        print(f"Predicted class: {gradcam_explanation['predicted_class']}")
    except Exception as e:
        print(f"Grad-CAM not available: {e}")
    
    # Generate saliency map
    try:
        saliency_explanation = explainer.explain(image, method="saliency")
        print("\nSaliency Map:")
        print(f"Saliency shape: {saliency_explanation['saliency_map'].shape}")
    except Exception as e:
        print(f"Saliency map not available: {e}")
    
    # Generate Integrated Gradients
    try:
        ig_explanation = explainer.explain(image, method="integrated_gradients")
        print("\nIntegrated Gradients:")
        print(f"Attributions shape: {ig_explanation['attributions'].shape}")
    except Exception as e:
        print(f"Integrated Gradients not available: {e}")
    
    # Generate LIME explanation
    try:
        lime_explanation = explainer.explain(image, method="lime")
        print("\nLIME Explanation generated")
    except Exception as e:
        print(f"LIME not available: {e}")
    
    # Generate occlusion explanation
    try:
        occlusion_explanation = explainer.explain(image, method="occlusion")
        print("\nOcclusion Map:")
        print(f"Occlusion shape: {occlusion_explanation['occlusion_map'].shape}")
    except Exception as e:
        print(f"Occlusion not available: {e}")


def image_classification_example_tensorflow():
    """Example using a TensorFlow image classification model."""
    
    import tensorflow as tf
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.applications.resnet50 import preprocess_input
    
    # Load pretrained ResNet
    model = ResNet50(weights='imagenet')
    
    class_names = ["tench", "goldfish", "great white shark", "tiger shark", "hammerhead"]
    
    def preprocess_fn(img):
        if len(img.shape) == 3:
            img = np.expand_dims(img, 0)
        return preprocess_input(img.astype('float32'))
    
    # Create explainer
    explainer = ImageClassificationExplainer(
        model=model,
        class_names=class_names,
        framework="tensorflow",
        preprocess_fn=preprocess_fn
    )
    
    # Create a random image
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Get prediction
    prediction = explainer.predict(image)
    print(f"Prediction: {prediction[0][:5]}")


# ============================================================================
# 4. IMAGE SEGMENTATION EXAMPLE
# ============================================================================

def image_segmentation_example_pytorch():
    """Example using a PyTorch segmentation model (e.g., DeepLabV3)."""
    
    import torch
    import torchvision.models.segmentation as segmentation
    import torchvision.transforms as transforms
    
    # Load pretrained DeepLabV3
    model = segmentation.deeplabv3_resnet50(pretrained=True)
    model.eval()
    
    # PASCAL VOC class names (subset)
    class_names = ["background", "airplane", "bicycle", "bird", "boat", "bottle"]
    
    # Preprocessing
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((520, 520)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    def preprocess_fn(img):
        if isinstance(img, np.ndarray):
            return preprocess(img).unsqueeze(0).numpy()
        return img
    
    # Create explainer
    explainer = ImageSegmentationExplainer(
        model=model,
        class_names=class_names,
        framework="pytorch",
        device="cpu",
        preprocess_fn=preprocess_fn
    )
    
    # Create a random image
    image = np.random.randint(0, 255, (520, 520, 3), dtype=np.uint8)
    
    # Get segmentation
    segmentation_probs = explainer.predict(image)
    print(f"Segmentation shape: {segmentation_probs.shape}")
    
    # Explain class activation
    class_activation = explainer.explain(image, method="class_activation", target_class=1)
    print("\nClass Activation:")
    print(f"Segmentation mask shape: {class_activation['segmentation_mask'].shape}")
    print(f"Target class probability map shape: {class_activation['class_probability_map'].shape}")
    
    # Explain uncertainty
    uncertainty = explainer.explain(image, method="uncertainty")
    print("\nUncertainty Analysis:")
    print(f"Entropy map shape: {uncertainty['entropy_map'].shape}")
    print(f"Confidence map shape: {uncertainty['confidence_map'].shape}")


def image_segmentation_example_tensorflow():
    """Example using a TensorFlow segmentation model."""
    
    import tensorflow as tf
    
    # Load or define a segmentation model
    # This is a simplified example - you would load your actual model
    model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Add segmentation head (example)
    x = model.output
    x = tf.keras.layers.Conv2D(21, (1, 1), activation='softmax')(x)
    x = tf.keras.layers.UpSampling2D(size=(32, 32), interpolation='bilinear')(x)
    model = tf.keras.Model(inputs=model.input, outputs=x)
    
    class_names = ["background", "person", "car", "bike"]
    
    # Create explainer
    explainer = ImageSegmentationExplainer(
        model=model,
        class_names=class_names,
        framework="tensorflow"
    )
    
    # Create a random image
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    # Get segmentation
    segmentation_probs = explainer.predict(image)
    print(f"Segmentation shape: {segmentation_probs.shape}")


# ============================================================================
# 5. OBJECT DETECTION EXAMPLE
# ============================================================================

def object_detection_example_pytorch():
    """Example using a PyTorch object detection model (e.g., Faster R-CNN)."""
    
    import torch
    import torchvision.models.detection as detection
    import torchvision.transforms as transforms
    
    # Load pretrained Faster R-CNN
    model = detection.fasterrcnn_resnet50_fpn(pretrained=True)
    model.eval()
    
    # COCO class names (subset)
    class_names = ["background", "person", "bicycle", "car", "motorcycle", "airplane"]
    
    # Preprocessing
    def preprocess_fn(img):
        if isinstance(img, np.ndarray):
            # Convert to tensor and normalize
            img = torch.from_numpy(img).float() / 255.0
            if img.ndim == 3:
                img = img.permute(2, 0, 1)  # HWC to CHW
            return img.unsqueeze(0).numpy()
        return img
    
    # Create explainer
    explainer = ObjectDetectionExplainer(
        model=model,
        class_names=class_names,
        framework="pytorch",
        device="cpu",
        confidence_threshold=0.5,
        preprocess_fn=preprocess_fn
    )
    
    # Create a random image
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Get detections
    detections = explainer.predict(image)
    print(f"Number of detections: {len(detections['boxes'])}")
    print(f"Boxes: {detections['boxes']}")
    print(f"Scores: {detections['scores']}")
    print(f"Labels: {detections['labels']}")
    
    # Explain bounding box importance
    bbox_explanation = explainer.explain(image, method="bbox_importance")
    print("\nBounding Box Importance:")
    print(f"Number of detections: {bbox_explanation['num_detections']}")
    
    # Explain specific detection with occlusion (computationally expensive)
    if len(detections['boxes']) > 0:
        try:
            occlusion_explanation = explainer.explain(
                image, 
                method="occlusion", 
                detection_idx=0
            )
            print("\nOcclusion Analysis:")
            print(f"Target box: {occlusion_explanation['target_box']}")
            print(f"Occlusion map shape: {occlusion_explanation['occlusion_map'].shape}")
        except Exception as e:
            print(f"Occlusion analysis not available: {e}")


def object_detection_example_tensorflow():
    """Example using a TensorFlow object detection model."""
    
    import tensorflow as tf
    
    # Load a TensorFlow Hub model or your own detection model
    # This is a placeholder - you would load your actual model
    
    class_names = ["person", "car", "dog", "cat"]
    
    # Simplified model placeholder
    class SimpleDetectionModel(tf.keras.Model):
        def call(self, inputs):
            # Placeholder - return dummy detections
            batch_size = tf.shape(inputs)[0]
            return {
                'detection_boxes': tf.zeros((batch_size, 10, 4)),
                'detection_scores': tf.zeros((batch_size, 10)),
                'detection_classes': tf.zeros((batch_size, 10), dtype=tf.int32),
            }
    
    model = SimpleDetectionModel()
    
    # Create explainer
    explainer = ObjectDetectionExplainer(
        model=model,
        class_names=class_names,
        framework="tensorflow",
        confidence_threshold=0.5
    )
    
    # Create a random image
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Get detections
    detections = explainer.predict(image)
    print(f"Number of detections: {len(detections['boxes'])}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("DEEP LEARNING EXPLAINER EXAMPLES")
    print("=" * 80)
    
    # Uncomment the examples you want to run:
    
    print("\n" + "=" * 80)
    print("1. TEXT CLASSIFICATION - PYTORCH")
    print("=" * 80)
    # text_classification_example_pytorch()
    
    print("\n" + "=" * 80)
    print("2. TEXT CLASSIFICATION - TENSORFLOW")
    print("=" * 80)
    # text_classification_example_tensorflow()
    
    print("\n" + "=" * 80)
    print("3. TEXT GENERATION - PYTORCH")
    print("=" * 80)
    # text_generation_example_pytorch()
    
    print("\n" + "=" * 80)
    print("4. IMAGE CLASSIFICATION - PYTORCH")
    print("=" * 80)
    # image_classification_example_pytorch()
    
    print("\n" + "=" * 80)
    print("5. IMAGE CLASSIFICATION - TENSORFLOW")
    print("=" * 80)
    # image_classification_example_tensorflow()
    
    print("\n" + "=" * 80)
    print("6. IMAGE SEGMENTATION - PYTORCH")
    print("=" * 80)
    # image_segmentation_example_pytorch()
    
    print("\n" + "=" * 80)
    print("7. IMAGE SEGMENTATION - TENSORFLOW")
    print("=" * 80)
    # image_segmentation_example_tensorflow()
    
    print("\n" + "=" * 80)
    print("8. OBJECT DETECTION - PYTORCH")
    print("=" * 80)
    # object_detection_example_pytorch()
    
    print("\n" + "=" * 80)
    print("9. OBJECT DETECTION - TENSORFLOW")
    print("=" * 80)
    # object_detection_example_tensorflow()
    
    print("\n" + "=" * 80)
    print("Examples completed!")
    print("Uncomment the function calls above to run specific examples.")
    print("=" * 80)
