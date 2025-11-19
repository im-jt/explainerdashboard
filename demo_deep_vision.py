import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import requests
from io import BytesIO

from explainerdashboard import ExplainerDashboard
from explainerdashboard.deep_explainers import ImageClassificationExplainer
from explainerdashboard.dashboard_components import ImageClassificationComponent

def get_image():
    url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
    response = requests.get(url)
    img = Image.open(BytesIO(response.content))
    return np.array(img)

def main():
    # Load model
    model = models.resnet18(pretrained=True)
    model.eval()
    
    # Define preprocessing
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    def preprocess_fn(image):
        if isinstance(image, np.ndarray):
            # Handle batch dimension if present
            if len(image.shape) == 4:
                return torch.stack([preprocess(img) for img in image])
            return preprocess(image)
        return preprocess(image)

    # Load ImageNet class names
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    class_names = requests.get(url).text.split('\n')
    
    # Create explainer
    # Target layer for Grad-CAM/Feature Maps (last conv layer of resnet18)
    target_layer = model.layer4[-1]
    
    explainer = ImageClassificationExplainer(
        model=model,
        class_names=class_names,
        framework="pytorch",
        preprocess_fn=preprocess_fn,
        target_layer=target_layer
    )
    
    # Create component
    component = ImageClassificationComponent(explainer)
    
    # Create dashboard
    db = ExplainerDashboard(explainer, component, title="Deep Vision Explainer", port=8050)
    db.run()

if __name__ == '__main__':
    main()
