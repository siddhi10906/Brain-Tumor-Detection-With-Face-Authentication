import os, torch, torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CLASS_NAMES = ["glioma","meningioma","notumor","pituitary"]

class MRIClassifier:
    def __init__(self, weights_path="static/models/mri_classifier.pth", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # DenseNet121 head → 4 classes
        self.model = models.densenet121(weights=None)
        in_f = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_f, len(CLASS_NAMES))
        self.model.to(self.device).eval()
        if os.path.exists(weights_path):
            print(f"Loading weights from {weights_path} ...")
            
            state = torch.load(weights_path, map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = {k.replace("model.", ""): v for k, v in state["state_dict"].items()}
            self.model.load_state_dict(state, strict=False)
            print(" Weights loaded successfully")
        else:
            print("No weights found! Model is untrained.")

        self.tf = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    @torch.no_grad()
    def predict(self, img_path:str):
        img = Image.open(img_path).convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1).squeeze(0).cpu().numpy()
        idx = int(probs.argmax())
        return CLASS_NAMES[idx], float(probs[idx]*100)
