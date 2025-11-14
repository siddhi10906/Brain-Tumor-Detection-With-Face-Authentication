import os

# Apne dataset ka path daalo
base_dir = "mri_dataset/training"  
classes = ["glioma", "meningioma", "notumor", "pituitary"]

for c in classes:
    path = os.path.join(base_dir, c)
    if os.path.exists(path):
        print(c, "→", len(os.listdir(path)))
    else:
        print(c, "→ folder not found!")
