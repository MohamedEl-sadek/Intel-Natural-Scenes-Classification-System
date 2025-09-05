import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- Corrected Path Definitions ---
# Define the base path and use os.path.join to point to the nested test set directory.
base_path = r"C:\Users\dmard\intel-image-classification"
test_path = os.path.join(base_path, 'seg_test', 'seg_test')
model_path = 'intel_image_classification_model.pth'

# --- Path and Model File Verification ---
print("--- Verifying Paths and Model File ---")
if not os.path.exists(test_path):
    print(f"Error: Test path not found at '{test_path}'. Please check the path.")
    exit()
if not os.path.exists(model_path):
    print(f"Error: Model file not found at '{model_path}'. Please ensure the model has been trained and saved.")
    exit()
print("Paths and model file verified successfully.\n")


# --- Data Transformations ---
# Use the same validation transforms as during training for consistency.
data_transforms = {
    'val': transforms.Compose([
        transforms.Resize(150),
        transforms.CenterCrop(150),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# --- Create Dataset and DataLoader ---
try:
    image_dataset = datasets.ImageFolder(test_path, data_transforms['val'])
    # Use num_workers=0 for compatibility, especially on Windows.
    dataloader = DataLoader(image_dataset, batch_size=32, shuffle=False, num_workers=0)
    class_names = image_dataset.classes
    print(f"Evaluating on {len(image_dataset)} validation images across {len(class_names)} classes.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()


# --- Model Loading ---
# Set up the device (GPU or CPU)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# Re-create the model structure (ResNet-18 with a modified final layer)
model_ft = models.resnet18(weights=None) # Set weights to None as we are loading our own
num_ftrs = model_ft.fc.in_features
model_ft.fc = nn.Linear(num_ftrs, len(class_names))

# Load the saved weights from your trained model
model_ft.load_state_dict(torch.load(model_path, map_location=device))
model_ft = model_ft.to(device)
model_ft.eval() # Set the model to evaluation mode


# --- Generate Predictions ---
# Store the true labels and the model's predictions
y_true = []
y_pred = []

# Disable gradient calculations for efficiency
with torch.no_grad():
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model_ft(inputs)
        _, preds = torch.max(outputs, 1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# --- Display Results ---
# 1. Classification Report (Precision, Recall, F1-Score)
print('\nClassification Report:')
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# 2. Confusion Matrix
print('\nGenerating Confusion Matrix...')
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names, annot_kws={"size": 12})
plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)
plt.title('Confusion Matrix', fontsize=16)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout() # Adjust layout to make room for labels
plt.savefig('confusion_matrix.png')
plt.show()

print('\nModel evaluation complete. "confusion_matrix.png" has been saved.')
