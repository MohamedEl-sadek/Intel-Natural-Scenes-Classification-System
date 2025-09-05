import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import time
import os
import copy

# --- Corrected Path Definitions ---
# Define the base path and use os.path.join for robust path construction.
# Point directly to the nested folders containing the image classes.
base_path = r"C:\Users\dmard\intel-image-classification"
train_path = os.path.join(base_path, 'seg_train', 'seg_train')
test_path = os.path.join(base_path, 'seg_test', 'seg_test')

# --- Path Verification ---
print("--- Verifying Paths ---")
if not (os.path.exists(train_path) and os.path.exists(test_path)):
    print(f"Error: Training or validation path not found.")
    print(f"Checked train_path: {train_path}")
    print(f"Checked test_path: {test_path}")
    print("Please ensure the 'base_path' is correct and the nested folder structure exists.")
    exit()
print("Paths verified successfully.\n")


# --- Data Transformations ---
# Standard transformations for training (with augmentation) and validation.
data_transforms = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(150),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(150),
        transforms.CenterCrop(150),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

# --- Create Datasets and DataLoaders ---
# Use a try-except block to handle potential errors gracefully.
try:
    image_datasets = {
        'train': datasets.ImageFolder(train_path, data_transforms['train']),
        'val': datasets.ImageFolder(test_path, data_transforms['val'])
    }

    # Set num_workers=0 for compatibility, especially on Windows.
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=32, shuffle=True, num_workers=0),
        'val': DataLoader(image_datasets['val'], batch_size=32, shuffle=False, num_workers=0)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    print(f"Found {num_classes} classes: {class_names}")

except (FileNotFoundError, RuntimeError) as e:
    print(f"Error creating datasets or dataloaders: {e}")
    exit()


# --- Model Setup ---
# Detect if we have a GPU available, otherwise use CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# Load a pre-trained ResNet-18 model
model_ft = models.resnet18(weights="IMAGENET1K_V1")
# Get the number of input features for the classifier
num_ftrs = model_ft.fc.in_features
# Replace the final fully connected layer to match the number of classes in our dataset
model_ft.fc = nn.Linear(num_ftrs, num_classes)
# Move the model to the designated device (GPU or CPU)
model_ft = model_ft.to(device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer_ft = optim.SGD(model_ft.parameters(), lr=0.001, momentum=0.9)

# Define a learning rate scheduler to decrease the learning rate over time
exp_lr_scheduler = optim.lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)

# --- Training Function ---
def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f}')

    model.load_state_dict(best_model_wts)
    return model

# --- Start Training ---
# I've kept num_epochs=1 as you had, for a quick test run.
# For a full training session, you would increase this to 15-25.
model_ft = train_model(model_ft, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=1)

# --- Save the Model ---
model_save_path = 'intel_image_classification_model.pth'
torch.save(model_ft.state_dict(), model_save_path)
print(f"\nBest model weights saved to: {model_save_path}")
