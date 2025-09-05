import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# --- Corrected Path Definitions ---
# Define the base path where the 'seg_train' and 'seg_test' folders are located.
# Then, use os.path.join to correctly point to the nested folders containing the images.
base_path = r"C:\Users\dmard\intel-image-classification"
train_path = os.path.join(base_path, 'seg_train', 'seg_train')
test_path = os.path.join(base_path, 'seg_test', 'seg_test')

# --- Debugging: Verify that the paths are correct ---
print(f"--- Path Verification ---")
if os.path.exists(train_path) and os.path.exists(test_path):
    print(f"Train path found: {train_path}")
    print(f"Test path found: {test_path}")
    print(f"Classes found in train path: {os.listdir(train_path)}")
else:
    print("Error: One or both paths do not exist. Please check the 'base_path' variable.")
    exit() # Stop if paths are wrong
print("-------------------------\n")


# --- Data Transformations ---
# Define transformations for training (with augmentation) and validation (without augmentation)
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
# Use a try-except block for robustness, especially for the num_workers argument on Windows
try:
    image_datasets = {
        'train': datasets.ImageFolder(train_path, data_transforms['train']),
        'val': datasets.ImageFolder(test_path, data_transforms['val'])
    }

    # On Windows, it's often best practice to set num_workers=0 inside the main script
    # to avoid potential issues with multiprocessing.
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=32, shuffle=True, num_workers=0),
        'val': DataLoader(image_datasets['val'], batch_size=32, shuffle=False, num_workers=0)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes

    print(f'Class names: {class_names}')
    print(f'Dataset sizes: {dataset_sizes}')

    # Get a batch of training data to confirm the loader works
    inputs, classes = next(iter(dataloaders['train']))
    
    print(f"\nSuccessfully loaded a batch of {inputs.shape[0]} images.")
    print(f"Image tensor shape: {inputs.shape}")
    print(f"Labels tensor shape: {classes.shape}")

    print('\nPreprocessing pipeline created successfully.')

except FileNotFoundError as e:
    print(f"Error: The dataset was not found at the specified path.")
    print(e)
except Exception as e:
    print(f"An unexpected error occurred: {e}")

