import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D

# --- Corrected Path Definitions ---
# The train_path should point DIRECTLY to the folder containing the class subdirectories.
train_path = r"C:\Users\dmard\intel-image-classification\seg_train\seg_train"
test_path = r"C:\Users\dmard\intel-image-classification\seg_test\seg_test"

# --- Debugging: Let's verify the paths and their contents ---
print(f"--- Debugging Info ---")
print(f"Using Train Path: {train_path}")
print(f"Contents of Train Path: {os.listdir(train_path)}")
print(f"Using Test Path: {test_path}")
print(f"Contents of Test Path: {os.listdir(test_path)}")
print(f"----------------------\n")


# Get class names (these should be 'buildings', 'forest', etc.)
classes = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))]

# If 'classes' is empty or incorrect, there's a path problem.
if not classes or 'seg_train' in classes:
    print("Error: The 'classes' list is not being populated correctly.")
    print(f"Detected classes: {classes}")
    print("Please ensure 'train_path' is set to the directory that CONTAINS the class folders ('buildings', 'forest', etc.).")
    exit() # Exit the script if paths are wrong

# 1. Class Distribution
print('Class Distribution:')
train_counts = {c: len(os.listdir(os.path.join(train_path, c))) for c in classes}
print(f'Train: {train_counts}')

test_classes = [d for d in os.listdir(test_path) if os.path.isdir(os.path.join(test_path, d))]
test_counts = {c: len(os.listdir(os.path.join(test_path, c))) for c in test_classes}
print(f'Test: {test_counts}')


# Plot class distribution
plt.figure(figsize=(10, 5))
sns.barplot(x=list(train_counts.keys()), y=list(train_counts.values()))
plt.title('Train Data Class Distribution')
plt.xlabel('Class')
plt.ylabel('Count')
plt.savefig('train_class_distribution.png')
plt.show()

# 2. Sample Images
print('\nSample Images:')
plt.figure(figsize=(15, 10))
for i, c in enumerate(classes):
    class_dir = os.path.join(train_path, c)
    # Find the first actual file in the directory
    image_files = [f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))]
    if not image_files:
        print(f"Warning: No image files found in directory: {class_dir}")
        continue
    
    img_path = os.path.join(class_dir, image_files[0])
    
    try:
        img = Image.open(img_path)
        plt.subplot(2, 3, i + 1)
        plt.imshow(img)
        plt.title(c)
        plt.axis('off')
    except Exception as e:
        print(f"Error opening image {img_path}: {e}")

plt.savefig('sample_images.png')
plt.show()

# 3. Image Size Distribution
print('\nImage Size Distribution:')
image_sizes = []
for c in classes:
    class_dir = os.path.join(train_path, c)
    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)
        if os.path.isfile(img_path):
            try:
                with Image.open(img_path) as img:
                    image_sizes.append(img.size)
            except Exception:
                continue # Skip files that are not valid images

if image_sizes:
    df_sizes = pd.DataFrame(image_sizes, columns=['width', 'height'])
    plt.figure(figsize=(10, 5))
    sns.histplot(df_sizes['width'], bins=30, kde=True)
    plt.title('Image Width Distribution')
    plt.savefig('image_width_distribution.png')
    plt.show()

    plt.figure(figsize=(10, 5))
    sns.histplot(df_sizes['height'], bins=30, kde=True)
    plt.title('Image Height Distribution')
    plt.savefig('image_height_distribution.png')
    plt.show()
else:
    print("No valid image files found to generate size distribution plots.")


# 4. 3D Visualization (PCA on a subset of images)
print('\n3D Visualization (PCA):')
image_data = []
image_labels = []
for i, c in enumerate(classes):
    class_path = os.path.join(train_path, c)
    image_files = [f for f in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, f))]
    for img_name in image_files[:100]: # Using 100 images per class for efficiency
        img_path = os.path.join(class_path, img_name)
        try:
            with Image.open(img_path) as img:
                img = img.resize((64, 64)).convert('RGB') # Resize and ensure 3 channels
                image_data.append(np.array(img).flatten())
                image_labels.append(i)
        except Exception:
            continue

if image_data:
    image_data = np.array(image_data)
    image_labels = np.array(image_labels)

    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(image_data)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    scatter = ax.scatter(pca_result[:, 0], pca_result[:, 1], pca_result[:, 2], c=image_labels, cmap='viridis')
    
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=classes[i],
                                  markerfacecolor=scatter.cmap(scatter.norm(i)), markersize=10) for i in range(len(classes))]
    ax.legend(handles=legend_elements, title="Classes")

    ax.set_title('3D PCA of Image Data')
    ax.set_xlabel('PCA1')
    ax.set_ylabel('PCA2')
    ax.set_zlabel('PCA3')
    plt.savefig('3d_pca.png')
    plt.show()
else:
    print("No valid image data found to perform PCA.")

print('\nData exploration and visualization complete.')