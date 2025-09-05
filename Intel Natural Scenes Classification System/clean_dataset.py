import os
from PIL import Image

def clean_dataset(directory):
    """
    Recursively finds all images in a directory, verifies them,
    and removes any that are corrupted or unreadable.
    """
    # Check if the directory exists to avoid errors
    if not os.path.isdir(directory):
        print(f"Warning: Directory not found, skipping: {directory}")
        return

    print(f"Scanning directory: {directory}")
    removed_count = 0
    # os.walk is perfect for iterating through all subdirectories
    for root, _, files in os.walk(directory):
        for file in files:
            # Check for common image file extensions
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                file_path = os.path.join(root, file)
                try:
                    # Open the image file to check its integrity
                    with Image.open(file_path) as img:
                        # The verify() method checks for corruption.
                        # A full load() is also a good way to be sure.
                        img.load()
                except Exception as e:
                    # If any exception occurs, the file is likely corrupt or not a valid image
                    print(f"Found corrupted or invalid image: {file_path}")
                    print(f"  └─ Error: {e}")
                    try:
                        os.remove(file_path)
                        print(f"  └─ Successfully removed.")
                        removed_count += 1
                    except OSError as oe:
                        print(f"  └─ Error removing file: {oe}")
    
    if removed_count == 0:
        print("No corrupted images found in this directory.")
    else:
        print(f"Removed {removed_count} corrupted image(s) from this directory.")
    print("-" * 20)


# --- Corrected Path Definitions ---
# Define the base path where the dataset is located.
base_path = r"C:\Users\dmard\intel-image-classification"

# Use os.path.join to construct the correct, full paths.
# We also point to the nested directories where the class folders are.
train_path = os.path.join(base_path, 'seg_train', 'seg_train')
test_path = os.path.join(base_path, 'seg_test', 'seg_test')
pred_path = os.path.join(base_path, 'seg_pred', 'seg_pred') # Assuming pred also has a nested structure


# --- Run the Cleaning Process ---
print("Starting dataset cleaning process...\n")

clean_dataset(train_path)
clean_dataset(test_path)
clean_dataset(pred_path)

print("\nDataset cleaning complete.")
