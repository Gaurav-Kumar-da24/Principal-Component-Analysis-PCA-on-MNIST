import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO
# Load the dataset
file_path ="train-00000-of-00001.parquet"
dataset = pd.read_parquet(file_path)

# Function to sample 1000 images (100 iamge of each label 0,1,2,3,...,9)
def sample_images(dataset, sample_size=100):
    sampled_data = pd.DataFrame() 
    for i in range(10):  # Iterate through labels 0-9
        class_data = dataset[dataset['label'] == i]  # Filter by label
        sampled_class_data = class_data.sample(n=sample_size, random_state=42)  # Randomly sample
        sampled_data = pd.concat([sampled_data, sampled_class_data])  # Append to result
    
    return sampled_data.reset_index(drop=True)

# Create a random dataset with 100 images per class
sampled_dataset = sample_images(dataset, sample_size=100)
print(sampled_dataset.shape)
print(sampled_dataset['label'].value_counts())
print(sampled_dataset)


# Function to visualize random images from the sampled dataset
def visualize_sampled_dataset(sampled_dataset, n=10):
    sampled_rows = sampled_dataset.sample(n=n, random_state=42)
    
    plt.figure(figsize=(12, 6))
    for i, row in enumerate(sampled_rows.itertuples(), 1):
        image_bytes = row.image['bytes']
        image = Image.open(BytesIO(image_bytes))
        plt.subplot(1, n, i)
        plt.imshow(image, cmap='gray')
        plt.title(f"Label: {row.label}")
        plt.axis('off')
    plt.show()

# Visualize 10 random images from the sampled dataset
visualize_sampled_dataset(sampled_dataset, n=10)


# Convert sampled dataset images to vectors 
sampled_dataset_vector= []
sampled_dataset_label = sampled_dataset.label

for row in sampled_dataset.itertuples():
    image = Image.open(BytesIO(row.image['bytes'])).convert("L")  # Convert to grayscale
    image_array = np.array(image)  # Convert to a numpy array (28x28)
    vec_image=image_array.flatten()  # Flatten to a 1D array (784,)
    sampled_dataset_vector.append(vec_image)

sampled_dataset_vector=np.array(sampled_dataset_vector)
print(sampled_dataset_vector.shape)
print(sampled_dataset_vector)