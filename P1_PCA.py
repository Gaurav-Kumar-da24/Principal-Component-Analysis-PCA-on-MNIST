
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import dataset_preprocess as dp
# 1 (i) Write a piece of code to run the PCA algorithm on this data-set.
def PCA(X, no_of_components):
    # n=number of rows and d=fetaures
    n,d=X.shape
    # Centre the data 
    X_mean = np.mean(X, axis=0)
    X_mean_centred = X - X_mean

    # Compute covariance matrix  (C=X'X/n)
    covariance_matrix = (1/n)*np.dot(X_mean_centred.T, X_mean_centred)

    # Compute eigenvalues and eigenvectors
    eigen_values, eigen_vectors = np.linalg.eigh(covariance_matrix)

    # Sort eigenvalues and eigenvectors in descending order
    sorted_indices = np.argsort(eigen_values)[::-1]
    eigen_values = eigen_values[sorted_indices]
    eigen_vectors = eigen_vectors[:, sorted_indices]

    # Select the top n_components
    components = eigen_vectors[:, :no_of_components]
    variance_ratio = eigen_values[:no_of_components] / np.sum(eigen_values)

    # Project data onto principal components
    X_PCA = np.dot(X_mean_centred, components)

    return X_PCA, components, variance_ratio, eigen_values


#PCA 
X=dp.sampled_dataset_vector
X_pca, components,variance_ratio,eigen_values= PCA(X, no_of_components=100)


# 1(i) Visualize the images of the principal components that you obtain.
def visualize_principal_components(components, n_components=10):
    """
    Visualize the top principal components as images.
    """
    plt.figure(figsize=(n_components, 5))
    for i in range(n_components):
        plt.subplot(2, 5, i + 1)
        plt.imshow(components[:, i].reshape(28, 28), cmap='gray')
        plt.title(f"PC {i+1}")
        plt.axis('off')
    plt.suptitle("TOP 10 Principal Components")
    plt.show()

# Visualize results
visualize_principal_components(components, n_components=10)  # Show top 10 components

def plot_variance(variance_ratio):
    """
    Plot the cumulative explained variance ratio.
    """
    cumulative_variance = np.cumsum(variance_ratio)
    plt.figure(figsize=(8, 5))
    plt.plot(cumulative_variance, marker='o')
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Variance")
    plt.title("Variance Ratio with increasing Principal Components")
    plt.grid()
    plt.show()
plot_variance(variance_ratio) 

# 1 (i) How much of the variance in the data-set is explained by each of the principal components?
def variance_PC(eigen_values):
    for i in range(20):
        print(f'PC{i}: {eigen_values[i]}')

variance_PC(eigen_values)



# 1.(ii)  Reconstruct the dataset with different dimensionalities
def reconstruct_data(X, components, n_components):
    # Project data onto the top `n_components`
    mean = np.mean(X, axis=0)
    X_centered = X - mean
    components=components[:, :n_components]
    X_projected = np.dot(X_centered,components )
    # Reconstruct from the projected data
    X_reconstructed = np.dot(X_projected, components.T) + mean
    return X_reconstructed

def visualize_reconstruction(X_original, X_reconstructed, n_samples=10):
    plt.figure(figsize=(12, 8))
    for i in range(n_samples):
        # Original images
        plt.subplot(2, n_samples, i + 1)
        plt.imshow(X_original[i].reshape(28, 28), cmap='gray')
        plt.title("Original")
        plt.axis('off')

        # Reconstructed images
        plt.subplot(2, n_samples, i + 1 + n_samples)
        plt.imshow(X_reconstructed[i].reshape(28, 28), cmap='gray')
        plt.title("Reconstructed")
        plt.axis('off')

    plt.suptitle("Original vs Reconstructed Images")
    plt.tight_layout()
    plt.show()


X=dp.sampled_dataset_vector
X_pca, components,variance_ratio,eigen_values= PCA(X, no_of_components=300)

# Reconstruct the dataset with different PC components
for d in [10, 50, 100, 150, 200, 300]:
    print(f"Reconstructing with {d} components...")
    X_reconstructed = reconstruct_data(X, components, n_components=d)
    visualize_reconstruction(X, X_reconstructed, n_samples=6)
    


# 1 (ii)If you had to pick a dimension d that can be used for a downstream
#  task where you need to classify the digits correctly, what would you pick and
#  why?
X=dp.sampled_dataset_vector
no_of_components=784
X_pca, components,variance_ratio,eigen_values= PCA(X, no_of_components)
pc_count=0
sum_of_var=0
for i in range(no_of_components):
    if sum_of_var >0.95:
        break
    sum_of_var=sum_of_var+variance_ratio[i]
    pc_count=pc_count+1
print(pc_count)
