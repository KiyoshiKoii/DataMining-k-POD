import numpy as np

def generate_gmm_data(n_samples, dimensions, centers, random_state=None):
    """
    Generates synthetic data from a Gaussian Mixture Model.
    
    Args:
        n_samples (int): Total number of samples to generate.
        dimensions (int): Number of features for each sample.
        centers (int or list/array): Number of components or pre-defined centers.
        random_state (int, optional): Random state for reproducible results.
        
    Returns:
        X (np.ndarray): Generated data matrix of shape (n_samples, dimensions).
        y (np.ndarray): Ground truth component labels.
        centers_true (np.ndarray): True centers of the GMM components.
    """
    if random_state is not None:
        np.random.seed(random_state)
        
    if isinstance(centers, int):
        n_components = centers
        # Randomly generate centers uniformly between -10 and 10
        centers_true = np.random.uniform(-10, 10, size=(n_components, dimensions))
    else:
        centers_true = np.asarray(centers)
        n_components = centers_true.shape[0]
        if centers_true.shape[1] != dimensions:
            raise ValueError("Dimension of centers must match 'dimensions' argument.")
            
    # Assign equal weights to all components
    weights = np.ones(n_components) / n_components
    
    # Generate number of samples per component
    samples_per_comp = np.random.multinomial(n_samples, weights)
    
    X = []
    y = []
    
    # Assume isotropic identity covariance for simplicity
    # Can be extended to more complex covariance matrices
    cov = np.eye(dimensions)
    
    for i in range(n_components):
        if samples_per_comp[i] > 0:
            comp_samples = np.random.multivariate_normal(
                mean=centers_true[i], 
                cov=cov, 
                size=samples_per_comp[i]
            )
            X.append(comp_samples)
            y.extend([i] * samples_per_comp[i])
            
    X = np.vstack(X)
    y = np.array(y)
    
    # Shuffle the dataset
    indices = np.random.permutation(n_samples)
    X = X[indices]
    y = y[indices]
    
    return X, y, centers_true

def apply_mcar_mask(X, missing_rate, random_state=None):
    """
    Applies Missing Completely At Random (MCAR) mask to the data using a Bernoulli distribution.
    
    Args:
        X (np.ndarray): Original data matrix.
        missing_rate (float): Probability of a value being missing (0 <= missing_rate < 1).
        random_state (int, optional): Random state for reproducibility.
        
    Returns:
        X_missing (np.ndarray): Data matrix with missing values marked as np.nan.
        mask (np.ndarray): Boolean mask where True indicates a missing value.
    """
    if not (0 <= missing_rate < 1):
        raise ValueError("Missing rate must be between 0 and 1.")
        
    if random_state is not None:
        np.random.seed(random_state)
        
    # Generate Bernoulli mask: 1 with probability missing_rate
    mask = np.random.binomial(n=1, p=missing_rate, size=X.shape).astype(bool)
    
    X_missing = X.copy()
    X_missing[mask] = np.nan
    
    return X_missing, mask
