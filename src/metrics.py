import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, confusion_matrix

def compute_mse_with_matching(y_true, y_pred, centers_true, centers_pred):
    """
    Computes the Mean Squared Error (MSE) of cluster centers and mapping,
    using Hungarian matching to solve the label permutation problem.
    Matching is performed to maximize the overlap between y_true and y_pred.
    
    Args:
        y_true (array-like): Ground truth labels.
        y_pred (array-like): Predicted cluster labels.
        centers_true (array-like): Ground truth cluster centers.
        centers_pred (array-like): Predicted cluster centers.
        
    Returns:
        float: Mean Squared Error between true centers and matched predicted centers.
        dict: Mapping from predicted label to true label.
        float: Accuracy score after label matching.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    centers_true = np.asarray(centers_true)
    centers_pred = np.asarray(centers_pred)
    
    # Check if number of centers match
    n_true_centers = len(centers_true)
    n_pred_centers = len(centers_pred)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # To handle unequal number of unique labels in y_true and y_pred gracefully,
    # we enforce the cost matrix to be shape (M_true, M_pred)
    M = max(cm.shape[0], cm.shape[1], n_true_centers, n_pred_centers)
    cost_matrix = np.zeros((M, M))
    cost_matrix[:cm.shape[0], :cm.shape[1]] = cm
    
    # We want to MAXIMIZE overlap, which is equivalent to MINIMIZING negative overlap
    row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    
    # Create mapping: col_ind[i] is the predicted label that maps to true label row_ind[i]
    # We want to map from old predicted label to new true label index
    pred_to_true_mapping = {c: r for r, c in zip(row_ind, col_ind) if c < n_pred_centers and r < n_true_centers}
    
    # Align centers_pred to centers_true
    aligned_centers_pred = np.zeros_like(centers_true)
    for pred_idx, true_idx in pred_to_true_mapping.items():
        aligned_centers_pred[true_idx] = centers_pred[pred_idx]
        
    # Compute center MSE
    mse = np.mean((centers_true - aligned_centers_pred) ** 2)
    
    # Compute accuracy
    y_pred_matched = np.array([pred_to_true_mapping.get(y, -1) for y in y_pred])
    acc = np.mean(y_pred_matched == y_true)
    
    return mse, pred_to_true_mapping, acc

def compute_nmi(y_true, y_pred):
    """
    Computes Normalized Mutual Information (NMI) score using scikit-learn.
    
    Args:
        y_true (array-like): Ground truth labels.
        y_pred (array-like): Predicted cluster labels.
        
    Returns:
        float: NMI score.
    """
    return normalized_mutual_info_score(y_true, y_pred)

def compute_ari(y_true, y_pred):
    """
    Computes Adjusted Rand Index (ARI) score using scikit-learn.
    
    Args:
        y_true (array-like): Ground truth labels.
        y_pred (array-like): Predicted cluster labels.
        
    Returns:
        float: ARI score.
    """
    return adjusted_rand_score(y_true, y_pred)
