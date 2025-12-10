"""
K-Nearest Neighbors (KNN) - From Scratch Implementation

Building KNN classifier and regressor from absolute scratch using only numpy!

What we'll build:
1. Distance calculation functions (Euclidean, Manhattan)
2. KNNClassifier class with fit() and predict()
3. KNNRegressor class for predicting numbers
4. Multiple examples with detailed explanations
"""

import numpy as np
from collections import Counter

# ============================================================
# PART 1: DISTANCE FUNCTIONS
# ============================================================

def euclidean_distance(x1, x2):
    """
    Calculate Euclidean distance between two points
    
    Formula: d = √[Σ(x₁ᵢ - x₂ᵢ)²]
    
    Parameters:
    -----------
    x1, x2 : numpy arrays
        Two points in n-dimensional space
    
    Returns:
    --------
    distance : float
        Euclidean distance between points
    
    Example:
    --------
    x1 = [1, 2, 3]
    x2 = [4, 5, 6]
    d = √[(4-1)² + (5-2)² + (6-3)²]
      = √[9 + 9 + 9]
      = √27
      = 5.196
    """
    # Calculate squared differences
    squared_diff = (x1 - x2) ** 2
    
    # Sum all squared differences
    sum_squared_diff = np.sum(squared_diff)
    
    # Take square root
    distance = np.sqrt(sum_squared_diff)
    
    return distance


def manhattan_distance(x1, x2):
    """
    Calculate Manhattan (City Block) distance between two points
    
    Formula: d = Σ|x₁ᵢ - x₂ᵢ|
    
    Like walking through city blocks - only horizontal and vertical moves!
    
    Parameters:
    -----------
    x1, x2 : numpy arrays
        Two points in n-dimensional space
    
    Returns:
    --------
    distance : float
        Manhattan distance between points
    
    Example:
    --------
    x1 = [1, 2]
    x2 = [4, 6]
    d = |4-1| + |6-2|
      = 3 + 4
      = 7
    """
    # Calculate absolute differences
    abs_diff = np.abs(x1 - x2)
    
    # Sum all absolute differences
    distance = np.sum(abs_diff)
    
    return distance


# ============================================================
# PART 2: KNN CLASSIFIER
# ============================================================

class KNNClassifier:
    """
    K-Nearest Neighbors Classifier built from scratch
    
    Predicts class by majority vote of K nearest neighbors
    """
    
    def __init__(self, k=3, distance_metric='euclidean'):
        """
        Initialize KNN classifier
        
        Parameters:
        -----------
        k : int
            Number of neighbors to consider (default: 3)
        distance_metric : str
            'euclidean' or 'manhattan' (default: 'euclidean')
        """
        self.k = k
        self.distance_metric = distance_metric
        self.X_train = None
        self.y_train = None
    
    
    def fit(self, X, y):
        """
        "Train" the model (just stores the training data!)
        
        KNN is a "lazy learner" - no actual training happens!
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Training data
        y : numpy array, shape (n_samples,)
            Target labels
        """
        self.X_train = X
        self.y_train = y
        print(f"KNN 'trained'! Stored {len(X)} samples")
        print(f"Using K={self.k}, distance={self.distance_metric}")
    
    
    def predict(self, X):
        """
        Predict class labels for samples
        
        Process for each sample:
        1. Calculate distance to all training points
        2. Find K nearest neighbors
        3. Take majority vote of their labels
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Data to predict
        
        Returns:
        --------
        predictions : numpy array, shape (n_samples,)
            Predicted class labels
        """
        predictions = np.array([self._predict_single(x) for x in X])
        return predictions
    
    
    def _predict_single(self, x):
        """
        Predict class for a single sample
        
        Parameters:
        -----------
        x : numpy array
            Single sample to predict
        
        Returns:
        --------
        prediction : int or float
            Predicted class label
        """
        # STEP 1: Calculate distances to all training points
        if self.distance_metric == 'euclidean':
            distances = [euclidean_distance(x, x_train) for x_train in self.X_train]
        else:  # manhattan
            distances = [manhattan_distance(x, x_train) for x_train in self.X_train]
        
        # STEP 2: Get indices of K nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        
        # STEP 3: Get labels of K nearest neighbors
        k_nearest_labels = self.y_train[k_indices]
        
        # STEP 4: Majority vote (most common label)
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        
        return most_common
    
    
    def score(self, X, y):
        """
        Calculate accuracy on test data
        
        Parameters:
        -----------
        X : numpy array
            Test features
        y : numpy array
            True labels
        
        Returns:
        --------
        accuracy : float
            Proportion of correct predictions
        """
        predictions = self.predict(X)
        accuracy = np.mean(predictions == y)
        return accuracy


# ============================================================
# PART 3: KNN REGRESSOR
# ============================================================

class KNNRegressor:
    """
    K-Nearest Neighbors Regressor built from scratch
    
    Predicts value by averaging K nearest neighbors
    """
    
    def __init__(self, k=3, distance_metric='euclidean', weights='uniform'):
        """
        Initialize KNN regressor
        
        Parameters:
        -----------
        k : int
            Number of neighbors to consider
        distance_metric : str
            'euclidean' or 'manhattan'
        weights : str
            'uniform': All neighbors equally important
            'distance': Closer neighbors more important
        """
        self.k = k
        self.distance_metric = distance_metric
        self.weights = weights
        self.X_train = None
        self.y_train = None
    
    
    def fit(self, X, y):
        """
        "Train" the model (stores training data)
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Training data
        y : numpy array, shape (n_samples,)
            Target values
        """
        self.X_train = X
        self.y_train = y
        print(f"KNN Regressor 'trained'! Stored {len(X)} samples")
    
    
    def predict(self, X):
        """
        Predict values for samples
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Data to predict
        
        Returns:
        --------
        predictions : numpy array, shape (n_samples,)
            Predicted values
        """
        predictions = np.array([self._predict_single(x) for x in X])
        return predictions
    
    
    def _predict_single(self, x):
        """
        Predict value for a single sample
        
        Parameters:
        -----------
        x : numpy array
            Single sample to predict
        
        Returns:
        --------
        prediction : float
            Predicted value
        """
        # Calculate distances
        if self.distance_metric == 'euclidean':
            distances = np.array([euclidean_distance(x, x_train) for x_train in self.X_train])
        else:
            distances = np.array([manhattan_distance(x, x_train) for x_train in self.X_train])
        
        # Get K nearest neighbors
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_values = self.y_train[k_indices]
        
        # Calculate prediction based on weights
        if self.weights == 'uniform':
            # Simple average
            prediction = np.mean(k_nearest_values)
        else:  # distance-weighted
            # Closer neighbors get more weight
            k_distances = distances[k_indices]
            
            # Avoid division by zero (if distance is 0, that point should dominate)
            # Add small epsilon to avoid division by zero
            weights = 1 / (k_distances + 1e-10)
            
            # Weighted average
            prediction = np.sum(weights * k_nearest_values) / np.sum(weights)
        
        return prediction
    
    
    def score(self, X, y):
        """
        Calculate R² score on test data
        
        R² = 1 - (SS_res / SS_tot)
        where SS_res = sum of squared residuals
              SS_tot = total sum of squares
        
        R² = 1.0 → Perfect predictions
        R² = 0.0 → As good as predicting mean
        
        Parameters:
        -----------
        X : numpy array
            Test features
        y : numpy array
            True values
        
        Returns:
        --------
        r2 : float
            R² score
        """
        predictions = self.predict(X)
        
        # Sum of squared residuals
        ss_res = np.sum((y - predictions) ** 2)
        
        # Total sum of squares
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        # R² score
        r2 = 1 - (ss_res / ss_tot)
        
        return r2


# ============================================================
# EXAMPLE 1: Simple 2D Classification
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Simple 2D Classification (Fruits)")
print("=" * 60)

# Create fruit dataset
# Features: [Weight (g), Sweetness (0-10)]
# Target: 0=Apple, 1=Orange

X_train = np.array([
    [150, 7],   # Apple
    [160, 8],   # Apple
    [170, 7],   # Apple
    [180, 9],   # Orange
    [190, 9],   # Orange
    [200, 10],  # Orange
    [155, 7],   # Apple
    [185, 9],   # Orange
])

y_train = np.array([0, 0, 0, 1, 1, 1, 0, 1])

print("\nTraining Data:")
print("Weight | Sweetness | Fruit")
print("-" * 35)
for i in range(len(X_train)):
    fruit = "Apple" if y_train[i] == 0 else "Orange"
    print(f"{X_train[i, 0]:6} | {X_train[i, 1]:9} | {fruit}")

# Train KNN
knn = KNNClassifier(k=3, distance_metric='euclidean')
knn.fit(X_train, y_train)

# Test predictions
X_test = np.array([
    [165, 7],   # Should be Apple
    [195, 10],  # Should be Orange
    [175, 8],   # Border case
])

print("\nTest Predictions:")
predictions = knn.predict(X_test)

print("Weight | Sweetness | Prediction")
print("-" * 38)
for i in range(len(X_test)):
    fruit = "Apple" if predictions[i] == 0 else "Orange"
    print(f"{X_test[i, 0]:6} | {X_test[i, 1]:9} | {fruit}")

print(f"\nTraining Accuracy: {knn.score(X_train, y_train):.2%}")


# ============================================================
# EXAMPLE 2: Understanding Distance Metrics
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Comparing Distance Metrics")
print("=" * 60)

# Two points
point_a = np.array([2, 3])
point_b = np.array([5, 7])

print(f"\nPoint A: {point_a}")
print(f"Point B: {point_b}")

# Calculate distances
euclidean_dist = euclidean_distance(point_a, point_b)
manhattan_dist = manhattan_distance(point_a, point_b)

print(f"\nEuclidean Distance:")
print(f"  √[(5-2)² + (7-3)²] = √[9 + 16] = √25 = {euclidean_dist:.2f}")

print(f"\nManhattan Distance:")
print(f"  |5-2| + |7-3| = 3 + 4 = {manhattan_dist:.2f}")

print("\nWhen to use which?")
print("  Euclidean: General purpose, 'as the crow flies'")
print("  Manhattan: When movement is grid-based (city blocks)")


# ============================================================
# EXAMPLE 3: Impact of K Value
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Impact of K Value")
print("=" * 60)

# Create dataset with some noise
np.random.seed(42)
X_noise = np.random.randn(30, 2)
# Add clear separation
X_noise[:15, 0] -= 2  # Class 0 on left
X_noise[15:, 0] += 2  # Class 1 on right
y_noise = np.array([0] * 15 + [1] * 15)

# Add one outlier
X_noise = np.vstack([X_noise, [1.5, 0]])  # Class 0 point near Class 1
y_noise = np.append(y_noise, 0)

print("\nTesting different K values:")
print("-" * 50)

# Test different K values
k_values = [1, 3, 5, 7, 9, 15]

# Create test point near the outlier
X_test_k = np.array([[1.6, 0.1]])

print("K  | Prediction | Reasoning")
print("-" * 50)

for k in k_values:
    knn_k = KNNClassifier(k=k)
    knn_k.fit(X_noise, y_noise)
    pred = knn_k.predict(X_test_k)[0]
    
    if k == 1:
        reason = "Only looks at outlier"
    elif k <= 5:
        reason = "Balanced local view"
    else:
        reason = "Considers broader area"
    
    print(f"{k:2} | {pred:10} | {reason}")

print("\nConclusion:")
print("  K=1: Too sensitive to noise (picked the outlier)")
print("  K=3-5: Good balance")
print("  K=9+: Smoother but might blur boundaries")


# ============================================================
# EXAMPLE 4: KNN for Regression (House Prices)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 4: KNN Regression (House Price Prediction)")
print("=" * 60)

# House data: [Size (sqft), Bedrooms]
X_houses = np.array([
    [1000, 2],  # $200k
    [1500, 3],  # $280k
    [2000, 3],  # $350k
    [2500, 4],  # $420k
    [1200, 2],  # $220k
    [1800, 3],  # $310k
    [2200, 4],  # $400k
    [1100, 2],  # $210k
])

y_houses = np.array([200, 280, 350, 420, 220, 310, 400, 210])  # Prices in $k

print("\nTraining Data:")
print("Size | Beds | Price ($k)")
print("-" * 30)
for i in range(len(X_houses)):
    print(f"{X_houses[i, 0]:4} | {X_houses[i, 1]:.0f}    | {y_houses[i]}")

# Train KNN Regressor
knn_reg = KNNRegressor(k=3, weights='uniform')
knn_reg.fit(X_houses, y_houses)

# Predict new houses
X_new = np.array([
    [1300, 2],  # Similar to $200k-$220k houses
    [1900, 3],  # Similar to $310k-$350k houses
    [2300, 4],  # Similar to $400k-$420k houses
])

predictions = knn_reg.predict(X_new)

print("\nPredictions (K=3, uniform weights):")
print("Size | Beds | Predicted Price")
print("-" * 37)
for i in range(len(X_new)):
    print(f"{X_new[i, 0]:4} | {X_new[i, 1]:.0f}    | ${predictions[i]:.1f}k")

# Compare with distance-weighted
knn_reg_weighted = KNNRegressor(k=3, weights='distance')
knn_reg_weighted.fit(X_houses, y_houses)
predictions_weighted = knn_reg_weighted.predict(X_new)

print("\nPredictions (K=3, distance-weighted):")
print("Size | Beds | Predicted Price")
print("-" * 37)
for i in range(len(X_new)):
    print(f"{X_new[i, 0]:4} | {X_new[i, 1]:.0f}    | ${predictions_weighted[i]:.1f}k")

print("\nDifference:")
print("  Uniform: All 3 neighbors vote equally")
print("  Distance-weighted: Closer neighbors have more influence")


# ============================================================
# EXAMPLE 5: Multi-Class Classification
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 5: Multi-Class Classification (Iris-like)")
print("=" * 60)

# Simplified iris-like dataset
# Features: [Petal Length, Petal Width]
# Classes: 0=Setosa, 1=Versicolor, 2=Virginica

X_iris = np.array([
    [1.4, 0.2], [1.3, 0.2], [1.5, 0.3],  # Setosa (small petals)
    [4.5, 1.3], [4.0, 1.2], [4.7, 1.4],  # Versicolor (medium)
    [6.0, 2.5], [5.8, 2.3], [6.2, 2.6],  # Virginica (large)
])

y_iris = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

flower_names = ['Setosa', 'Versicolor', 'Virginica']

print("\nTraining Data:")
print("Petal Length | Petal Width | Flower")
print("-" * 45)
for i in range(len(X_iris)):
    print(f"{X_iris[i, 0]:12} | {X_iris[i, 1]:11} | {flower_names[y_iris[i]]}")

# Train KNN
knn_iris = KNNClassifier(k=3)
knn_iris.fit(X_iris, y_iris)

# Test samples
X_test_iris = np.array([
    [1.4, 0.25],  # Similar to Setosa
    [4.3, 1.3],   # Similar to Versicolor
    [5.9, 2.4],   # Similar to Virginica
])

predictions = knn_iris.predict(X_test_iris)

print("\nTest Predictions:")
print("Petal Length | Petal Width | Prediction")
print("-" * 48)
for i in range(len(X_test_iris)):
    print(f"{X_test_iris[i, 0]:12} | {X_test_iris[i, 1]:11} | {flower_names[predictions[i]]}")

print(f"\nTraining Accuracy: {knn_iris.score(X_iris, y_iris):.2%}")


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: What We Built")
print("=" * 60)

print("""
1. Distance Functions:
   - euclidean_distance(): √[Σ(x₁-x₂)²]
   - manhattan_distance(): Σ|x₁-x₂|

2. KNNClassifier:
   - fit(): Stores training data (no actual training!)
   - predict(): For each point:
     • Calculate distances to all training points
     • Find K nearest neighbors
     • Return majority vote
   - score(): Calculate accuracy

3. KNNRegressor:
   - Same as classifier but:
     • Returns average of K neighbors (uniform)
     • Or weighted average (distance-weighted)
   - score(): Calculate R² score

4. Key Concepts:
   - Lazy Learning: No training phase, just stores data
   - Distance Matters: Choice of metric affects results
   - K Matters: Small K = noisy, Large K = smooth
   - Weights: Uniform vs distance-weighted

5. Real Examples:
   - Fruit classification (2D)
   - Distance metric comparison
   - Impact of K value
   - House price regression
   - Multi-class flower classification

Limitations of our implementation:
- Slow for large datasets (calculates all distances)
- No optimization (no KD-tree, ball tree)
- Basic feature: Consider sklearn for production!

Next: See library_implementation.py for sklearn version!
""")
