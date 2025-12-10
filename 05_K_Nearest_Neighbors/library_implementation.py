"""
K-Nearest Neighbors (KNN) - Library Implementation (sklearn)

Using sklearn's KNeighborsClassifier and KNeighborsRegressor
for production-ready KNN models!

What we'll cover:
1. Basic classification and regression
2. Feature scaling (CRITICAL for KNN!)
3. Hyperparameter tuning (K, weights, metric)
4. Algorithm optimization (brute, kd_tree, ball_tree)
5. Distance metrics comparison
6. Complete real-world workflows
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import load_iris, load_wine, load_diabetes
import joblib

# ============================================================
# EXAMPLE 1: Basic KNN Classification
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Basic KNN Classification")
print("=" * 60)

# Simple fruit dataset
# Features: [Weight, Sweetness]
X = np.array([
    [150, 7], [160, 8], [170, 7], [180, 9],
    [190, 9], [200, 10], [155, 7], [185, 9]
])
y = np.array([0, 0, 0, 1, 1, 1, 0, 1])  # 0=Apple, 1=Orange

print("\nCreating KNN Classifier with K=3...")

# Create KNN classifier
knn = KNeighborsClassifier(
    n_neighbors=3,      # K=3 neighbors
    weights='uniform',  # All neighbors vote equally
    metric='euclidean'  # Distance metric
)

# Fit the model
knn.fit(X, y)
print("✓ Model trained!")

# Predict
X_test = np.array([[165, 7], [195, 10]])
predictions = knn.predict(X_test)
probabilities = knn.predict_proba(X_test)

print("\nPredictions:")
print("Sample | Weight | Sweetness | Prediction | Confidence")
print("-" * 58)
for i, (sample, pred, prob) in enumerate(zip(X_test, predictions, probabilities)):
    fruit = "Apple" if pred == 0 else "Orange"
    confidence = prob[pred] * 100
    print(f"{i+1:6} | {sample[0]:6} | {sample[1]:9} | {fruit:10} | {confidence:.1f}%")

print(f"\nTraining Accuracy: {knn.score(X, y):.2%}")


# ============================================================
# EXAMPLE 2: Feature Scaling (CRITICAL!)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Why Feature Scaling is CRITICAL for KNN")
print("=" * 60)

# Dataset with different scales
# Feature 1: Age (20-80)
# Feature 2: Income ($20k-$200k)

X_unscaled = np.array([
    [30, 50000],   # Class 0
    [32, 52000],   # Class 0
    [60, 100000],  # Class 1
    [62, 102000],  # Class 1
    [35, 55000],   # Class 0
    [58, 98000],   # Class 1
])

y_class = np.array([0, 0, 1, 1, 0, 1])

print("\nDataset (Unscaled):")
print("Age | Income  | Class")
print("-" * 27)
for i in range(len(X_unscaled)):
    print(f"{X_unscaled[i, 0]:3} | ${X_unscaled[i, 1]:6} | {y_class[i]}")

# Train WITHOUT scaling
knn_unscaled = KNeighborsClassifier(n_neighbors=3)
knn_unscaled.fit(X_unscaled, y_class)

# Test point
X_test_scale = np.array([[35, 100000]])
pred_unscaled = knn_unscaled.predict(X_test_scale)[0]

print(f"\nTest: Age=35, Income=$100k")
print(f"Without scaling: Class {pred_unscaled}")

# Train WITH scaling (StandardScaler)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_unscaled)

print("\nDataset (Scaled):")
print("Age (scaled) | Income (scaled) | Class")
print("-" * 42)
for i in range(len(X_scaled)):
    print(f"{X_scaled[i, 0]:12.2f} | {X_scaled[i, 1]:15.2f} | {y_class[i]}")

knn_scaled = KNeighborsClassifier(n_neighbors=3)
knn_scaled.fit(X_scaled, y_class)

X_test_scaled = scaler.transform(X_test_scale)
pred_scaled = knn_scaled.predict(X_test_scaled)[0]

print(f"\nWith scaling: Class {pred_scaled}")

print("\n⚠️  Key Lesson:")
print("  Income ($1000s) dominated distance calculation!")
print("  Scaling makes features contribute equally")
print("  ALWAYS scale features for KNN!")


# ============================================================
# EXAMPLE 3: Iris Dataset with Cross-Validation
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Multi-Class Classification (Iris)")
print("=" * 60)

# Load Iris dataset
iris = load_iris()
X_iris = iris.data
y_iris = iris.target

print(f"\nDataset Info:")
print(f"  Samples: {len(X_iris)}")
print(f"  Features: {iris.feature_names}")
print(f"  Classes: {iris.target_names}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42
)

# Scale features (IMPORTANT!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nSplit: {len(X_train)} train, {len(X_test)} test")
print("✓ Features scaled with StandardScaler")

# Train KNN
knn_iris = KNeighborsClassifier(n_neighbors=5)
knn_iris.fit(X_train_scaled, y_train)

# Evaluate
y_pred = knn_iris.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nResults:")
print(f"  Test Accuracy: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)


# ============================================================
# EXAMPLE 4: Finding Best K with Cross-Validation
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 4: Finding Optimal K Value")
print("=" * 60)

print("\nTesting K values from 1 to 20 with 5-fold CV...")

k_values = range(1, 21)
cv_scores = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring='accuracy')
    cv_scores.append(scores.mean())

# Find best K
best_k = k_values[np.argmax(cv_scores)]
best_score = max(cv_scores)

print("\nTop 5 K values:")
print("K  | CV Accuracy | Bar")
print("-" * 42)
sorted_indices = np.argsort(cv_scores)[::-1][:5]
for idx in sorted_indices:
    k = k_values[idx]
    score = cv_scores[idx]
    bar = "█" * int(score * 50)
    print(f"{k:2} | {score:.3f}       | {bar}")

print(f"\n✓ Best K: {best_k} (CV Accuracy: {best_score:.3f})")

# Train final model with best K
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_scaled, y_train)
test_accuracy = knn_best.score(X_test_scaled, y_test)
print(f"  Test Accuracy: {test_accuracy:.2%}")


# ============================================================
# EXAMPLE 5: Uniform vs Distance-Weighted
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 5: Uniform vs Distance-Weighted Voting")
print("=" * 60)

print("\nComparing weight strategies:")

# Uniform weights (all neighbors vote equally)
knn_uniform = KNeighborsClassifier(n_neighbors=5, weights='uniform')
knn_uniform.fit(X_train_scaled, y_train)
accuracy_uniform = knn_uniform.score(X_test_scaled, y_test)

# Distance weights (closer neighbors have more influence)
knn_distance = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn_distance.fit(X_train_scaled, y_train)
accuracy_distance = knn_distance.score(X_test_scaled, y_test)

print("\nResults (K=5):")
print(f"  Uniform weights:   {accuracy_uniform:.2%}")
print(f"  Distance weights:  {accuracy_distance:.2%}")

print("\nInterpretation:")
print("  Uniform: All 5 neighbors vote equally (simple)")
print("  Distance: Closer neighbors have more influence (better for noisy data)")


# ============================================================
# EXAMPLE 6: KNN Regression
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 6: KNN for Regression (Diabetes Dataset)")
print("=" * 60)

# Load diabetes dataset (predicting disease progression)
diabetes = load_diabetes()
X_diabetes = diabetes.data[:100]  # Use subset for speed
y_diabetes = diabetes.target[:100]

print(f"\nDataset Info:")
print(f"  Samples: {len(X_diabetes)}")
print(f"  Features: {X_diabetes.shape[1]}")
print(f"  Target: Disease progression (numeric)")

# Split and scale
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_diabetes, y_diabetes, test_size=0.3, random_state=42
)

scaler_d = StandardScaler()
X_train_d_scaled = scaler_d.fit_transform(X_train_d)
X_test_d_scaled = scaler_d.transform(X_test_d)

# Train KNN Regressor
knn_reg = KNeighborsRegressor(
    n_neighbors=5,
    weights='distance',  # Distance-weighted for regression
    metric='euclidean'
)

knn_reg.fit(X_train_d_scaled, y_train_d)

# Predict
y_pred_d = knn_reg.predict(X_test_d_scaled)

# Evaluate
mse = mean_squared_error(y_test_d, y_pred_d)
mae = mean_absolute_error(y_test_d, y_pred_d)
r2 = r2_score(y_test_d, y_pred_d)

print(f"\nResults:")
print(f"  R² Score: {r2:.3f}")
print(f"  Mean Absolute Error: {mae:.2f}")
print(f"  Mean Squared Error: {mse:.2f}")

print("\nSample Predictions:")
print("True | Predicted | Error")
print("-" * 32)
for i in range(5):
    error = abs(y_test_d[i] - y_pred_d[i])
    print(f"{y_test_d[i]:4.0f} | {y_pred_d[i]:9.1f} | {error:.1f}")


# ============================================================
# EXAMPLE 7: Distance Metrics Comparison
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 7: Comparing Distance Metrics")
print("=" * 60)

metrics = ['euclidean', 'manhattan', 'minkowski']

print("\nTesting different distance metrics on Iris dataset:")
print("Metric      | Test Accuracy")
print("-" * 35)

for metric in metrics:
    if metric == 'minkowski':
        # Minkowski with p=2 is same as Euclidean
        knn_metric = KNeighborsClassifier(n_neighbors=5, metric=metric, p=3)
    else:
        knn_metric = KNeighborsClassifier(n_neighbors=5, metric=metric)
    
    knn_metric.fit(X_train_scaled, y_train)
    accuracy = knn_metric.score(X_test_scaled, y_test)
    
    bar = "█" * int(accuracy * 50)
    print(f"{metric:11} | {accuracy:.3f} {bar}")

print("\nConclusion:")
print("  Results usually similar across metrics")
print("  Euclidean: Default, works well generally")
print("  Manhattan: Good for high-dimensional data")
print("  Minkowski: Generalization (p=1→Manhattan, p=2→Euclidean)")


# ============================================================
# EXAMPLE 8: Algorithm Optimization (brute, kd_tree, ball_tree)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 8: Algorithm Optimization")
print("=" * 60)

print("\nThree algorithms for finding nearest neighbors:")
print("  1. brute: Calculate all distances (slow, accurate)")
print("  2. kd_tree: Fast for low dimensions (<20 features)")
print("  3. ball_tree: Fast for high dimensions")

algorithms = ['brute', 'kd_tree', 'ball_tree']

print("\nComparing on Iris dataset (4 features - LOW dimensional):")
print("Algorithm | Accuracy | Best For")
print("-" * 55)

for algo in algorithms:
    knn_algo = KNeighborsClassifier(n_neighbors=5, algorithm=algo)
    knn_algo.fit(X_train_scaled, y_train)
    accuracy = knn_algo.score(X_test_scaled, y_test)
    
    if algo == 'brute':
        best_for = "Small datasets, guaranteed exact"
    elif algo == 'kd_tree':
        best_for = "Low dimensions (<20 features)"
    else:
        best_for = "High dimensions (20+ features)"
    
    print(f"{algo:9} | {accuracy:.3f}    | {best_for}")

print("\nRecommendation:")
print("  Use 'auto' (default) - sklearn picks the best one!")


# ============================================================
# EXAMPLE 9: Complete Hyperparameter Tuning
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 9: Complete Hyperparameter Tuning with GridSearchCV")
print("=" * 60)

# Define parameter grid
param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 15],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan'],
    'algorithm': ['auto', 'ball_tree', 'kd_tree']
}

print(f"\nTesting combinations:")
total_combinations = (len(param_grid['n_neighbors']) * 
                     len(param_grid['weights']) * 
                     len(param_grid['metric']) * 
                     len(param_grid['algorithm']))
print(f"  {total_combinations} parameter combinations")
print(f"  5-fold cross-validation")

# Grid search
grid_search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1  # Use all CPU cores
)

grid_search.fit(X_train_scaled, y_train)

print("\n✓ Grid search complete!")
print(f"\nBest Parameters:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

print(f"\nBest CV Score: {grid_search.best_score_:.3f}")

# Test best model
best_knn = grid_search.best_estimator_
test_accuracy = best_knn.score(X_test_scaled, y_test)
print(f"Test Accuracy: {test_accuracy:.2%}")


# ============================================================
# EXAMPLE 10: Real-World Workflow (Wine Classification)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 10: Complete Workflow - Wine Quality Classification")
print("=" * 60)

# Load wine dataset
wine = load_wine()
X_wine = wine.data
y_wine = wine.target

print("Step 1: Load and Explore Data")
print(f"  Samples: {len(X_wine)}")
print(f"  Features: {X_wine.shape[1]} ({wine.feature_names[0]}, {wine.feature_names[1]}, ...)")
print(f"  Classes: {len(np.unique(y_wine))} ({wine.target_names[0]}, {wine.target_names[1]}, {wine.target_names[2]})")

print("\nStep 2: Split Data (70% train, 30% test)")
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X_wine, y_wine, test_size=0.3, random_state=42, stratify=y_wine
)
print(f"  Train: {len(X_train_w)} samples")
print(f"  Test: {len(X_test_w)} samples")

print("\nStep 3: Feature Scaling (StandardScaler)")
scaler_w = StandardScaler()
X_train_w_scaled = scaler_w.fit_transform(X_train_w)
X_test_w_scaled = scaler_w.transform(X_test_w)
print("  ✓ Features scaled to mean=0, std=1")

print("\nStep 4: Find Best K with Cross-Validation")
k_range = range(1, 21)
cv_scores_w = []

for k in k_range:
    knn_w = KNeighborsClassifier(n_neighbors=k, weights='distance')
    scores = cross_val_score(knn_w, X_train_w_scaled, y_train_w, cv=5)
    cv_scores_w.append(scores.mean())

best_k_w = k_range[np.argmax(cv_scores_w)]
print(f"  Best K: {best_k_w} (CV Score: {max(cv_scores_w):.3f})")

print("\nStep 5: Train Final Model")
knn_final = KNeighborsClassifier(
    n_neighbors=best_k_w,
    weights='distance',
    metric='euclidean',
    algorithm='auto'
)
knn_final.fit(X_train_w_scaled, y_train_w)
print("  ✓ Model trained with best parameters")

print("\nStep 6: Evaluate on Test Set")
y_pred_w = knn_final.predict(X_test_w_scaled)
accuracy_w = accuracy_score(y_test_w, y_pred_w)

print(f"  Test Accuracy: {accuracy_w:.2%}")
print("\n  Classification Report:")
print(classification_report(y_test_w, y_pred_w, target_names=wine.target_names))

print("  Confusion Matrix:")
cm_w = confusion_matrix(y_test_w, y_pred_w)
print(cm_w)

print("\nStep 7: Make Predictions for New Wines")
# Create 3 new wine samples (using feature means for each class)
new_wines = np.array([
    X_wine[y_wine == 0].mean(axis=0),  # Average class_0 wine
    X_wine[y_wine == 1].mean(axis=0),  # Average class_1 wine
    X_wine[y_wine == 2].mean(axis=0),  # Average class_2 wine
])

new_wines_scaled = scaler_w.transform(new_wines)
predictions_w = knn_final.predict(new_wines_scaled)
probabilities_w = knn_final.predict_proba(new_wines_scaled)

print("  Wine | Prediction | Confidence")
print("  " + "-" * 40)
for i, (pred, prob) in enumerate(zip(predictions_w, probabilities_w)):
    wine_class = wine.target_names[pred]
    confidence = prob[pred] * 100
    print(f"  {i+1:4} | {wine_class:10} | {confidence:.1f}%")

print("\nStep 8: Save Model for Production")
model_path = 'knn_wine_classifier.pkl'
scaler_path = 'knn_wine_scaler.pkl'

joblib.dump(knn_final, model_path)
joblib.dump(scaler_w, scaler_path)
print(f"  ✓ Model saved to: {model_path}")
print(f"  ✓ Scaler saved to: {scaler_path}")

print("\nStep 9: Load and Verify")
loaded_knn = joblib.load(model_path)
loaded_scaler = joblib.load(scaler_path)

test_sample = X_test_w[0:1]
test_sample_scaled = loaded_scaler.transform(test_sample)
original_pred = knn_final.predict(test_sample_scaled)[0]
loaded_pred = loaded_knn.predict(test_sample_scaled)[0]

print(f"  Original prediction: {wine.target_names[original_pred]}")
print(f"  Loaded prediction:   {wine.target_names[loaded_pred]}")
print(f"  Match: {'✓' if original_pred == loaded_pred else '✗'}")


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: sklearn KNN")
print("=" * 60)

print("""
Key Classes:
  - KNeighborsClassifier: For classification
  - KNeighborsRegressor: For regression

Critical Parameters:
  - n_neighbors: K value (try 3, 5, 7, etc.)
  - weights: 'uniform' or 'distance'
  - metric: 'euclidean', 'manhattan', etc.
  - algorithm: 'auto', 'brute', 'kd_tree', 'ball_tree'

Methods:
  - fit(X, y): "Train" (stores data)
  - predict(X): Make predictions
  - predict_proba(X): Get probabilities (classifier)
  - score(X, y): Calculate accuracy/R²
  - kneighbors(X): Get K nearest neighbors

CRITICAL Steps:
  1. ⚠️  ALWAYS scale features (StandardScaler or MinMaxScaler)
  2. Use cross-validation to find best K
  3. Consider distance-weighted voting
  4. Save both model AND scaler
  5. Test on scaled data

Best Practices:
  ✓ Scale features before training
  ✓ Use cross-validation to tune K
  ✓ Try K = √n as starting point
  ✓ Use odd K for binary classification
  ✓ Consider 'distance' weights for better results
  ✓ Use 'auto' algorithm (sklearn picks best)
  ✓ KNN works best with <10,000 samples

When to Use KNN:
  ✓ Small to medium datasets
  ✓ Low dimensions (<20 features)
  ✓ Non-linear decision boundaries
  ✓ When you need probability estimates
  
When NOT to Use:
  ✗ Large datasets (>100k samples)
  ✗ High dimensions (>50 features)
  ✗ Need fast real-time predictions
  ✗ Need interpretable model

Next: See xai_explanation.py for KNN visualization!
""")
