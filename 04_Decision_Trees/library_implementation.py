"""
Decision Tree - Library Implementation (sklearn)

Using sklearn's DecisionTreeClassifier and DecisionTreeRegressor
for production-ready decision tree models!

What we'll cover:
1. Basic classification and regression
2. Hyperparameter tuning
3. Pruning techniques
4. Feature importance
5. Multi-class classification
6. Complete real-world workflow
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import load_iris, load_wine
import joblib

# ============================================================
# EXAMPLE 1: Basic Classification
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Basic Decision Tree Classification")
print("=" * 60)

# Create simple dataset
# Features: [Study Hours, Sleep Hours]
# Target: Pass (1) or Fail (0)

X = np.array([
    [2, 4], [3, 5], [4, 6], [5, 7], [6, 8],
    [7, 8], [1, 3], [2, 5], [8, 7], [3, 4],
    [5, 5], [6, 7], [4, 5], [7, 7], [2, 3]
])

y = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0])

print("\nCreating Decision Tree Classifier...")
print("This uses the CART algorithm with Gini impurity by default")

# Create and train model
tree = DecisionTreeClassifier(
    max_depth=3,           # Limit depth to prevent overfitting
    min_samples_split=2,   # Minimum samples to split a node
    min_samples_leaf=1,    # Minimum samples in a leaf
    random_state=42        # For reproducibility
)

tree.fit(X, y)

print(f"✓ Tree trained!")
print(f"  Tree depth: {tree.get_depth()}")
print(f"  Number of leaves: {tree.get_n_leaves()}")

# Predict
X_test = np.array([[5, 6], [2, 4], [7, 8]])
predictions = tree.predict(X_test)

print("\nPredictions:")
for i, (features, pred) in enumerate(zip(X_test, predictions)):
    result = "Pass" if pred == 1 else "Fail"
    print(f"  Study {features[0]}h, Sleep {features[1]}h → {result}")

# Get probabilities
probabilities = tree.predict_proba(X_test)
print("\nPrediction Probabilities:")
print("Sample | Fail Prob | Pass Prob")
print("-" * 37)
for i, probs in enumerate(probabilities):
    print(f"{i+1:6} | {probs[0]:.3f}     | {probs[1]:.3f}")

print(f"\nTraining Accuracy: {tree.score(X, y):.2%}")


# ============================================================
# EXAMPLE 2: Multi-Class Classification (Iris Dataset)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Multi-Class Classification (Iris Flowers)")
print("=" * 60)

# Load famous Iris dataset
# 3 classes: Setosa, Versicolor, Virginica
# 4 features: Sepal length, Sepal width, Petal length, Petal width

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

print(f"\nSplit: {len(X_train)} train, {len(X_test)} test")

# Train decision tree
tree_iris = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

tree_iris.fit(X_train, y_train)

# Evaluate
y_pred = tree_iris.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nResults:")
print(f"  Test Accuracy: {accuracy:.2%}")
print(f"  Tree Depth: {tree_iris.get_depth()}")
print(f"  Number of Leaves: {tree_iris.get_n_leaves()}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)


# ============================================================
# EXAMPLE 3: Feature Importance
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Feature Importance Analysis")
print("=" * 60)

# Feature importance tells us which features matter most!
feature_importance = tree_iris.feature_importances_

print("\nFeature Importance (0 to 1):")
print("Feature             | Importance | Bar")
print("-" * 50)
for name, importance in zip(iris.feature_names, feature_importance):
    bar = "█" * int(importance * 50)
    print(f"{name:19} | {importance:.3f}      | {bar}")

print("\nInterpretation:")
most_important = iris.feature_names[np.argmax(feature_importance)]
print(f"  Most important: {most_important}")
print(f"  This feature provides most information for splitting!")


# ============================================================
# EXAMPLE 4: Hyperparameter Tuning with GridSearchCV
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 4: Finding Best Hyperparameters")
print("=" * 60)

# Define parameter grid to search
param_grid = {
    'max_depth': [2, 3, 4, 5, 6, 7, 8],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 5, 10],
    'criterion': ['gini', 'entropy']
}

print("Searching for best parameters...")
print(f"Testing {len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf']) * len(param_grid['criterion'])} combinations")

# Grid search with cross-validation
grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,              # 5-fold cross-validation
    scoring='accuracy',
    n_jobs=-1          # Use all CPU cores
)

grid_search.fit(X_train, y_train)

print("\n✓ Search complete!")
print(f"\nBest Parameters:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.2%}")

# Test best model
best_tree = grid_search.best_estimator_
test_accuracy = best_tree.score(X_test, y_test)
print(f"Test Accuracy: {test_accuracy:.2%}")


# ============================================================
# EXAMPLE 5: Regression Tree (Predicting Numbers)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 5: Decision Tree for Regression")
print("=" * 60)

# Create house price dataset
# Features: [Size (sqft), Bedrooms, Age]
# Target: Price (thousands)

X_house = np.array([
    [1000, 2, 10],  # 1000 sqft, 2 bed, 10 years old
    [1500, 3, 5],
    [2000, 3, 8],
    [2500, 4, 3],
    [1200, 2, 15],
    [1800, 3, 7],
    [2200, 4, 2],
    [1100, 2, 12],
    [1700, 3, 6],
    [2400, 4, 4],
])

y_house = np.array([200, 280, 350, 420, 220, 310, 400, 210, 300, 410])

print("\nTraining Data (House Prices):")
print("Size | Beds | Age | Price ($k)")
print("-" * 37)
for i in range(len(X_house)):
    print(f"{X_house[i, 0]:4} | {X_house[i, 1]:.0f}    | {X_house[i, 2]:3.0f} | {y_house[i]}")

# Train regression tree
tree_reg = DecisionTreeRegressor(
    max_depth=3,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

tree_reg.fit(X_house, y_house)

print(f"\n✓ Regression tree trained!")
print(f"  Tree depth: {tree_reg.get_depth()}")

# Predict house prices
X_new_houses = np.array([
    [1300, 2, 9],   # 1300 sqft, 2 bed, 9 years
    [1900, 3, 5],   # 1900 sqft, 3 bed, 5 years
    [2300, 4, 3],   # 2300 sqft, 4 bed, 3 years
])

predictions_reg = tree_reg.predict(X_new_houses)

print("\nPrice Predictions:")
print("Size | Beds | Age | Predicted Price")
print("-" * 45)
for i, (features, price) in enumerate(zip(X_new_houses, predictions_reg)):
    print(f"{features[0]:4} | {features[1]:.0f}    | {features[2]:3.0f} | ${price:.1f}k")

# Calculate R² score
train_score = tree_reg.score(X_house, y_house)
print(f"\nTraining R² Score: {train_score:.3f}")
print("(1.0 = perfect predictions, 0.0 = random guessing)")


# ============================================================
# EXAMPLE 6: Cross-Validation (Proper Evaluation)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 6: Cross-Validation for Robust Evaluation")
print("=" * 60)

print("\nWhy Cross-Validation?")
print("  - Single train/test split might be lucky/unlucky")
print("  - CV splits data multiple ways and averages results")
print("  - More reliable estimate of model performance")

# Load wine dataset
wine = load_wine()
X_wine = wine.data
y_wine = wine.target

print(f"\nDataset: Wine Classification")
print(f"  Samples: {len(X_wine)}")
print(f"  Features: {X_wine.shape[1]}")
print(f"  Classes: {len(np.unique(y_wine))}")

# Try different max_depths
depths = [2, 3, 4, 5, 6, 7, 8, 10]

print("\nTesting different tree depths with 5-fold CV:")
print("Max Depth | CV Accuracy | Std Dev")
print("-" * 42)

best_depth = None
best_score = 0

for depth in depths:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    
    # 5-fold cross-validation
    scores = cross_val_score(tree, X_wine, y_wine, cv=5, scoring='accuracy')
    mean_score = scores.mean()
    std_score = scores.std()
    
    print(f"{depth:9} | {mean_score:.3f}       | {std_score:.3f}")
    
    if mean_score > best_score:
        best_score = mean_score
        best_depth = depth

print(f"\nBest Depth: {best_depth} (CV Accuracy: {best_score:.3f})")


# ============================================================
# EXAMPLE 7: Comparing Gini vs Entropy
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 7: Gini Impurity vs Entropy")
print("=" * 60)

print("\nTwo split criteria:")
print("  1. Gini Impurity: Gini = 1 - Σ(pᵢ²)")
print("  2. Entropy: H = -Σ(pᵢ × log₂(pᵢ))")

# Train two trees with different criteria
tree_gini = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
tree_entropy = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=42)

tree_gini.fit(X_train, y_train)
tree_entropy.fit(X_train, y_train)

accuracy_gini = tree_gini.score(X_test, y_test)
accuracy_entropy = tree_entropy.score(X_test, y_test)

print("\nResults on Iris dataset:")
print(f"  Gini Impurity:  {accuracy_gini:.2%} accuracy")
print(f"  Entropy:        {accuracy_entropy:.2%} accuracy")

print("\nConclusion:")
print("  Usually very similar results!")
print("  Gini is slightly faster to compute")
print("  Default: Use Gini")


# ============================================================
# EXAMPLE 8: Preventing Overfitting
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 8: Preventing Overfitting with Pruning")
print("=" * 60)

# Train trees with different complexities
configs = [
    ("No Constraints", {'max_depth': None}),
    ("Max Depth 3", {'max_depth': 3}),
    ("Min Split 20", {'max_depth': None, 'min_samples_split': 20}),
    ("Min Leaf 10", {'max_depth': None, 'min_samples_leaf': 10}),
    ("Combined", {'max_depth': 5, 'min_samples_split': 10, 'min_samples_leaf': 5}),
]

print("\nComparing different pruning strategies:")
print("Strategy           | Train Acc | Test Acc | Depth | Leaves")
print("-" * 65)

for name, params in configs:
    tree = DecisionTreeClassifier(**params, random_state=42)
    tree.fit(X_train, y_train)
    
    train_acc = tree.score(X_train, y_train)
    test_acc = tree.score(X_test, y_test)
    depth = tree.get_depth()
    leaves = tree.get_n_leaves()
    
    print(f"{name:18} | {train_acc:.3f}     | {test_acc:.3f}    | {depth:5} | {leaves}")

print("\nKey Insights:")
print("  - No constraints → High train accuracy, lower test accuracy (overfitting!)")
print("  - Constraints → Lower train accuracy, better test accuracy (better!)")
print("  - Choose constraints that balance train/test performance")


# ============================================================
# EXAMPLE 9: Model Persistence (Save/Load)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 9: Saving and Loading Models")
print("=" * 60)

# Train a model
final_tree = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

final_tree.fit(X_train, y_train)

# Save model
model_path = 'decision_tree_model.pkl'
joblib.dump(final_tree, model_path)
print(f"\n✓ Model saved to: {model_path}")

# Load model
loaded_tree = joblib.load(model_path)
print(f"✓ Model loaded!")

# Verify it works
test_sample = X_test[0:1]
original_pred = final_tree.predict(test_sample)
loaded_pred = loaded_tree.predict(test_sample)

print(f"\nVerification:")
print(f"  Original prediction: {original_pred[0]}")
print(f"  Loaded prediction:   {loaded_pred[0]}")
print(f"  Match: {'✓' if original_pred == loaded_pred else '✗'}")


# ============================================================
# EXAMPLE 10: Complete Workflow (Medical Diagnosis)
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 10: Complete Workflow - Heart Disease Prediction")
print("=" * 60)

# Simulated medical data
# Features: [Age, Blood Pressure, Cholesterol, Heart Rate]
# Target: Disease (1) or Healthy (0)

np.random.seed(42)
n_samples = 200

# Create realistic medical data
age = np.random.randint(30, 80, n_samples)
bp = np.random.randint(90, 180, n_samples)
cholesterol = np.random.randint(150, 300, n_samples)
heart_rate = np.random.randint(60, 120, n_samples)

# Target: Disease more likely with high BP, high cholesterol, older age
disease_prob = (age > 55) & ((bp > 140) | (cholesterol > 240))
y_disease = disease_prob.astype(int)
# Add some noise
noise_idx = np.random.choice(n_samples, size=n_samples // 10, replace=False)
y_disease[noise_idx] = 1 - y_disease[noise_idx]

X_medical = np.column_stack([age, bp, cholesterol, heart_rate])

print("Step 1: Data Overview")
print(f"  Total patients: {n_samples}")
print(f"  Features: Age, Blood Pressure, Cholesterol, Heart Rate")
print(f"  Disease cases: {np.sum(y_disease)} ({100*np.sum(y_disease)/n_samples:.1f}%)")
print(f"  Healthy cases: {n_samples - np.sum(y_disease)} ({100*(n_samples-np.sum(y_disease))/n_samples:.1f}%)")

print("\nStep 2: Split Data (70% train, 30% test)")
X_train_med, X_test_med, y_train_med, y_test_med = train_test_split(
    X_medical, y_disease, test_size=0.3, random_state=42, stratify=y_disease
)
print(f"  Train: {len(X_train_med)} samples")
print(f"  Test: {len(X_test_med)} samples")

print("\nStep 3: Find Best Hyperparameters")
param_grid_med = {
    'max_depth': [3, 4, 5, 6],
    'min_samples_split': [10, 20, 30],
    'min_samples_leaf': [5, 10, 15]
}

grid_search_med = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid_med,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search_med.fit(X_train_med, y_train_med)
best_model = grid_search_med.best_estimator_

print(f"  Best max_depth: {grid_search_med.best_params_['max_depth']}")
print(f"  Best min_samples_split: {grid_search_med.best_params_['min_samples_split']}")
print(f"  Best min_samples_leaf: {grid_search_med.best_params_['min_samples_leaf']}")

print("\nStep 4: Evaluate Model")
y_pred_med = best_model.predict(X_test_med)
accuracy_med = accuracy_score(y_test_med, y_pred_med)

print(f"  Test Accuracy: {accuracy_med:.2%}")
print("\n  Classification Report:")
print(classification_report(y_test_med, y_pred_med, target_names=['Healthy', 'Disease']))

print("  Confusion Matrix:")
cm_med = confusion_matrix(y_test_med, y_pred_med)
print(f"    True Negatives:  {cm_med[0, 0]} (Correctly predicted healthy)")
print(f"    False Positives: {cm_med[0, 1]} (Healthy predicted as disease)")
print(f"    False Negatives: {cm_med[1, 0]} (Disease predicted as healthy)")
print(f"    True Positives:  {cm_med[1, 1]} (Correctly predicted disease)")

print("\nStep 5: Feature Importance")
feature_names_med = ['Age', 'Blood Pressure', 'Cholesterol', 'Heart Rate']
importance_med = best_model.feature_importances_

print("  Feature          | Importance")
print("  " + "-" * 35)
for name, imp in zip(feature_names_med, importance_med):
    bar = "█" * int(imp * 30)
    print(f"  {name:16} | {imp:.3f} {bar}")

print("\nStep 6: Make Predictions for New Patients")
new_patients = np.array([
    [45, 120, 180, 75],   # Young, normal values
    [65, 160, 260, 95],   # Older, high risk
    [55, 135, 210, 80],   # Medium risk
])

predictions_med = best_model.predict(new_patients)
probabilities_med = best_model.predict_proba(new_patients)

print("  Patient | Age | BP  | Chol | HR  | Prediction | Confidence")
print("  " + "-" * 70)
for i, (patient, pred, prob) in enumerate(zip(new_patients, predictions_med, probabilities_med)):
    result = "Disease" if pred == 1 else "Healthy"
    confidence = prob[pred] * 100
    print(f"  {i+1:7} | {patient[0]:3} | {patient[1]:3} | {patient[2]:4} | {patient[3]:3} | {result:10} | {confidence:.1f}%")

print("\nStep 7: Save Model for Production")
final_model_path = 'heart_disease_tree.pkl'
joblib.dump(best_model, final_model_path)
print(f"  ✓ Model saved to: {final_model_path}")


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: sklearn Decision Trees")
print("=" * 60)

print("""
Key Classes:
  - DecisionTreeClassifier: For categories
  - DecisionTreeRegressor: For numbers

Important Parameters:
  - max_depth: Limit tree depth (prevents overfitting)
  - min_samples_split: Min samples to split node
  - min_samples_leaf: Min samples in leaf
  - criterion: 'gini' or 'entropy' (classification)
  
Methods:
  - fit(X, y): Train the tree
  - predict(X): Make predictions
  - predict_proba(X): Get probabilities
  - score(X, y): Calculate accuracy
  - get_depth(): Get tree depth
  - get_n_leaves(): Get number of leaves
  
Attributes:
  - feature_importances_: Feature importance scores
  - tree_: The underlying tree structure

Best Practices:
  1. Use cross-validation for evaluation
  2. Tune hyperparameters with GridSearchCV
  3. Check feature importance
  4. Prevent overfitting with max_depth
  5. Balance train/test accuracy
  6. Save models with joblib

Next: See xai_explanation.py for tree visualization!
""")
