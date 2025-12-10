"""
K-Nearest Neighbors (KNN) - XAI (Explainable AI) Implementation

Making KNN transparent and interpretable!

What we'll cover:
1. Visualizing nearest neighbors for predictions
2. Distance analysis and contribution
3. Feature importance through permutation
4. Decision boundary visualization
5. What-if analysis with neighbor changes
"""

import numpy as np
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
import shap

# ============================================================
# SETUP: Train a Model to Explain
# ============================================================

print("=" * 60)
print("XAI for K-Nearest Neighbors")
print("=" * 60)

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
class_names = iris.target_names

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train KNN
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn.fit(X_train_scaled, y_train)

print(f"\nModel trained on Iris dataset")
print(f"  K = {knn.n_neighbors}")
print(f"  Accuracy: {knn.score(X_test_scaled, y_test):.2%}")


# ============================================================
# TECHNIQUE 1: Finding and Explaining Nearest Neighbors
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 1: Nearest Neighbors Analysis")
print("=" * 60)

print("\nWhy This Matters:")
print("  KNN's prediction comes directly from its neighbors")
print("  Show the exact neighbors used for each prediction!")

# Pick a test sample
sample_idx = 0
sample = X_test_scaled[sample_idx:sample_idx+1]
sample_unscaled = X_test[sample_idx]
true_label = y_test[sample_idx]

print(f"\nSample #{sample_idx} (Test Data):")
print("-" * 60)
for feature, value in zip(feature_names, sample_unscaled):
    print(f"  {feature:25}: {value:.2f}")

# Get prediction
prediction = knn.predict(sample)[0]
probabilities = knn.predict_proba(sample)[0]

print(f"\nPrediction: {class_names[prediction]}")
print(f"True Label: {class_names[true_label]}")
print(f"Confidence: {probabilities[prediction]:.1%}")

print("\nClass Probabilities:")
for i, (name, prob) in enumerate(zip(class_names, probabilities)):
    bar = "█" * int(prob * 40)
    print(f"  {name:15}: {prob:.3f} {bar}")

# Find K nearest neighbors
distances, indices = knn.kneighbors(sample, n_neighbors=5)

print(f"\nThe 5 Nearest Neighbors:")
print("-" * 80)
print("Rank | Distance | Class       | Features")
print("-" * 80)

for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
    neighbor = X_train[idx]
    neighbor_class = class_names[y_train[idx]]
    
    # Show first 2 features for brevity
    features_str = f"[{neighbor[0]:.1f}, {neighbor[1]:.1f}, ...]"
    
    print(f"{rank:4} | {dist:8.3f} | {neighbor_class:11} | {features_str}")

# Count votes
neighbor_classes = y_train[indices[0]]
votes = {name: 0 for name in class_names}
for cls in neighbor_classes:
    votes[class_names[cls]] += 1

print("\nVoting Breakdown:")
for name, count in votes.items():
    print(f"  {name:15}: {count} votes")

print(f"\nWinner: {class_names[prediction]} (Majority vote)")


# ============================================================
# TECHNIQUE 2: Distance-Based Contribution Analysis
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 2: Distance-Based Contribution")
print("=" * 60)

print("\nWhy This Matters:")
print("  With distance weighting, closer neighbors contribute more")
print("  Let's quantify each neighbor's influence!")

# Using distance-weighted KNN
sample = X_test_scaled[0:1]
distances, indices = knn.kneighbors(sample, n_neighbors=5)

# Calculate weights (1/distance)
# Add small epsilon to avoid division by zero
weights = 1 / (distances[0] + 1e-10)
total_weight = np.sum(weights)
normalized_weights = weights / total_weight

print("\nNeighbor Contributions (Distance-Weighted):")
print("-" * 70)
print("Neighbor | Distance | Weight  | Normalized | Contribution | Class")
print("-" * 70)

for i, (dist, idx, weight, norm_weight) in enumerate(
    zip(distances[0], indices[0], weights, normalized_weights), 1
):
    neighbor_class = class_names[y_train[idx]]
    contrib_bar = "█" * int(norm_weight * 40)
    print(f"{i:8} | {dist:8.3f} | {weight:7.3f} | {norm_weight:10.3f} | {contrib_bar:12} | {neighbor_class}")

print("\nInterpretation:")
print(f"  Closest neighbor has {normalized_weights[0]:.1%} influence")
print(f"  Farthest neighbor has {normalized_weights[-1]:.1%} influence")
print("  Closer neighbors matter MORE in distance-weighted KNN")


# ============================================================
# TECHNIQUE 3: Feature-Wise Distance Contribution
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 3: Feature-Wise Distance Analysis")
print("=" * 60)

print("\nWhy This Matters:")
print("  See which features make this sample different from neighbors")
print("  Helps understand what drives the prediction")

# Pick a sample and its nearest neighbor
sample = X_test_scaled[0]
sample_unscaled = X_test[0]

distances, indices = knn.kneighbors(sample.reshape(1, -1), n_neighbors=1)
nearest_idx = indices[0][0]
nearest_neighbor = X_train[nearest_idx]
nearest_neighbor_scaled = X_train_scaled[nearest_idx]

print(f"\nComparing sample to its NEAREST neighbor:")
print("-" * 80)
print("Feature                   | Sample | Neighbor | Diff (scaled) | Contribution")
print("-" * 80)

# Calculate feature-wise squared differences (for Euclidean distance)
squared_diffs = (sample - nearest_neighbor_scaled) ** 2
total_squared_dist = np.sum(squared_diffs)

for i, feature in enumerate(feature_names):
    sample_val = sample_unscaled[i]
    neighbor_val = nearest_neighbor[i]
    diff_scaled = sample - nearest_neighbor_scaled
    contribution = squared_diffs[i] / total_squared_dist * 100
    
    bar = "█" * int(contribution / 5)
    print(f"{feature:25} | {sample_val:6.2f} | {neighbor_val:8.2f} | {diff_scaled[i]:13.3f} | {contribution:5.1f}% {bar}")

print(f"\nTotal Euclidean Distance: {np.sqrt(total_squared_dist):.3f}")

most_different = feature_names[np.argmax(squared_diffs)]
print(f"\nMost Different Feature: {most_different}")
print(f"  This feature contributes most to the distance!")


# ============================================================
# TECHNIQUE 4: Feature Importance via Permutation
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 4: Feature Importance (Permutation)")
print("=" * 60)

print("\nWhat is Permutation Importance?")
print("  Shuffle each feature and see how much accuracy drops")
print("  Bigger drop = more important feature!")

# Calculate permutation importance
perm_importance = permutation_importance(
    knn, X_test_scaled, y_test,
    n_repeats=10,
    random_state=42
)

# Sort by importance
indices = np.argsort(perm_importance.importances_mean)[::-1]

print("\nFeature Importance Ranking:")
print("-" * 60)
print("Rank | Feature                   | Importance | Std    | Visual")
print("-" * 60)

for rank, idx in enumerate(indices, 1):
    feature = feature_names[idx]
    importance = perm_importance.importances_mean[idx]
    std = perm_importance.importances_std[idx]
    bar = "█" * int(importance * 100)
    
    print(f"{rank:4} | {feature:25} | {importance:10.4f} | {std:.4f} | {bar}")

print("\nInterpretation:")
most_important = feature_names[indices[0]]
print(f"  Most Important: {most_important}")
print(f"    Shuffling this feature hurts accuracy the most!")


# ============================================================
# TECHNIQUE 5: SHAP Values for KNN
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 5: SHAP Values (Shapley Additive Explanations)")
print("=" * 60)

print("\nWhat is SHAP for KNN?")
print("  Shows how each feature contributes to moving prediction")
print("  from base value (average) to final prediction")

# Create SHAP explainer
# For KNN, we use KernelExplainer (model-agnostic)
background = shap.sample(X_train_scaled, 50)  # Use 50 background samples
explainer = shap.KernelExplainer(knn.predict_proba, background)

# Explain a test sample
sample_idx = 0
sample = X_test_scaled[sample_idx:sample_idx+1]
shap_values = explainer.shap_values(sample)

# Get prediction
prediction = knn.predict(sample)[0]
predicted_class = class_names[prediction]

print(f"\nExplaining prediction for sample #{sample_idx}")
print(f"Predicted Class: {predicted_class}")
print("-" * 70)

# Show SHAP values for predicted class
sample_shap = shap_values[prediction][0]

print(f"\nSHAP Values for '{predicted_class}' prediction:")
print("Feature                   | Value  | SHAP Value | Impact")
print("-" * 70)

for i, (feature, value, shap_val) in enumerate(
    zip(feature_names, X_test[sample_idx], sample_shap)
):
    impact = "↑ Increases" if shap_val > 0 else "↓ Decreases" if shap_val < 0 else "→ Neutral"
    bar = "+" * int(abs(shap_val) * 50) if shap_val > 0 else "-" * int(abs(shap_val) * 50)
    print(f"{feature:25} | {value:6.2f} | {shap_val:10.4f} | {impact} {bar}")

print("\nInterpretation:")
most_positive = feature_names[np.argmax(sample_shap)]
most_negative = feature_names[np.argmin(sample_shap)]
print(f"  Strongest positive influence: {most_positive}")
print(f"  Strongest negative influence: {most_negative}")


# ============================================================
# TECHNIQUE 6: What-If Analysis (Neighbor Changes)
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 6: What-If Analysis")
print("=" * 60)

print("\nWhy This Matters:")
print("  'What if this feature was different?'")
print("  'Would the prediction change?'")

# Original sample
sample = X_test_scaled[0:1]
sample_unscaled = X_test[0].copy()
original_pred = knn.predict(sample)[0]
original_class = class_names[original_pred]

print(f"\nOriginal Sample:")
for feature, value in zip(feature_names, sample_unscaled):
    print(f"  {feature:25}: {value:.2f}")
print(f"  Prediction: {original_class}")

# Test different scenarios
scenarios = [
    ("Increase petal length by 1cm", 2, 1.0),
    ("Decrease petal width by 0.5cm", 3, -0.5),
    ("Double sepal width", 1, sample_unscaled[1]),
    ("Halve sepal length", 0, -sample_unscaled[0] / 2),
]

print("\n" + "-" * 70)
print("WHAT-IF SCENARIOS:")
print("-" * 70)

for scenario_name, feature_idx, change in scenarios:
    # Create modified sample
    modified_sample_unscaled = sample_unscaled.copy()
    
    if "Double" in scenario_name:
        modified_sample_unscaled[feature_idx] *= 2
    elif "Halve" in scenario_name:
        modified_sample_unscaled[feature_idx] /= 2
    else:
        modified_sample_unscaled[feature_idx] += change
    
    # Scale modified sample
    modified_sample_scaled = scaler.transform(modified_sample_unscaled.reshape(1, -1))
    
    # Get new prediction
    new_pred = knn.predict(modified_sample_scaled)[0]
    new_class = class_names[new_pred]
    new_prob = knn.predict_proba(modified_sample_scaled)[0]
    
    print(f"\nScenario: {scenario_name}")
    print(f"  {feature_names[feature_idx]}: {sample_unscaled[feature_idx]:.2f} → {modified_sample_unscaled[feature_idx]:.2f}")
    print(f"  Prediction: {original_class} → {new_class}")
    print(f"  Confidence: {new_prob[new_pred]:.1%}")
    
    if original_pred != new_pred:
        print(f"  ⚠️  PREDICTION CHANGED! Neighbors are now different class.")
    else:
        print(f"  ✓ Prediction stayed the same")


# ============================================================
# TECHNIQUE 7: Explaining Misclassifications
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 7: Understanding Misclassifications")
print("=" * 60)

print("\nWhy This Matters:")
print("  When KNN makes a mistake, look at its neighbors!")
print("  Often reveals labeling errors or edge cases")

# Find a misclassified sample
predictions = knn.predict(X_test_scaled)
misclassified_indices = np.where(predictions != y_test)[0]

if len(misclassified_indices) > 0:
    # Pick first misclassification
    mis_idx = misclassified_indices[0]
    mis_sample = X_test_scaled[mis_idx:mis_idx+1]
    mis_sample_unscaled = X_test[mis_idx]
    true_class = class_names[y_test[mis_idx]]
    pred_class = class_names[predictions[mis_idx]]
    
    print(f"\nMisclassified Sample #{mis_idx}:")
    print("-" * 60)
    for feature, value in zip(feature_names, mis_sample_unscaled):
        print(f"  {feature:25}: {value:.2f}")
    
    print(f"\nTrue Class: {true_class}")
    print(f"Predicted:  {pred_class}")
    print(f"ERROR!")
    
    # Find its neighbors
    distances, indices = knn.kneighbors(mis_sample, n_neighbors=5)
    
    print(f"\nThe 5 Nearest Neighbors:")
    print("Rank | Distance | Neighbor Class")
    print("-" * 45)
    
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
        neighbor_class = class_names[y_train[idx]]
        match = "✓" if neighbor_class == pred_class else "✗"
        print(f"{rank:4} | {dist:8.3f} | {neighbor_class:11} {match}")
    
    print("\nWhy the mistake?")
    neighbor_classes = [class_names[y_train[idx]] for idx in indices[0]]
    votes = {cls: neighbor_classes.count(cls) for cls in set(neighbor_classes)}
    
    print(f"  Neighbor votes: {votes}")
    print(f"  This sample is at the boundary between classes!")
    print(f"  Its neighbors are mixed → Easy to misclassify")
else:
    print("\n✓ No misclassifications found! Perfect predictions!")


# ============================================================
# REAL-WORLD EXAMPLE: Loan Approval Explanation
# ============================================================

print("\n" + "=" * 60)
print("REAL-WORLD EXAMPLE: Loan Approval Explanation")
print("=" * 60)

# Create loan dataset
X_loan = np.array([
    [30, 650, 45],   # Age, Credit Score, Income ($k)
    [45, 700, 60],
    [60, 750, 80],
    [25, 600, 35],
    [50, 720, 70],
    [35, 680, 50],
    [55, 740, 75],
    [28, 620, 40],
    [40, 690, 55],
    [52, 730, 72],
])

y_loan = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 1])  # 0=Rejected, 1=Approved
feature_names_loan = ['Age', 'Credit Score', 'Income ($k)']

# Scale and train
scaler_loan = StandardScaler()
X_loan_scaled = scaler_loan.fit_transform(X_loan)

knn_loan = KNeighborsClassifier(n_neighbors=3, weights='distance')
knn_loan.fit(X_loan_scaled, y_loan)

# New application
new_app = np.array([[35, 680, 48]])
new_app_scaled = scaler_loan.transform(new_app)

print("\nNew Loan Application:")
print(f"  Age: {new_app[0, 0]}")
print(f"  Credit Score: {new_app[0, 1]}")
print(f"  Income: ${new_app[0, 2]}k")

# Predict
prediction = knn_loan.predict(new_app_scaled)[0]
probability = knn_loan.predict_proba(new_app_scaled)[0]

print(f"\nDecision: {'APPROVED ✓' if prediction == 1 else 'REJECTED ✗'}")
print(f"Confidence: {probability[prediction]:.1%}")

# Find similar applicants
distances, indices = knn_loan.kneighbors(new_app_scaled, n_neighbors=3)

print(f"\n3 Most Similar Past Applicants:")
print("Rank | Age | Credit | Income | Decision   | Distance")
print("-" * 60)

for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
    similar = X_loan[idx]
    decision = "Approved" if y_loan[idx] == 1 else "Rejected"
    print(f"{rank:4} | {similar[0]:3.0f} | {similar[1]:6.0f} | ${similar[2]:5.0f}k | {decision:10} | {dist:.3f}")

print("\nExplanation for Customer:")
print(f"  'Your application is similar to {len(indices[0])} past applicants'")
approved_count = np.sum(y_loan[indices[0]] == 1)
print(f"  '{approved_count} out of 3 similar applications were approved'")
print(f"  'Decision: {'Approved' if prediction == 1 else 'Rejected'}'")


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: XAI Techniques for KNN")
print("=" * 60)

print("""
7 Powerful Techniques Covered:

1. Nearest Neighbors Analysis
   → Show exact neighbors used for prediction
   
2. Distance-Based Contribution
   → Quantify each neighbor's influence (for weighted KNN)
   
3. Feature-Wise Distance
   → See which features make sample different from neighbors
   
4. Permutation Importance
   → Rank features by impact on accuracy
   
5. SHAP Values
   → Quantify each feature's contribution to prediction
   
6. What-If Analysis
   → Test how predictions change with feature modifications
   
7. Misclassification Analysis
   → Understand why KNN makes mistakes (boundary cases)

Why KNN is Naturally Explainable:
  ✓ "Show me similar examples" - Very intuitive!
  ✓ No black box - prediction comes from actual data points
  ✓ Easy to explain to non-technical people
  ✓ Can show exact neighbors that influenced decision
  ✓ Natural for case-based reasoning

Best Practices:
  • Always show the K neighbors used
  • Explain in terms of similarity to past cases
  • Use distance-weighted contribution for nuance
  • Identify boundary cases (mixed neighbor classes)
  • What-if analysis for customer understanding
  • Check neighbors when prediction seems wrong

Real-World Applications:
  • Loan decisions: "Similar to these approved applications"
  • Medical diagnosis: "Patients with similar symptoms had..."
  • Product recommendations: "Customers like you also bought..."
  • Fraud detection: "Similar transactions were flagged as..."

Next Steps:
  • Apply these techniques to your own KNN models
  • Always explain predictions in terms of neighbors
  • Use for debugging and building trust
  • Perfect for regulated industries requiring explanations
""")
