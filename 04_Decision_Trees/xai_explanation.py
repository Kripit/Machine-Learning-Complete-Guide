"""
Decision Tree - XAI (Explainable AI) Implementation

Making decision trees transparent and interpretable!

What we'll cover:
1. Tree visualization (ASCII art)
2. Feature importance analysis
3. Decision path explanation
4. SHAP values for trees
5. What-if analysis
"""

import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import shap

# ============================================================
# SETUP: Train a Model to Explain
# ============================================================

print("=" * 60)
print("XAI for Decision Trees")
print("=" * 60)

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
class_names = iris.target_names

# Train tree
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

tree = DecisionTreeClassifier(
    max_depth=4,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

tree.fit(X_train, y_train)

print(f"\nModel trained on Iris dataset")
print(f"  Accuracy: {tree.score(X_test, y_test):.2%}")
print(f"  Tree depth: {tree.get_depth()}")
print(f"  Number of leaves: {tree.get_n_leaves()}")


# ============================================================
# TECHNIQUE 1: Text-Based Tree Visualization
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 1: Tree Structure Visualization")
print("=" * 60)

print("\nWhy This Matters:")
print("  Decision trees are naturally interpretable!")
print("  You can literally SEE the decisions being made")

print("\n" + "-" * 60)
print("DECISION TREE STRUCTURE:")
print("-" * 60)

# Export tree as text
tree_rules = export_text(
    tree,
    feature_names=feature_names,
    max_depth=3  # Limit depth for readability
)

print(tree_rules)

print("\nHow to Read This:")
print("  |--- feature <= threshold: Checks condition")
print("  |--- class: X [samples, value, ...]: Leaf node prediction")
print("  - samples: Number of training samples reaching this node")
print("  - value: [count for each class]")
print("  - class: Predicted class")


# ============================================================
# TECHNIQUE 2: Feature Importance with Business Context
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 2: Feature Importance Analysis")
print("=" * 60)

print("\nWhat is Feature Importance?")
print("  Measures how much each feature contributes to predictions")
print("  Calculated by total impurity reduction from that feature")

# Get feature importance
importances = tree.feature_importances_

# Sort features by importance
indices = np.argsort(importances)[::-1]

print("\nFeature Importance Ranking:")
print("-" * 50)
print("Rank | Feature                | Importance | Visual")
print("-" * 50)

for rank, idx in enumerate(indices, 1):
    importance = importances[idx]
    bar = "█" * int(importance * 40)
    print(f"{rank:4} | {feature_names[idx]:22} | {importance:.4f}     | {bar}")

print("\nBusiness Interpretation:")
most_important = feature_names[indices[0]]
least_important = feature_names[indices[-1]]
print(f"  Most Critical: {most_important}")
print(f"    → Focus data collection and quality here!")
print(f"  Least Critical: {least_important}")
print(f"    → Could potentially be removed to simplify model")

# Calculate cumulative importance
cumulative = np.cumsum(importances[indices])
print(f"\n  Top 2 features explain {cumulative[1]:.1%} of decisions")
print(f"  Top 3 features explain {cumulative[2]:.1%} of decisions")


# ============================================================
# TECHNIQUE 3: Decision Path for Individual Predictions
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 3: Individual Prediction Explanation")
print("=" * 60)

print("\nWhy This Matters:")
print("  Show exactly WHY a prediction was made")
print("  Perfect for explaining decisions to customers/stakeholders")

# Pick a test sample
sample_idx = 0
sample = X_test[sample_idx:sample_idx+1]
true_label = y_test[sample_idx]
prediction = tree.predict(sample)[0]
probabilities = tree.predict_proba(sample)[0]

print(f"\nSample #{sample_idx} Details:")
print("-" * 50)
for i, (feature, value) in enumerate(zip(feature_names, sample[0])):
    print(f"  {feature:25}: {value:.1f}")

print(f"\nPrediction: {class_names[prediction]}")
print(f"True Label: {class_names[true_label]}")
print(f"Confidence: {probabilities[prediction]:.1%}")

# Get decision path
decision_path = tree.decision_path(sample)
leaf_id = tree.apply(sample)[0]

# Get node information
node_indicator = decision_path.toarray()[0]
node_indices = np.where(node_indicator)[0]

print(f"\nDecision Path (from root to leaf):")
print("-" * 50)

for step, node_id in enumerate(node_indices, 1):
    # Check if it's a leaf
    if node_id == leaf_id:
        print(f"\nStep {step}: LEAF NODE (Final Decision)")
        print(f"  → Prediction: {class_names[prediction]}")
        print(f"  → Confidence: {probabilities[prediction]:.1%}")
        break
    
    # Get split information
    feature_id = tree.tree_.feature[node_id]
    threshold = tree.tree_.threshold[node_id]
    
    # Determine which way the sample went
    if sample[0, feature_id] <= threshold:
        direction = "LEFT"
        comparison = "<="
    else:
        direction = "RIGHT"
        comparison = ">"
    
    print(f"\nStep {step}: Decision Node")
    print(f"  Question: Is {feature_names[feature_id]} <= {threshold:.2f}?")
    print(f"  Sample value: {sample[0, feature_id]:.2f}")
    print(f"  Answer: {sample[0, feature_id]:.2f} {comparison} {threshold:.2f}")
    print(f"  → Go {direction}")


# ============================================================
# TECHNIQUE 4: SHAP Values for Tree Models
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 4: SHAP Values (Shapley Additive Explanations)")
print("=" * 60)

print("\nWhat is SHAP?")
print("  Shows how much each feature contributes to a prediction")
print("  Positive value → Pushes prediction toward positive class")
print("  Negative value → Pushes prediction toward negative class")

# Create SHAP explainer for tree models
explainer = shap.TreeExplainer(tree)
shap_values = explainer.shap_values(X_test)

# Explain a single prediction
sample_idx = 0
sample = X_test[sample_idx]
prediction = tree.predict([sample])[0]

print(f"\nExplaining Sample #{sample_idx}")
print(f"Prediction: {class_names[prediction]}")
print("-" * 60)

# Base value (average prediction)
base_value = explainer.expected_value[prediction]
print(f"Base value (average): {base_value:.3f}")

# SHAP values for this prediction
sample_shap = shap_values[prediction][sample_idx]

print("\nFeature Contributions:")
print("Feature                | Value  | SHAP Value | Impact")
print("-" * 65)

for i, (feature, value, shap_val) in enumerate(zip(feature_names, sample, sample_shap)):
    impact = "↑ Increases" if shap_val > 0 else "↓ Decreases" if shap_val < 0 else "→ Neutral"
    bar = "+" * int(abs(shap_val) * 10) if shap_val > 0 else "-" * int(abs(shap_val) * 10)
    print(f"{feature:22} | {value:6.2f} | {shap_val:10.3f} | {impact} {bar}")

final_prediction = base_value + np.sum(sample_shap)
print(f"\nMath Check:")
print(f"  Base value: {base_value:.3f}")
print(f"  + Sum of SHAP values: {np.sum(sample_shap):.3f}")
print(f"  = Final prediction: {final_prediction:.3f}")


# ============================================================
# TECHNIQUE 5: What-If Analysis
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 5: What-If Analysis")
print("=" * 60)

print("\nWhy This Matters:")
print("  Answer questions like 'What if this feature changed?'")
print("  Helps understand model sensitivity and robustness")

# Pick a sample
sample_idx = 0
original_sample = X_test[sample_idx:sample_idx+1].copy()
original_pred = tree.predict(original_sample)[0]
original_proba = tree.predict_proba(original_sample)[0]

print(f"\nOriginal Sample:")
print("-" * 50)
for feature, value in zip(feature_names, original_sample[0]):
    print(f"  {feature:25}: {value:.2f}")
print(f"\n  Prediction: {class_names[original_pred]}")
print(f"  Confidence: {original_proba[original_pred]:.1%}")

# Test different scenarios
print("\n" + "-" * 60)
print("WHAT-IF SCENARIOS:")
print("-" * 60)

scenarios = [
    ("Increase petal length by 1cm", 2, 1.0),
    ("Decrease petal length by 1cm", 2, -1.0),
    ("Double petal width", 3, original_sample[0, 3]),
    ("Halve sepal length", 0, -original_sample[0, 0] / 2),
]

for scenario_name, feature_idx, change in scenarios:
    # Create modified sample
    modified_sample = original_sample.copy()
    if "Double" in scenario_name:
        modified_sample[0, feature_idx] *= 2
    elif "Halve" in scenario_name:
        modified_sample[0, feature_idx] /= 2
    else:
        modified_sample[0, feature_idx] += change
    
    # Get new prediction
    new_pred = tree.predict(modified_sample)[0]
    new_proba = tree.predict_proba(modified_sample)[0]
    
    print(f"\nScenario: {scenario_name}")
    print(f"  {feature_names[feature_idx]}: {original_sample[0, feature_idx]:.2f} → {modified_sample[0, feature_idx]:.2f}")
    print(f"  Prediction: {class_names[original_pred]} → {class_names[new_pred]}")
    print(f"  Confidence: {original_proba[original_pred]:.1%} → {new_proba[new_pred]:.1%}")
    
    if original_pred != new_pred:
        print(f"  ⚠️  PREDICTION CHANGED!")
    else:
        print(f"  ✓ Prediction stayed the same")


# ============================================================
# TECHNIQUE 6: Leaf Statistics Analysis
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 6: Leaf Node Analysis")
print("=" * 60)

print("\nWhy This Matters:")
print("  Understand what training samples ended up in each leaf")
print("  Helps identify model confidence and edge cases")

# Get leaf indices for training data
leaf_indices = tree.apply(X_train)

# Find which leaf our test sample belongs to
sample_leaf = tree.apply(X_test[0:1])[0]

print(f"\nTest Sample Leaf: {sample_leaf}")

# Get statistics for this leaf
samples_in_leaf = np.where(leaf_indices == sample_leaf)[0]
labels_in_leaf = y_train[samples_in_leaf]

print(f"Training samples in this leaf: {len(samples_in_leaf)}")
print("\nClass distribution in leaf:")
for class_idx, class_name in enumerate(class_names):
    count = np.sum(labels_in_leaf == class_idx)
    percentage = count / len(samples_in_leaf) * 100
    bar = "█" * int(percentage / 5)
    print(f"  {class_name:15}: {count:3} samples ({percentage:5.1f}%) {bar}")

print("\nInterpretation:")
dominant_class = class_names[np.argmax(np.bincount(labels_in_leaf))]
purity = np.max(np.bincount(labels_in_leaf)) / len(labels_in_leaf)
print(f"  Dominant class: {dominant_class}")
print(f"  Leaf purity: {purity:.1%}")
if purity < 0.8:
    print(f"  ⚠️  Low purity - prediction less certain")
else:
    print(f"  ✓ High purity - confident prediction")


# ============================================================
# TECHNIQUE 7: Feature Interaction Analysis
# ============================================================

print("\n" + "=" * 60)
print("TECHNIQUE 7: Feature Interaction Detection")
print("=" * 60)

print("\nWhat are Feature Interactions?")
print("  When features work together to make decisions")
print("  Example: High risk if (age > 60 AND cholesterol > 240)")

# Analyze tree structure for interactions
def find_feature_pairs_in_path(tree, feature_names):
    """Find features that appear together in decision paths"""
    interactions = set()
    
    def traverse(node_id, path_features):
        if tree.tree_.feature[node_id] == -2:  # Leaf node
            if len(path_features) > 1:
                # Add all pairs in this path
                for i in range(len(path_features)):
                    for j in range(i + 1, len(path_features)):
                        interactions.add(tuple(sorted([path_features[i], path_features[j]])))
            return
        
        feature = tree.tree_.feature[node_id]
        left_child = tree.tree_.children_left[node_id]
        right_child = tree.tree_.children_right[node_id]
        
        if left_child != -1:
            traverse(left_child, path_features + [feature])
        if right_child != -1:
            traverse(right_child, path_features + [feature])
    
    traverse(0, [])
    return interactions

interactions = find_feature_pairs_in_path(tree, feature_names)

print("\nFeature Pairs Found in Decision Paths:")
print("-" * 60)
if interactions:
    for feat1, feat2 in interactions:
        print(f"  • {feature_names[feat1]} + {feature_names[feat2]}")
    print(f"\nFound {len(interactions)} feature interactions")
    print("These features work together to make decisions!")
else:
    print("  No feature interactions detected")
    print("  (Each decision depends on single features only)")


# ============================================================
# REAL-WORLD EXAMPLE: Loan Approval Explanation
# ============================================================

print("\n" + "=" * 60)
print("REAL-WORLD EXAMPLE: Loan Approval Explanation")
print("=" * 60)

# Create loan dataset
X_loan = np.array([
    [30, 650, 45],   # Age, Credit Score, Income (thousands)
    [45, 700, 60],
    [60, 750, 80],
    [25, 600, 35],
    [50, 720, 70],
    [35, 680, 50],
    [55, 740, 75],
    [28, 620, 40],
])

y_loan = np.array([0, 1, 1, 0, 1, 1, 1, 0])  # 0=Rejected, 1=Approved

feature_names_loan = ['Age', 'Credit Score', 'Income ($k)']

# Train tree
tree_loan = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_loan.fit(X_loan, y_loan)

print("\nLoan Approval Decision Tree:")
print("-" * 60)
tree_rules_loan = export_text(tree_loan, feature_names=feature_names_loan)
print(tree_rules_loan)

# Explain a new application
new_application = np.array([[40, 690, 55]])

print("\nNew Loan Application:")
print(f"  Age: {new_application[0, 0]}")
print(f"  Credit Score: {new_application[0, 1]}")
print(f"  Income: ${new_application[0, 2]}k")

prediction = tree_loan.predict(new_application)[0]
probability = tree_loan.predict_proba(new_application)[0]

print(f"\nDecision: {'APPROVED' if prediction == 1 else 'REJECTED'}")
print(f"Confidence: {probability[prediction]:.1%}")

# Show decision path
decision_path = tree_loan.decision_path(new_application)
node_indices = decision_path.toarray()[0].nonzero()[0]

print("\nExplanation (Step-by-Step):")
for step, node_id in enumerate(node_indices, 1):
    if tree_loan.tree_.feature[node_id] == -2:  # Leaf
        print(f"\nFinal Decision: {'APPROVED' if prediction == 1 else 'REJECTED'}")
        break
    
    feature_id = tree_loan.tree_.feature[node_id]
    threshold = tree_loan.tree_.threshold[node_id]
    value = new_application[0, feature_id]
    
    if value <= threshold:
        result = "YES"
    else:
        result = "NO"
    
    print(f"{step}. Is {feature_names_loan[feature_id]} ≤ {threshold:.1f}? (Value: {value:.1f}) → {result}")


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: XAI Techniques for Decision Trees")
print("=" * 60)

print("""
7 Powerful Techniques Covered:

1. Tree Visualization
   → See the entire decision structure as text/rules
   
2. Feature Importance
   → Rank features by their contribution to decisions
   
3. Decision Path Explanation
   → Show exact path from root to prediction for any sample
   
4. SHAP Values
   → Quantify each feature's contribution to individual predictions
   
5. What-If Analysis
   → Test how predictions change when features change
   
6. Leaf Statistics
   → Understand confidence based on training samples in leaf
   
7. Feature Interactions
   → Detect when features work together in decisions

Why Decision Trees are Great for XAI:
  ✓ Naturally interpretable (unlike neural networks)
  ✓ No "black box" - you can see every decision
  ✓ Easy to explain to non-technical stakeholders
  ✓ Perfect for regulated industries (finance, healthcare)
  ✓ Rules can be extracted and audited

Best Practices:
  • Keep trees shallow (max_depth=3-5) for interpretability
  • Use feature importance to focus on key variables
  • Explain individual predictions with decision paths
  • Use SHAP for quantitative feature contributions
  • Test edge cases with what-if analysis

Next Steps:
  • Try these techniques on your own datasets!
  • Combine with domain knowledge for better insights
  • Use for debugging and model improvement
  • Share explanations with stakeholders for trust
""")
