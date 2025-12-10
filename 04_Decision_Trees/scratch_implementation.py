"""
Decision Tree - From Scratch Implementation

Building a decision tree classifier from absolute scratch using only numpy!

What we'll build:
1. DecisionTreeScratch class with fit() and predict()
2. Tree node structure
3. Gini impurity calculation
4. Recursive tree building (CART algorithm)
5. Multiple examples with explanations
"""

import numpy as np

# ============================================================
# PART 1: TREE NODE CLASS
# ============================================================

class Node:
    """
    Represents a node in the decision tree
    
    Each node can be:
    - Decision node: Has a split rule (feature + threshold)
    - Leaf node: Has a prediction value
    """
    def __init__(
        self,
        feature=None,      # Which feature to split on
        threshold=None,    # What value to split at
        left=None,         # Left child node (feature <= threshold)
        right=None,        # Right child node (feature > threshold)
        value=None         # Prediction value (for leaf nodes)
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # None for decision nodes, class label for leaf nodes


# ============================================================
# PART 2: DECISION TREE CLASS
# ============================================================

class DecisionTreeScratch:
    """
    Decision Tree Classifier built from scratch
    
    Uses CART algorithm (Classification And Regression Trees)
    with Gini impurity as the split criterion
    """
    
    def __init__(self, max_depth=10, min_samples_split=2, min_samples_leaf=1):
        """
        Initialize the decision tree
        
        Parameters:
        -----------
        max_depth : int
            Maximum depth of the tree (prevents overfitting)
        min_samples_split : int
            Minimum samples required to split a node
        min_samples_leaf : int
            Minimum samples required in a leaf node
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None  # Will be built during fit()
    
    
    def fit(self, X, y):
        """
        Build the decision tree
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Training data
        y : numpy array, shape (n_samples,)
            Target values (class labels)
        """
        # Start recursive tree building from root
        self.root = self._build_tree(X, y, depth=0)
        print(f"Tree built! Depth: {self._get_depth(self.root)}")
    
    
    def _build_tree(self, X, y, depth):
        """
        Recursively build the decision tree
        
        This is the CART algorithm!
        
        Parameters:
        -----------
        X : numpy array
            Data for this node
        y : numpy array
            Labels for this node
        depth : int
            Current depth in the tree
        
        Returns:
        --------
        Node object (either decision node or leaf node)
        """
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        
        # STOPPING CRITERIA (When to make a leaf node):
        # 1. Reached max depth
        # 2. Node is pure (only one class)
        # 3. Too few samples to split
        if (depth >= self.max_depth or 
            n_classes == 1 or 
            n_samples < self.min_samples_split):
            # Make leaf node with most common class
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        
        # FIND BEST SPLIT
        best_feature, best_threshold = self._find_best_split(X, y)
        
        # If no good split found, make leaf
        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        
        # SPLIT DATA
        left_indices = X[:, best_feature] <= best_threshold
        right_indices = ~left_indices
        
        # Check min_samples_leaf constraint
        if (np.sum(left_indices) < self.min_samples_leaf or 
            np.sum(right_indices) < self.min_samples_leaf):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        
        # RECURSIVELY BUILD LEFT AND RIGHT SUBTREES
        left = self._build_tree(X[left_indices], y[left_indices], depth + 1)
        right = self._build_tree(X[right_indices], y[right_indices], depth + 1)
        
        # Return decision node
        return Node(
            feature=best_feature,
            threshold=best_threshold,
            left=left,
            right=right
        )
    
    
    def _find_best_split(self, X, y):
        """
        Find the best feature and threshold to split on
        
        "Best" = split that results in lowest weighted Gini impurity
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
        y : numpy array, shape (n_samples,)
        
        Returns:
        --------
        best_feature : int or None
            Index of best feature to split on
        best_threshold : float or None
            Best threshold value to split at
        """
        n_samples, n_features = X.shape
        
        if n_samples <= 1:
            return None, None
        
        # Current Gini impurity (before any split)
        parent_gini = self._gini_impurity(y)
        
        best_gini = parent_gini
        best_feature = None
        best_threshold = None
        
        # TRY ALL FEATURES
        for feature_idx in range(n_features):
            # Get all unique values for this feature
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)
            
            # TRY ALL THRESHOLDS
            for threshold in thresholds:
                # Split data
                left_indices = feature_values <= threshold
                right_indices = ~left_indices
                
                if np.sum(left_indices) == 0 or np.sum(right_indices) == 0:
                    continue  # Skip if split creates empty node
                
                # Calculate weighted Gini impurity
                left_gini = self._gini_impurity(y[left_indices])
                right_gini = self._gini_impurity(y[right_indices])
                
                n_left = np.sum(left_indices)
                n_right = np.sum(right_indices)
                
                weighted_gini = (n_left / n_samples) * left_gini + \
                               (n_right / n_samples) * right_gini
                
                # Keep track of best split
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold
    
    
    def _gini_impurity(self, y):
        """
        Calculate Gini impurity for a node
        
        Formula: Gini = 1 - Σ(pᵢ²)
        where pᵢ = proportion of class i
        
        Gini = 0 → Pure node (all same class)
        Gini = 0.5 → Maximum impurity (50-50 split)
        
        Parameters:
        -----------
        y : numpy array
            Class labels for this node
        
        Returns:
        --------
        gini : float
            Gini impurity value
        """
        # Get unique classes and their counts
        _, counts = np.unique(y, return_counts=True)
        
        # Calculate proportions
        proportions = counts / len(y)
        
        # Gini = 1 - sum of squared proportions
        gini = 1.0 - np.sum(proportions ** 2)
        
        return gini
    
    
    def _most_common_label(self, y):
        """
        Find the most common class label
        
        Used for leaf node predictions
        
        Parameters:
        -----------
        y : numpy array
            Class labels
        
        Returns:
        --------
        most_common : int or float
            Most frequent class label
        """
        unique, counts = np.unique(y, return_counts=True)
        most_common = unique[np.argmax(counts)]
        return most_common
    
    
    def predict(self, X):
        """
        Make predictions for new data
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Data to predict
        
        Returns:
        --------
        predictions : numpy array, shape (n_samples,)
            Predicted class labels
        """
        # Predict for each sample
        predictions = np.array([self._traverse_tree(x, self.root) for x in X])
        return predictions
    
    
    def _traverse_tree(self, x, node):
        """
        Traverse the tree to make a prediction for one sample
        
        Process:
        1. Start at root
        2. Check if feature <= threshold
        3. Go left or right based on answer
        4. Repeat until reaching a leaf
        5. Return leaf's prediction
        
        Parameters:
        -----------
        x : numpy array
            Single sample to predict
        node : Node
            Current node in tree
        
        Returns:
        --------
        prediction : int or float
            Predicted class label
        """
        # BASE CASE: Reached a leaf node
        if node.value is not None:
            return node.value
        
        # RECURSIVE CASE: Decision node
        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        else:
            return self._traverse_tree(x, node.right)
    
    
    def _get_depth(self, node):
        """
        Calculate the depth of the tree
        
        Helper function to show tree size
        """
        if node is None or node.value is not None:
            return 0
        return 1 + max(self._get_depth(node.left), self._get_depth(node.right))
    
    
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
# EXAMPLE 1: Simple 2D Classification
# ============================================================

print("=" * 60)
print("EXAMPLE 1: Simple 2D Classification")
print("=" * 60)

# Create simple dataset
# Feature 1: Hours studied
# Feature 2: Hours slept
# Target: Pass (1) or Fail (0)

X_train = np.array([
    [2, 4],   # Studied 2h, Slept 4h → Fail
    [3, 5],   # Studied 3h, Slept 5h → Fail
    [4, 6],   # Studied 4h, Slept 6h → Pass
    [5, 7],   # Studied 5h, Slept 7h → Pass
    [6, 8],   # Studied 6h, Slept 8h → Pass
    [7, 8],   # Studied 7h, Slept 8h → Pass
    [1, 3],   # Studied 1h, Slept 3h → Fail
    [2, 5],   # Studied 2h, Slept 5h → Fail
    [8, 7],   # Studied 8h, Slept 7h → Pass
    [3, 4],   # Studied 3h, Slept 4h → Fail
])

y_train = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 0])

print("\nTraining Data:")
print("Hours Studied | Hours Slept | Pass/Fail")
print("-" * 42)
for i in range(len(X_train)):
    print(f"{X_train[i, 0]:13} | {X_train[i, 1]:11} | {y_train[i]}")

# Build tree
tree = DecisionTreeScratch(max_depth=3, min_samples_split=2)
tree.fit(X_train, y_train)

# Predict
X_test = np.array([
    [5, 6],   # Studied 5h, Slept 6h
    [2, 4],   # Studied 2h, Slept 4h
    [7, 8],   # Studied 7h, Slept 8h
])

predictions = tree.predict(X_test)

print("\nTest Predictions:")
print("Hours Studied | Hours Slept | Prediction")
print("-" * 45)
for i in range(len(X_test)):
    result = "Pass" if predictions[i] == 1 else "Fail"
    print(f"{X_test[i, 0]:13} | {X_test[i, 1]:11} | {result}")

print(f"\nTraining Accuracy: {tree.score(X_train, y_train):.2%}")


# ============================================================
# EXAMPLE 2: Loan Approval Prediction
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 2: Loan Approval Prediction")
print("=" * 60)

# Features: [Income (thousands), Credit Score, Age]
# Target: Approved (1) or Rejected (0)

X_loan = np.array([
    [30, 650, 25],   # Low income, medium score → Reject
    [45, 700, 30],   # Medium income, good score → Approve
    [60, 750, 35],   # High income, good score → Approve
    [25, 600, 22],   # Low income, low score → Reject
    [80, 800, 40],   # High income, excellent score → Approve
    [35, 680, 28],   # Medium income, medium score → Approve
    [50, 720, 32],   # Medium income, good score → Approve
    [20, 580, 20],   # Low income, low score → Reject
    [70, 780, 38],   # High income, excellent score → Approve
    [28, 630, 24],   # Low income, medium score → Reject
    [55, 730, 33],   # High income, good score → Approve
    [40, 690, 29],   # Medium income, medium score → Approve
])

y_loan = np.array([0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1])

print("\nTraining Data:")
print("Income | Credit Score | Age | Approved")
print("-" * 45)
for i in range(len(X_loan)):
    status = "Yes" if y_loan[i] == 1 else "No"
    print(f"{X_loan[i, 0]:6} | {X_loan[i, 1]:12} | {X_loan[i, 2]:3} | {status}")

# Build deeper tree
tree_loan = DecisionTreeScratch(max_depth=5, min_samples_split=2, min_samples_leaf=1)
tree_loan.fit(X_loan, y_loan)

# Test on new applications
X_test_loan = np.array([
    [42, 705, 31],   # Medium income, good score
    [22, 590, 21],   # Low income, low score
    [75, 790, 39],   # High income, excellent score
])

predictions_loan = tree_loan.predict(X_test_loan)

print("\nNew Loan Applications:")
print("Income | Credit Score | Age | Prediction")
print("-" * 48)
for i in range(len(X_test_loan)):
    result = "Approved" if predictions_loan[i] == 1 else "Rejected"
    print(f"{X_test_loan[i, 0]:6} | {X_test_loan[i, 1]:12} | {X_test_loan[i, 2]:3} | {result}")

print(f"\nTraining Accuracy: {tree_loan.score(X_loan, y_loan):.2%}")


# ============================================================
# EXAMPLE 3: Understanding Gini Impurity
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 3: Understanding Gini Impurity")
print("=" * 60)

tree_example = DecisionTreeScratch()

# Different scenarios
scenarios = [
    ([1, 1, 1, 1, 1], "All same class (Pure)"),
    ([1, 1, 1, 1, 0], "Mostly one class"),
    ([1, 1, 0, 0, 0], "Balanced"),
    ([1, 0, 1, 0, 1], "Perfectly mixed"),
    ([1, 2, 3, 1, 2, 3], "Three classes, balanced"),
]

print("\nGini Impurity Examples:")
print("-" * 50)
for labels, description in scenarios:
    y = np.array(labels)
    gini = tree_example._gini_impurity(y)
    print(f"{description:30} | Gini = {gini:.3f}")

print("\nInterpretation:")
print("  Gini = 0.000 → Pure node (perfect!)")
print("  Gini = 0.500 → Maximum impurity (worst!)")
print("  Lower Gini = Better split")


# ============================================================
# EXAMPLE 4: Overfitting Demonstration
# ============================================================

print("\n" + "=" * 60)
print("EXAMPLE 4: Overfitting with Different Depths")
print("=" * 60)

# Create dataset with some noise
np.random.seed(42)
X_overfit = np.random.randn(20, 2)
y_overfit = (X_overfit[:, 0] + X_overfit[:, 1] > 0).astype(int)

print("\nTraining decision trees with different depths:")
print("-" * 50)

for depth in [1, 3, 5, 10]:
    tree_depth = DecisionTreeScratch(max_depth=depth)
    tree_depth.fit(X_overfit, y_overfit)
    accuracy = tree_depth.score(X_overfit, y_overfit)
    actual_depth = tree_depth._get_depth(tree_depth.root)
    print(f"Max Depth = {depth:2} | Actual Depth = {actual_depth} | Accuracy = {accuracy:.2%}")

print("\nObservation:")
print("  - Deeper trees → Higher training accuracy")
print("  - But too deep → Overfitting!")
print("  - Solution: Use max_depth=3-5 for most problems")


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SUMMARY: What We Built")
print("=" * 60)

print("""
1. Node class: Represents tree structure
   - Decision nodes: Have feature + threshold
   - Leaf nodes: Have prediction value

2. DecisionTreeScratch class:
   - fit(): Builds tree recursively (CART algorithm)
   - predict(): Traverses tree to make predictions
   - _gini_impurity(): Measures node purity
   - _find_best_split(): Finds best feature + threshold

3. Key Concepts:
   - Gini Impurity: Measures how mixed a node is
   - Best Split: One that minimizes weighted Gini
   - Stopping Criteria: max_depth, min_samples_split, pure nodes
   - Prediction: Follow tree from root to leaf

4. Real Examples:
   - Student pass/fail prediction
   - Loan approval classification
   - Gini impurity visualization
   - Overfitting demonstration

Next: See library_implementation.py for sklearn version!
""")
