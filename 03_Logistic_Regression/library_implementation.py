"""
LOGISTIC REGRESSION - USING SKLEARN (PRODUCTION READY)
=======================================================

Industry-standard implementation using scikit-learn
This is what you'll use in real projects!
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

# =============================================================================
# BASIC USAGE
# =============================================================================

def basic_example():
    """
    Simplest sklearn logistic regression example
    """
    print("\n" + "="*70)
    print("BASIC SKLEARN LOGISTIC REGRESSION")
    print("="*70)
    
    # Simple dataset
    X = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    y = np.array([0, 0, 0, 1, 1, 1])
    
    print(f"\nData: {len(X)} samples, {X.shape[1]} features")
    
    # Create and train model
    model = LogisticRegression()
    model.fit(X, y)
    
    print("\n✓ Model trained!")
    
    # Get parameters
    print(f"\n--- Learned Parameters ---")
    print(f"Intercept (β₀): {model.intercept_[0]:.4f}")
    print(f"Coefficients: {model.coef_[0]}")
    
    # Make predictions
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    print(f"\n--- Predictions ---")
    print(f"Classes: {predictions}")
    print(f"Probabilities (first 3):")
    for i in range(3):
        print(f"  Sample {i}: P(0)={probabilities[i][0]:.4f}, P(1)={probabilities[i][1]:.4f}")
    
    # Accuracy
    accuracy = model.score(X, y)
    print(f"\nAccuracy: {accuracy:.4f}")


# =============================================================================
# COMPLETE WORKFLOW: SPAM DETECTION
# =============================================================================

def spam_detection_example():
    """
    Complete example: Email spam classification
    """
    print("\n" + "="*70)
    print("COMPLETE EXAMPLE: EMAIL SPAM DETECTION")
    print("="*70)
    
    # Simulate email features
    # Features: [word_count, special_chars_count, caps_ratio, link_count]
    np.random.seed(42)
    
    n_samples = 300
    
    # Ham emails (legitimate, class 0)
    n_ham = 200
    ham_features = np.column_stack([
        np.random.normal(150, 30, n_ham),      # word count
        np.random.poisson(3, n_ham),           # special chars
        np.random.uniform(0, 0.2, n_ham),      # caps ratio
        np.random.poisson(1, n_ham)            # link count
    ])
    
    # Spam emails (class 1)
    n_spam = 100
    spam_features = np.column_stack([
        np.random.normal(100, 40, n_spam),     # word count (shorter)
        np.random.poisson(15, n_spam),         # special chars (more!!!)
        np.random.uniform(0.3, 0.8, n_spam),   # caps ratio (SHOUTING!)
        np.random.poisson(8, n_spam)           # link count (more links)
    ])
    
    # Combine
    X = np.vstack([ham_features, spam_features])
    y = np.concatenate([np.zeros(n_ham), np.ones(n_spam)])
    
    feature_names = ['Word Count', 'Special Chars', 'CAPS Ratio', 'Link Count']
    
    print(f"\nDataset: {n_samples} emails")
    print(f"Ham (legitimate): {n_ham} ({n_ham/n_samples*100:.1f}%)")
    print(f"Spam: {n_spam} ({n_spam/n_samples*100:.1f}%)")
    print(f"Features: {feature_names}")
    
    # STEP 1: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
    
    # STEP 2: Scale features (recommended!)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✓ Features scaled")
    
    # STEP 3: Train model
    print("\nTraining model...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    print("✓ Training complete!")
    
    # STEP 4: Feature importance
    print(f"\n--- Feature Importance ---")
    for name, coef in zip(feature_names, model.coef_[0]):
        direction = "↑ Spam" if coef > 0 else "↓ Ham"
        print(f"{name:<15}: {coef:+.4f} {direction}")
    
    # STEP 5: Predictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    y_test_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # STEP 6: Evaluate
    print(f"\n--- TRAINING SET ---")
    print(f"Accuracy:  {accuracy_score(y_train, y_train_pred):.4f}")
    print(f"Precision: {precision_score(y_train, y_train_pred):.4f}")
    print(f"Recall:    {recall_score(y_train, y_train_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_train, y_train_pred):.4f}")
    
    print(f"\n--- TEST SET ---")
    print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_test_pred):.4f}")
    print(f"F1-Score:  {f1_score(y_test, y_test_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_test_proba):.4f}")
    
    # Confusion Matrix
    print(f"\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_test, y_test_pred)
    print(f"                Predicted")
    print(f"                Ham  Spam")
    print(f"Actual Ham:     {cm[0,0]:<4} {cm[0,1]:<4}")
    print(f"Actual Spam:    {cm[1,0]:<4} {cm[1,1]:<4}")
    
    # Example prediction
    print(f"\n--- New Email Classification ---")
    new_email = np.array([[120, 20, 0.6, 5]])  # suspicious features
    new_email_scaled = scaler.transform(new_email)
    probability = model.predict_proba(new_email_scaled)[0]
    prediction = model.predict(new_email_scaled)[0]
    
    print(f"Email features: Words=120, SpecialChars=20, CAPS=60%, Links=5")
    print(f"P(Ham):  {probability[0]:.2%}")
    print(f"P(Spam): {probability[1]:.2%}")
    print(f"Verdict: {'🚨 SPAM' if prediction == 1 else '✓ Ham (legitimate)'}")


# =============================================================================
# HANDLING IMBALANCED DATA
# =============================================================================

def imbalanced_example():
    """
    When classes are imbalanced (e.g., 95% vs 5%)
    """
    print("\n" + "="*70)
    print("HANDLING IMBALANCED DATA")
    print("="*70)
    
    # Simulate imbalanced dataset: 95% class 0, 5% class 1
    np.random.seed(42)
    
    n_majority = 950
    n_minority = 50
    
    X_majority = np.random.randn(n_majority, 2)
    X_minority = np.random.randn(n_minority, 2) + 3
    
    X = np.vstack([X_majority, X_minority])
    y = np.concatenate([np.zeros(n_majority), np.ones(n_minority)])
    
    print(f"\nDataset: {len(X)} samples")
    print(f"Class 0: {n_majority} ({n_majority/len(X)*100:.1f}%)")
    print(f"Class 1: {n_minority} ({n_minority/len(X)*100:.1f}%)")
    print("⚠ Highly imbalanced!")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # WITHOUT class weights
    print(f"\n--- WITHOUT Class Weights ---")
    model_no_weights = LogisticRegression(random_state=42)
    model_no_weights.fit(X_train, y_train)
    y_pred_no_weights = model_no_weights.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred_no_weights):.4f}")
    print(f"Recall (Class 1): {recall_score(y_test, y_pred_no_weights):.4f}")
    print("Problem: High accuracy but misses minority class!")
    
    # WITH class weights (automatically balances)
    print(f"\n--- WITH Class Weights ---")
    model_balanced = LogisticRegression(class_weight='balanced', random_state=42)
    model_balanced.fit(X_train, y_train)
    y_pred_balanced = model_balanced.predict(X_test)
    
    print(f"Accuracy: {accuracy_score(y_test, y_pred_balanced):.4f}")
    print(f"Recall (Class 1): {recall_score(y_test, y_pred_balanced):.4f}")
    print("✓ Better at catching minority class!")
    
    print(f"\nclass_weight='balanced' automatically adjusts for imbalance")


# =============================================================================
# REGULARIZATION (L1, L2)
# =============================================================================

def regularization_example():
    """
    Using L1 (Lasso) and L2 (Ridge) regularization
    """
    print("\n" + "="*70)
    print("REGULARIZATION: PREVENTING OVERFITTING")
    print("="*70)
    
    # Create dataset with many features (some irrelevant)
    np.random.seed(42)
    n_samples = 100
    n_features = 20
    
    X = np.random.randn(n_samples, n_features)
    # Only first 5 features matter
    y = (X[:, 0] + X[:, 1] - X[:, 2] + X[:, 3] - X[:, 4] > 0).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    print(f"\nDataset: {n_samples} samples, {n_features} features")
    print(f"Only 5 features are actually relevant")
    
    # No regularization
    print(f"\n--- No Regularization ---")
    model_none = LogisticRegression(penalty=None, max_iter=1000)
    model_none.fit(X_train, y_train)
    print(f"Train accuracy: {model_none.score(X_train, y_train):.4f}")
    print(f"Test accuracy:  {model_none.score(X_test, y_test):.4f}")
    print(f"Non-zero coefficients: {np.sum(np.abs(model_none.coef_) > 0.01)}/{n_features}")
    
    # L2 Regularization (Ridge) - shrinks coefficients
    print(f"\n--- L2 Regularization (Ridge) ---")
    model_l2 = LogisticRegression(penalty='l2', C=1.0, max_iter=1000)
    model_l2.fit(X_train, y_train)
    print(f"Train accuracy: {model_l2.score(X_train, y_train):.4f}")
    print(f"Test accuracy:  {model_l2.score(X_test, y_test):.4f}")
    print(f"Non-zero coefficients: {np.sum(np.abs(model_l2.coef_) > 0.01)}/{n_features}")
    print("L2: Shrinks all coefficients")
    
    # L1 Regularization (Lasso) - feature selection
    print(f"\n--- L1 Regularization (Lasso) ---")
    model_l1 = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', max_iter=1000)
    model_l1.fit(X_train, y_train)
    print(f"Train accuracy: {model_l1.score(X_train, y_train):.4f}")
    print(f"Test accuracy:  {model_l1.score(X_test, y_test):.4f}")
    print(f"Non-zero coefficients: {np.sum(np.abs(model_l1.coef_) > 0.01)}/{n_features}")
    print("L1: Pushes some coefficients to exactly 0 (feature selection)")
    
    print(f"\nParameter C controls regularization strength:")
    print(f"  C=large (e.g., 10) → Less regularization")
    print(f"  C=small (e.g., 0.1) → More regularization")


# =============================================================================
# CROSS-VALIDATION
# =============================================================================

def cross_validation_example():
    """
    Using cross-validation for robust evaluation
    """
    print("\n" + "="*70)
    print("CROSS-VALIDATION FOR ROBUST EVALUATION")
    print("="*70)
    
    # Generate data
    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    print(f"\nDataset: {len(X)} samples")
    
    # 5-fold cross-validation
    model = LogisticRegression(max_iter=1000)
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    
    print(f"\n--- 5-Fold Cross-Validation ---")
    print(f"Fold scores: {scores}")
    print(f"Mean accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    
    print(f"\nCross-validation gives more reliable estimate than single train/test split")


# =============================================================================
# SKLEARN KEY PARAMETERS EXPLAINED
# =============================================================================

def sklearn_parameters_explained():
    """
    Explanation of important sklearn parameters
    """
    print("\n" + "="*70)
    print("SKLEARN LOGISTIC REGRESSION PARAMETERS")
    print("="*70)
    
    print("""
LogisticRegression(
    penalty='l2',           # 'l1', 'l2', 'elasticnet', or None
    C=1.0,                  # Inverse regularization strength (larger = less regularization)
    solver='lbfgs',         # Algorithm: 'lbfgs', 'liblinear', 'newton-cg', 'sag', 'saga'
    max_iter=100,           # Maximum iterations
    class_weight=None,      # 'balanced' for imbalanced data
    random_state=42         # For reproducibility
)

Key Methods:
------------
model.fit(X, y)                 # Train model
model.predict(X)                # Predict classes (0 or 1)
model.predict_proba(X)          # Predict probabilities
model.score(X, y)               # Calculate accuracy
model.coef_                     # Access coefficients
model.intercept_                # Access intercept

Common Parameters:
------------------
C (regularization):
  - C=10: Weak regularization (might overfit)
  - C=1: Default (balanced)
  - C=0.1: Strong regularization (simpler model)

class_weight:
  - None: No adjustment
  - 'balanced': Automatically adjust for class imbalance
  - {0: 1, 1: 5}: Custom weights (penalize class 1 errors 5x more)

solver:
  - 'lbfgs': Good default for L2
  - 'liblinear': Good for L1 and small datasets
  - 'saga': Good for large datasets and L1/L2
    """)


# =============================================================================
# RUN ALL EXAMPLES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("SKLEARN LOGISTIC REGRESSION - PRODUCTION READY")
    print("="*70)
    
    # Run examples
    basic_example()
    spam_detection_example()
    imbalanced_example()
    regularization_example()
    cross_validation_example()
    sklearn_parameters_explained()
    
    # Summary
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
✓ sklearn makes logistic regression simple and powerful
✓ Always scale features for better performance
✓ Use class_weight='balanced' for imbalanced data
✓ L1 regularization for feature selection
✓ L2 regularization to prevent overfitting
✓ Cross-validation for robust evaluation
✓ Check multiple metrics: accuracy, precision, recall, F1, ROC-AUC

This is production-ready code!
Next: Learn XAI to understand your model's decisions.
    """)
