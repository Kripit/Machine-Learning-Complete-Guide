"""
LOGISTIC REGRESSION - FROM SCRATCH
===================================

Building Logistic Regression from zero for binary classification!

Goal: Predict probability that y=1 (yes/spam/disease/etc.)
Method: Sigmoid function + Gradient Descent
"""

import numpy as np

class LogisticRegressionScratch:
    """
    Logistic Regression for binary classification
    
    Predicts: Probability between 0 and 1
    Uses: Sigmoid function to squash output
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        Initialize model
        
        Parameters:
        -----------
        learning_rate: How fast we learn (default: 0.01)
        n_iterations: Number of training steps (default: 1000)
        """
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None
        self.bias = None
        
    def sigmoid(self, z):
        """
        Sigmoid function: Converts any number to probability (0 to 1)
        
        Formula: σ(z) = 1 / (1 + e^(-z))
        
        Properties:
        - σ(0) = 0.5
        - σ(large positive) → 1
        - σ(large negative) → 0
        
        Numpy trick: Clip z to prevent overflow
        """
        # Clip z to prevent overflow in exp
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        """
        Train the model
        
        Parameters:
        -----------
        X: Features, shape (n_samples, n_features)
        y: Binary targets (0 or 1), shape (n_samples,)
        """
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient Descent
        for iteration in range(self.n_iter):
            
            # STEP 1: Linear combination
            # z = Xβ + β₀
            z = X.dot(self.weights) + self.bias
            
            # STEP 2: Apply sigmoid to get probabilities
            # ŷ = σ(z)
            y_pred = self.sigmoid(z)
            
            # STEP 3: Calculate gradients
            # ∇w = (1/n) X^T(ŷ - y)
            # ∇b = (1/n) Σ(ŷ - y)
            dw = (1 / n_samples) * X.T.dot(y_pred - y)
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # STEP 4: Update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            # Print progress
            if (iteration + 1) % 100 == 0:
                loss = self._log_loss(y, y_pred)
                print(f"Iteration {iteration + 1}/{self.n_iter} - Loss: {loss:.4f}")
        
        print("✓ Training complete!")
        return self
    
    def predict_proba(self, X):
        """
        Predict probabilities for class 1
        
        Returns: Array of probabilities (0 to 1)
        """
        z = X.dot(self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X, threshold=0.5):
        """
        Predict classes (0 or 1)
        
        Parameters:
        -----------
        X: Features to predict
        threshold: Decision threshold (default: 0.5)
        
        Returns: Binary predictions (0 or 1)
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
    
    def _log_loss(self, y_true, y_pred):
        """
        Calculate log loss (binary cross-entropy)
        
        Formula: -(1/n) Σ[y·log(ŷ) + (1-y)·log(1-ŷ)]
        
        Clip predictions to avoid log(0)
        """
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def score(self, X, y):
        """
        Calculate accuracy
        
        Accuracy = (correct predictions) / (total predictions)
        """
        predictions = self.predict(X)
        return np.mean(predictions == y)


# =============================================================================
# HELPER FUNCTIONS FOR EVALUATION
# =============================================================================

def calculate_metrics(y_true, y_pred):
    """
    Calculate all classification metrics
    
    Returns: Dictionary with accuracy, precision, recall, F1
    """
    # Confusion matrix components
    tp = np.sum((y_true == 1) & (y_pred == 1))  # True Positives
    tn = np.sum((y_true == 0) & (y_pred == 0))  # True Negatives
    fp = np.sum((y_true == 0) & (y_pred == 1))  # False Positives
    fn = np.sum((y_true == 1) & (y_pred == 0))  # False Negatives
    
    # Metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn}
    }


# =============================================================================
# EXAMPLE 1: Simple Binary Classification
# =============================================================================

def example_simple():
    print("\n" + "="*70)
    print("EXAMPLE 1: SIMPLE BINARY CLASSIFICATION")
    print("="*70)
    
    # Generate simple dataset
    # Class 0: Points around (2, 2)
    # Class 1: Points around (4, 4)
    np.random.seed(42)
    
    n_per_class = 50
    
    # Class 0
    X_class0 = np.random.randn(n_per_class, 2) + [2, 2]
    y_class0 = np.zeros(n_per_class)
    
    # Class 1
    X_class1 = np.random.randn(n_per_class, 2) + [4, 4]
    y_class1 = np.ones(n_per_class)
    
    # Combine
    X = np.vstack([X_class0, X_class1])
    y = np.concatenate([y_class0, y_class1])
    
    print(f"\nDataset: {len(X)} samples")
    print(f"Class 0: {np.sum(y==0)} samples")
    print(f"Class 1: {np.sum(y==1)} samples")
    print(f"Features: 2 (x1, x2)")
    
    # Train model
    model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=500)
    model.fit(X, y)
    
    # Make predictions
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    
    # Evaluate
    metrics = calculate_metrics(y, y_pred)
    
    print(f"\n--- Model Performance ---")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    
    print(f"\n--- Confusion Matrix ---")
    cm = metrics['confusion_matrix']
    print(f"True Negatives:  {cm['TN']}")
    print(f"False Positives: {cm['FP']}")
    print(f"False Negatives: {cm['FN']}")
    print(f"True Positives:  {cm['TP']}")
    
    # Show some predictions
    print(f"\n--- Sample Predictions ---")
    print(f"{'Features':<20} {'Actual':<10} {'Predicted':<10} {'Probability':<15}")
    print("-" * 55)
    for i in range(5):
        print(f"{str(X[i]):<20} {int(y[i]):<10} {y_pred[i]:<10} {y_proba[i]:.4f}")


# =============================================================================
# EXAMPLE 2: Medical Diagnosis
# =============================================================================

def example_medical():
    print("\n" + "="*70)
    print("EXAMPLE 2: MEDICAL DIAGNOSIS (DISEASE DETECTION)")
    print("="*70)
    
    # Simulate medical data
    # Features: Age, Blood Pressure, Cholesterol
    # Target: Disease (0=Healthy, 1=Disease)
    
    np.random.seed(42)
    n_samples = 200
    
    # Healthy patients (class 0)
    n_healthy = 140
    age_healthy = np.random.normal(40, 10, n_healthy)
    bp_healthy = np.random.normal(120, 10, n_healthy)
    chol_healthy = np.random.normal(180, 20, n_healthy)
    
    # Disease patients (class 1)
    n_disease = 60
    age_disease = np.random.normal(55, 10, n_disease)
    bp_disease = np.random.normal(145, 15, n_disease)
    chol_disease = np.random.normal(220, 25, n_disease)
    
    # Combine
    X = np.vstack([
        np.column_stack([age_healthy, bp_healthy, chol_healthy]),
        np.column_stack([age_disease, bp_disease, chol_disease])
    ])
    y = np.concatenate([np.zeros(n_healthy), np.ones(n_disease)])
    
    print(f"\nDataset: {n_samples} patients")
    print(f"Healthy: {n_healthy} ({n_healthy/n_samples*100:.1f}%)")
    print(f"Disease: {n_disease} ({n_disease/n_samples*100:.1f}%)")
    print(f"Features: Age, Blood Pressure, Cholesterol")
    
    # Split train/test
    split_idx = int(0.8 * n_samples)
    indices = np.random.permutation(n_samples)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    print(f"\nTrain set: {len(X_train)} patients")
    print(f"Test set: {len(X_test)} patients")
    
    # Train model
    model = LogisticRegressionScratch(learning_rate=0.001, n_iterations=1000)
    model.fit(X_train, y_train)
    
    # Show learned equation
    print(f"\n--- Learned Model ---")
    print(f"Disease Probability = σ({model.bias:.4f} + "
          f"{model.weights[0]:.4f}×Age + "
          f"{model.weights[1]:.4f}×BP + "
          f"{model.weights[2]:.4f}×Cholesterol)")
    
    # Evaluate on train
    print(f"\n--- TRAINING SET ---")
    y_train_pred = model.predict(X_train)
    train_metrics = calculate_metrics(y_train, y_train_pred)
    print(f"Accuracy:  {train_metrics['accuracy']:.4f}")
    print(f"Precision: {train_metrics['precision']:.4f} (Of predicted disease, how many correct)")
    print(f"Recall:    {train_metrics['recall']:.4f} (Of actual disease, how many caught)")
    print(f"F1-Score:  {train_metrics['f1']:.4f}")
    
    # Evaluate on test
    print(f"\n--- TEST SET ---")
    y_test_pred = model.predict(X_test)
    test_metrics = calculate_metrics(y_test, y_test_pred)
    print(f"Accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1-Score:  {test_metrics['f1']:.4f}")
    
    # Example prediction
    print(f"\n--- Example: New Patient ---")
    new_patient = np.array([[60, 150, 230]])  # Age=60, BP=150, Cholesterol=230
    probability = model.predict_proba(new_patient)[0]
    prediction = model.predict(new_patient)[0]
    
    print(f"Patient: Age=60, BP=150, Cholesterol=230")
    print(f"Disease Probability: {probability:.2%}")
    print(f"Prediction: {'Disease' if prediction == 1 else 'Healthy'}")
    
    if probability > 0.8:
        print("⚠ High risk! Recommend immediate checkup")
    elif probability > 0.5:
        print("⚠ Moderate risk. Monitor closely")
    else:
        print("✓ Low risk")


# =============================================================================
# EXAMPLE 3: Understanding Sigmoid
# =============================================================================

def explain_sigmoid():
    print("\n" + "="*70)
    print("UNDERSTANDING THE SIGMOID FUNCTION")
    print("="*70)
    
    model = LogisticRegressionScratch()
    
    print("\nThe sigmoid function converts any number to probability (0-1):")
    print("\nσ(z) = 1 / (1 + e^(-z))")
    
    print(f"\n{'z':<10} {'σ(z)':<15} {'Interpretation'}")
    print("-" * 50)
    
    test_values = [-10, -5, -2, -1, 0, 1, 2, 5, 10]
    for z in test_values:
        sig = model.sigmoid(z)
        if sig < 0.3:
            interp = "Strongly class 0"
        elif sig < 0.45:
            interp = "Probably class 0"
        elif sig < 0.55:
            interp = "Uncertain"
        elif sig < 0.7:
            interp = "Probably class 1"
        else:
            interp = "Strongly class 1"
        
        print(f"{z:<10} {sig:<15.4f} {interp}")
    
    print(f"\nKey points:")
    print(f"- z=0 → probability=0.5 (decision boundary)")
    print(f"- Positive z → probability > 0.5 → predict class 1")
    print(f"- Negative z → probability < 0.5 → predict class 0")


# =============================================================================
# RUN ALL EXAMPLES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("LOGISTIC REGRESSION FROM SCRATCH - COMPLETE DEMO")
    print("="*70)
    
    # Run examples
    explain_sigmoid()
    example_simple()
    example_medical()
    
    # Summary
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
✓ Logistic Regression predicts probabilities (0 to 1)
✓ Uses sigmoid function: σ(z) = 1/(1 + e^(-z))
✓ Training minimizes log loss (cross-entropy)
✓ Decision threshold (usually 0.5) converts probability to class
✓ Evaluate with: accuracy, precision, recall, F1-score
✓ Perfect for binary classification problems

Now you understand how it works!
Next: Let's use sklearn for production code.
    """)
