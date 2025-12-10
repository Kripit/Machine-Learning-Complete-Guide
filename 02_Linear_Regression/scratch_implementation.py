"""
LINEAR REGRESSION - FROM SCRATCH
=================================

Building Linear Regression from zero using only numpy.
Every line explained clearly!
"""

import numpy as np

class LinearRegressionScratch:
    """
    Linear Regression implemented from scratch
    
    Goal: Find best line through data
    Method: Gradient Descent
    """
    
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        Initialize model
        
        Parameters:
        -----------
        learning_rate (α): How big our learning steps are (default: 0.01)
        n_iterations: How many times to update weights (default: 1000)
        """
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.weights = None  # β₁, β₂, ... (one for each feature)
        self.bias = None     # β₀ (intercept)
        
    def fit(self, X, y):
        """
        Train the model (learn from data)
        
        Parameters:
        -----------
        X: Features, shape (n_samples, n_features)
           Example: [[1000, 2], [1500, 3], ...] for [size, bedrooms]
        y: Target values, shape (n_samples,)
           Example: [150000, 200000, ...] for prices
        """
        # Get dimensions
        n_samples, n_features = X.shape
        
        # Initialize parameters to zero
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # GRADIENT DESCENT: Learn step by step
        for iteration in range(self.n_iter):
            
            # STEP 1: Make predictions with current weights
            # Formula: ŷ = Xβ + β₀
            y_pred = X.dot(self.weights) + self.bias
            
            # STEP 2: Calculate error
            # Error = predicted - actual
            error = y_pred - y
            
            # STEP 3: Calculate gradients (how to improve)
            # Gradient for weights: (2/n) × Xᵀ × error
            dw = (2 / n_samples) * X.T.dot(error)
            # Gradient for bias: (2/n) × sum(error)
            db = (2 / n_samples) * np.sum(error)
            
            # STEP 4: Update weights (move toward better solution)
            # New weight = old weight - learning_rate × gradient
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            # Print progress every 100 iterations
            if (iteration + 1) % 100 == 0:
                mse = np.mean(error ** 2)
                print(f"Iteration {iteration + 1}/{self.n_iter} - MSE: {mse:.4f}")
        
        print("✓ Training complete!")
        return self
    
    def predict(self, X):
        """
        Make predictions on new data
        
        Parameters:
        -----------
        X: Features, shape (n_samples, n_features)
        
        Returns:
        --------
        predictions: shape (n_samples,)
        
        Formula: ŷ = β₀ + β₁x₁ + β₂x₂ + ...
        In code: ŷ = bias + X.dot(weights)
        """
        return X.dot(self.weights) + self.bias
    
    def score(self, X, y):
        """
        Calculate R² score (how good is our model)
        
        R² = 1 - (sum of squared errors / total variance)
        R² = 1 means perfect predictions
        R² = 0 means no better than predicting average
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)  # Sum of squared residuals
        ss_tot = np.sum((y - np.mean(y)) ** 2)  # Total sum of squares
        r2 = 1 - (ss_res / ss_tot)
        return r2


# =============================================================================
# EXAMPLE 1: Simple Linear Regression (1 feature)
# =============================================================================

def example_simple():
    print("\n" + "="*70)
    print("EXAMPLE 1: PREDICTING HOUSE PRICE FROM SIZE")
    print("="*70)
    
    # Create sample data
    # True relationship: price = 50 + 100*size + small_noise
    np.random.seed(42)
    X = np.array([[10], [20], [30], [40], [50], [60], [70], [80], [90], [100]])  # sizes
    y = np.array([150, 250, 350, 450, 550, 650, 750, 850, 950, 1050])  # prices (in thousands)
    
    print(f"\nDataset: {len(X)} houses")
    print(f"Features: Size (in 100s sqft)")
    print(f"Target: Price (in $1000s)")
    print(f"\nFirst 3 samples:")
    print(f"  Size: {X[:3].flatten()}")
    print(f"  Price: {y[:3]}")
    
    # Create and train model
    model = LinearRegressionScratch(learning_rate=0.01, n_iterations=500)
    model.fit(X, y)
    
    # Show learned parameters
    print(f"\n--- Learned Equation ---")
    print(f"Price = {model.bias:.2f} + {model.weights[0]:.2f} × Size")
    print(f"\nInterpretation:")
    print(f"  Base price: ${model.bias:.2f}k")
    print(f"  Price per unit size: ${model.weights[0]:.2f}k")
    
    # Make predictions
    predictions = model.predict(X)
    print(f"\n--- Predictions vs Actual ---")
    print(f"{'Size':<10} {'Actual':<15} {'Predicted':<15} {'Error':<10}")
    print("-" * 50)
    for i in range(min(5, len(X))):
        print(f"{X[i][0]:<10.0f} {y[i]:<15.0f} {predictions[i]:<15.2f} {abs(y[i]-predictions[i]):<10.2f}")
    
    # Calculate R² score
    r2 = model.score(X, y)
    print(f"\nR² Score: {r2:.4f}")
    print(f"Model explains {r2*100:.2f}% of variance in price")


# =============================================================================
# EXAMPLE 2: Multiple Linear Regression (multiple features)
# =============================================================================

def example_multiple():
    print("\n" + "="*70)
    print("EXAMPLE 2: PREDICTING SALARY FROM MULTIPLE FACTORS")
    print("="*70)
    
    # Create dataset
    # True equation: Salary = 20 + 0.5*Age + 1*Experience + 3*Education + noise
    np.random.seed(42)
    n_samples = 100
    
    # Generate features
    age = np.random.randint(25, 60, n_samples)
    experience = np.random.randint(0, 35, n_samples)
    education = np.random.choice([12, 16, 20], n_samples)  # years of education
    
    X = np.column_stack([age, experience, education])
    
    # Generate target (salary in $1000s)
    y = 20 + 0.5*age + 1*experience + 3*education + np.random.randn(n_samples)*5
    
    print(f"\nDataset: {n_samples} employees")
    print(f"Features: Age, Experience (years), Education (years)")
    print(f"Target: Salary (in $1000s)")
    
    print(f"\nTrue equation:")
    print(f"  Salary = 20 + 0.5×Age + 1×Experience + 3×Education")
    
    # Split into train and test (80-20 split)
    split_idx = int(0.8 * n_samples)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\nTrain size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")
    
    # Train model
    model = LinearRegressionScratch(learning_rate=0.0001, n_iterations=1000)
    model.fit(X_train, y_train)
    
    # Show learned equation
    print(f"\n--- Learned Equation ---")
    print(f"Salary = {model.bias:.2f} + {model.weights[0]:.2f}×Age + "
          f"{model.weights[1]:.2f}×Experience + {model.weights[2]:.2f}×Education")
    
    # Compare with true equation
    print(f"\nComparison with true equation:")
    print(f"{'Parameter':<15} {'True':<10} {'Learned':<10}")
    print("-" * 35)
    print(f"{'Bias':<15} {20:<10.2f} {model.bias:<10.2f}")
    print(f"{'Age':<15} {0.5:<10.2f} {model.weights[0]:<10.2f}")
    print(f"{'Experience':<15} {1.0:<10.2f} {model.weights[1]:<10.2f}")
    print(f"{'Education':<15} {3.0:<10.2f} {model.weights[2]:<10.2f}")
    
    # Evaluate on train and test
    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)
    
    print(f"\n--- Model Performance ---")
    print(f"Train R²: {train_r2:.4f}")
    print(f"Test R²:  {test_r2:.4f}")
    
    if train_r2 - test_r2 < 0.05:
        print("✓ Model generalizes well!")
    else:
        print("⚠ Warning: Possible overfitting")
    
    # Make prediction for a new person
    print(f"\n--- Example Prediction ---")
    new_person = np.array([[35, 10, 16]])  # Age=35, Experience=10, Education=16
    predicted_salary = model.predict(new_person)[0]
    print(f"Person: Age=35, Experience=10 years, Education=16 years")
    print(f"Predicted Salary: ${predicted_salary:.2f}k (${predicted_salary*1000:.0f})")


# =============================================================================
# HELPER: Calculate all metrics
# =============================================================================

def calculate_metrics(y_true, y_pred):
    """
    Calculate all common regression metrics
    
    Parameters:
    -----------
    y_true: Actual values
    y_pred: Predicted values
    
    Returns:
    --------
    Dictionary with MSE, RMSE, MAE, R²
    """
    # MSE: Mean Squared Error
    mse = np.mean((y_true - y_pred) ** 2)
    
    # RMSE: Root Mean Squared Error
    rmse = np.sqrt(mse)
    
    # MAE: Mean Absolute Error
    mae = np.mean(np.abs(y_true - y_pred))
    
    # R²: Coefficient of Determination
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2
    }


# =============================================================================
# RUN EXAMPLES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("LINEAR REGRESSION FROM SCRATCH - COMPLETE DEMO")
    print("="*70)
    
    # Run both examples
    example_simple()
    example_multiple()
    
    # Summary
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
✓ Linear Regression finds best line through data
✓ Uses Gradient Descent to minimize error
✓ Formula: ŷ = β₀ + β₁x₁ + β₂x₂ + ...
✓ Learning rate controls how fast we learn
✓ More iterations usually means better fit
✓ R² tells us how good our predictions are

Now you understand how it works under the hood!
Next: Let's use sklearn for production code.
    """)
