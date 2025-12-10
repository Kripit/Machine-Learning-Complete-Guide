"""
LINEAR REGRESSION - USING SKLEARN (PRODUCTION READY)
=====================================================

Now we use sklearn - the industry standard library.
This is what you'll use in real projects!

Why sklearn?
- Battle-tested and reliable
- Optimized (C/Fortran backend - super fast!)
- Consistent API across all algorithms
- Many built-in utilities
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# =============================================================================
# BASIC USAGE
# =============================================================================

def basic_example():
    """
    Simplest possible sklearn linear regression example
    """
    print("\n" + "="*70)
    print("BASIC SKLEARN LINEAR REGRESSION")
    print("="*70)
    
    # Sample data
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])  # y = 2*x
    
    print(f"\nData: {len(X)} samples")
    print(f"X: {X.flatten()}")
    print(f"y: {y}")
    
    # Create model
    model = LinearRegression()
    
    # Train model (this is where learning happens!)
    model.fit(X, y)
    
    # Get learned parameters
    print(f"\n--- Learned Parameters ---")
    print(f"Intercept (β₀): {model.intercept_:.4f}")
    print(f"Coefficient (β₁): {model.coef_[0]:.4f}")
    print(f"\nEquation: y = {model.intercept_:.2f} + {model.coef_[0]:.2f}×x")
    
    # Make predictions
    predictions = model.predict(X)
    print(f"\n--- Predictions ---")
    print(f"Predicted: {predictions}")
    
    # Evaluate
    r2 = model.score(X, y)
    print(f"\nR² Score: {r2:.4f}")


# =============================================================================
# COMPLETE WORKFLOW
# =============================================================================

def complete_example():
    """
    Complete ML workflow with train/test split and evaluation
    """
    print("\n" + "="*70)
    print("COMPLETE SKLEARN WORKFLOW")
    print("="*70)
    
    # Generate synthetic data
    # Predicting house prices from [size, bedrooms, age]
    np.random.seed(42)
    n_samples = 200
    
    # Features
    size = np.random.randint(500, 3000, n_samples)  # sqft
    bedrooms = np.random.randint(1, 6, n_samples)
    age = np.random.randint(0, 50, n_samples)  # years
    
    X = np.column_stack([size, bedrooms, age])
    
    # Target: price = 50000 + 100*size + 20000*bedrooms - 500*age + noise
    y = (50000 + 100*size + 20000*bedrooms - 500*age + 
         np.random.randn(n_samples)*10000)
    
    print(f"\nDataset: {n_samples} houses")
    print(f"Features: [Size (sqft), Bedrooms, Age (years)]")
    print(f"Target: Price ($)")
    
    # STEP 1: Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # STEP 2: Create and train model
    print("\nTraining model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("✓ Training complete!")
    
    # STEP 3: View learned parameters
    print(f"\n--- Learned Equation ---")
    print(f"Price = {model.intercept_:.2f} + "
          f"{model.coef_[0]:.2f}×Size + "
          f"{model.coef_[1]:.2f}×Bedrooms + "
          f"{model.coef_[2]:.2f}×Age")
    
    print(f"\n--- Parameter Interpretation ---")
    print(f"Base price: ${model.intercept_:,.2f}")
    print(f"Price per sqft: ${model.coef_[0]:.2f}")
    print(f"Price per bedroom: ${model.coef_[1]:,.2f}")
    print(f"Price decrease per year of age: ${abs(model.coef_[2]):,.2f}")
    
    # STEP 4: Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # STEP 5: Evaluate performance
    print(f"\n--- Model Performance ---")
    
    # Training metrics
    train_mse = mean_squared_error(y_train, y_train_pred)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    print(f"\nTRAINING SET:")
    print(f"  MSE:  ${train_mse:,.2f}")
    print(f"  RMSE: ${train_rmse:,.2f}")
    print(f"  MAE:  ${train_mae:,.2f}")
    print(f"  R²:   {train_r2:.4f}")
    
    # Test metrics
    test_mse = mean_squared_error(y_test, y_test_pred)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print(f"\nTEST SET:")
    print(f"  MSE:  ${test_mse:,.2f}")
    print(f"  RMSE: ${test_rmse:,.2f}")
    print(f"  MAE:  ${test_mae:,.2f}")
    print(f"  R²:   {test_r2:.4f}")
    
    # Check for overfitting
    r2_diff = train_r2 - test_r2
    print(f"\nR² difference: {r2_diff:.4f}")
    if r2_diff < 0.05:
        print("✓ Model generalizes well!")
    else:
        print("⚠ Warning: Possible overfitting")
    
    # STEP 6: Make prediction for new house
    print(f"\n--- Example Prediction ---")
    new_house = np.array([[2000, 3, 10]])  # 2000 sqft, 3 bedrooms, 10 years old
    predicted_price = model.predict(new_house)[0]
    print(f"House: 2000 sqft, 3 bedrooms, 10 years old")
    print(f"Predicted Price: ${predicted_price:,.2f}")


# =============================================================================
# FEATURE SCALING EXAMPLE
# =============================================================================

def scaling_example():
    """
    When and why to scale features
    
    Scaling is NOT required for linear regression mathematically,
    but it can help with:
    1. Comparing coefficient magnitudes
    2. Faster convergence in gradient descent
    3. Numerical stability
    """
    print("\n" + "="*70)
    print("FEATURE SCALING EXAMPLE")
    print("="*70)
    
    # Create data with different scales
    np.random.seed(42)
    n_samples = 100
    
    # Feature 1: Income (scale: 20,000 to 150,000)
    income = np.random.uniform(20000, 150000, n_samples)
    # Feature 2: Age (scale: 20 to 65)
    age = np.random.uniform(20, 65, n_samples)
    
    X = np.column_stack([income, age])
    
    # Target: Some combination
    y = 0.5*income + 1000*age + np.random.randn(n_samples)*5000
    
    print(f"\nFeatures have very different scales:")
    print(f"Income: {income.min():.0f} to {income.max():.0f}")
    print(f"Age: {age.min():.1f} to {age.max():.1f}")
    
    # WITHOUT SCALING
    print(f"\n--- WITHOUT Scaling ---")
    model_unscaled = LinearRegression()
    model_unscaled.fit(X, y)
    print(f"Coefficients: {model_unscaled.coef_}")
    print(f"Hard to compare! Income coefficient is tiny, age coefficient is large")
    
    # WITH SCALING
    print(f"\n--- WITH Scaling ---")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model_scaled = LinearRegression()
    model_scaled.fit(X_scaled, y)
    print(f"Coefficients: {model_scaled.coef_}")
    print(f"Now we can compare: Both features on same scale!")
    print(f"\nFeature importance (absolute coefficients):")
    print(f"Income: {abs(model_scaled.coef_[0]):,.2f}")
    print(f"Age: {abs(model_scaled.coef_[1]):,.2f}")
    
    if abs(model_scaled.coef_[0]) > abs(model_scaled.coef_[1]):
        print("→ Income is more important")
    else:
        print("→ Age is more important")


# =============================================================================
# MODEL PERSISTENCE (SAVE/LOAD)
# =============================================================================

def save_load_example():
    """
    How to save and load trained models for production
    """
    print("\n" + "="*70)
    print("SAVING AND LOADING MODELS")
    print("="*70)
    
    import joblib
    
    # Train a simple model
    X = np.array([[1], [2], [3], [4]])
    y = np.array([2, 4, 6, 8])
    
    model = LinearRegression()
    model.fit(X, y)
    print("\n✓ Model trained")
    
    # Save model
    joblib.dump(model, 'linear_model.pkl')
    print("✓ Model saved as 'linear_model.pkl'")
    
    # Load model
    loaded_model = joblib.load('linear_model.pkl')
    print("✓ Model loaded from file")
    
    # Use loaded model
    prediction = loaded_model.predict([[5]])
    print(f"\nPrediction with loaded model: {prediction[0]:.2f}")
    print("\nIn production, you would:")
    print("1. Train model on development machine")
    print("2. Save model file")
    print("3. Deploy model file to production server")
    print("4. Load model in production API")


# =============================================================================
# SKLEARN KEY METHODS EXPLAINED
# =============================================================================

def sklearn_methods_explained():
    """
    Explanation of key sklearn methods
    """
    print("\n" + "="*70)
    print("SKLEARN KEY METHODS")
    print("="*70)
    
    print("""
model = LinearRegression()
    Creates a new linear regression model
    
model.fit(X, y)
    Train the model on data
    X = features (2D array), y = targets (1D array)
    This is where learning happens!
    
model.predict(X)
    Make predictions on new data
    Returns predicted values
    
model.score(X, y)
    Calculate R² score
    Returns a number from 0 to 1 (higher is better)
    
model.coef_
    Access learned coefficients (β₁, β₂, ...)
    One coefficient per feature
    
model.intercept_
    Access learned intercept (β₀)
    
--- Useful sklearn utilities ---

train_test_split(X, y, test_size=0.2)
    Split data into train and test sets
    test_size=0.2 means 20% for testing
    
mean_squared_error(y_true, y_pred)
    Calculate MSE
    
r2_score(y_true, y_pred)
    Calculate R² score
    
StandardScaler()
    Scale features to have mean=0, std=1
    Use: scaler.fit_transform(X)
    """)


# =============================================================================
# RUN ALL EXAMPLES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("SKLEARN LINEAR REGRESSION - PRODUCTION READY")
    print("="*70)
    
    # Run examples
    basic_example()
    complete_example()
    scaling_example()
    save_load_example()
    sklearn_methods_explained()
    
    # Summary
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
✓ sklearn makes linear regression simple and fast
✓ Basic usage: model.fit(X, y) then model.predict(X)
✓ Always split data into train and test sets
✓ Use multiple metrics to evaluate (MSE, RMSE, MAE, R²)
✓ Scale features when comparing coefficient magnitudes
✓ Save models with joblib for production deployment

This is what you'll use in real projects!
Next: Learn XAI to understand and explain your model.
    """)
