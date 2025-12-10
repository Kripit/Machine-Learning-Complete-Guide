"""
EXPLAINABLE AI (XAI) FOR LINEAR REGRESSION
===========================================

"If you can't explain it, you can't trust it"

What is XAI?
------------
XAI = Explainable AI = Understanding WHY a model makes predictions

Why XAI matters:
1. Build trust with users and stakeholders
2. Debug model errors
3. Meet legal/regulatory requirements
4. Make better business decisions
5. Detect bias in models

For Linear Regression, we'll learn:
1. Feature importance from coefficients
2. Prediction decomposition
3. SHAP values (advanced method)
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import shap  # pip install shap

# =============================================================================
# TECHNIQUE 1: COEFFICIENT-BASED EXPLANATION
# =============================================================================

def explain_coefficients():
    """
    The simplest XAI: Just look at the coefficients!
    
    For linear regression, coefficients directly show feature importance
    """
    print("\n" + "="*70)
    print("TECHNIQUE 1: COEFFICIENT-BASED EXPLANATION")
    print("="*70)
    
    # Sample data: Predicting house price
    np.random.seed(42)
    n = 100
    
    size = np.random.randint(500, 3000, n)
    bedrooms = np.random.randint(1, 6, n)
    age = np.random.randint(0, 50, n)
    
    X = np.column_stack([size, bedrooms, age])
    feature_names = ['Size (sqft)', 'Bedrooms', 'Age (years)']
    
    # True price = 50000 + 150*size + 30000*bedrooms - 800*age
    y = 50000 + 150*size + 30000*bedrooms - 800*age + np.random.randn(n)*10000
    
    # IMPORTANT: Scale features for fair comparison!
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model = LinearRegression()
    model.fit(X_scaled, y)
    
    print(f"\n--- Learned Coefficients (on scaled features) ---")
    for name, coef in zip(feature_names, model.coef_):
        direction = "increases" if coef > 0 else "decreases"
        print(f"\n{name}:")
        print(f"  Coefficient: {coef:+,.2f}")
        print(f"  Impact: When this feature increases by 1 std dev,")
        print(f"          price {direction} by ${abs(coef):,.2f}")
    
    # Feature importance ranking
    print(f"\n--- Feature Importance Ranking ---")
    importance = sorted(zip(feature_names, np.abs(model.coef_)), 
                       key=lambda x: x[1], reverse=True)
    for i, (name, imp) in enumerate(importance, 1):
        print(f"{i}. {name}: {imp:,.2f}")
    
    print(f"\nInterpretation:")
    print(f"  Most important: {importance[0][0]}")
    print(f"  Least important: {importance[-1][0]}")


# =============================================================================
# TECHNIQUE 2: PREDICTION DECOMPOSITION
# =============================================================================

def explain_single_prediction():
    """
    Break down ONE prediction to show contribution of each feature
    
    This answers: "Why did the model predict THIS value for THIS sample?"
    """
    print("\n" + "="*70)
    print("TECHNIQUE 2: PREDICTION DECOMPOSITION")
    print("="*70)
    
    # Simple example
    np.random.seed(42)
    
    # Features: [Size, Bedrooms, Age]
    X = np.array([[2000, 3, 10],
                  [1500, 2, 5],
                  [2500, 4, 20]])
    
    feature_names = ['Size', 'Bedrooms', 'Age']
    
    # Target: Price
    y = np.array([300000, 250000, 320000])
    
    # Train model
    model = LinearRegression()
    model.fit(X, y)
    
    # Pick a sample to explain
    sample = X[0]  # First house: 2000 sqft, 3 bedrooms, 10 years old
    prediction = model.predict([sample])[0]
    actual = y[0]
    
    print(f"\n--- Explaining Prediction for House #1 ---")
    print(f"Features: Size={sample[0]}, Bedrooms={sample[1]}, Age={sample[2]}")
    print(f"Actual Price: ${actual:,.0f}")
    print(f"Predicted Price: ${prediction:,.0f}")
    print(f"Error: ${abs(actual - prediction):,.0f}")
    
    # Decompose prediction
    print(f"\n--- Prediction Breakdown ---")
    print(f"Base value (intercept): ${model.intercept_:,.2f}")
    
    total = model.intercept_
    for name, feature_val, coef in zip(feature_names, sample, model.coef_):
        contribution = coef * feature_val
        total += contribution
        print(f"{name}: {feature_val} × ${coef:.2f} = ${contribution:,.2f}")
    
    print(f"\nTotal: ${total:,.2f}")
    print(f"(Matches prediction: {np.isclose(total, prediction)})")
    
    print(f"\n--- Key Insights ---")
    # Find biggest contributor
    contributions = model.coef_ * sample
    max_idx = np.argmax(np.abs(contributions))
    print(f"Biggest impact: {feature_names[max_idx]} (${contributions[max_idx]:,.2f})")


# =============================================================================
# TECHNIQUE 3: SHAP VALUES (ADVANCED)
# =============================================================================

def explain_with_shap():
    """
    SHAP = SHapley Additive exPlanations
    
    Based on game theory, SHAP gives the "fair" contribution of each feature.
    
    For linear models, SHAP values are simple:
    SHAP = coefficient × (feature_value - feature_mean)
    
    But SHAP framework works for ANY model (trees, neural nets, etc.)
    """
    print("\n" + "="*70)
    print("TECHNIQUE 3: SHAP VALUES")
    print("="*70)
    
    # Create dataset
    np.random.seed(42)
    n = 200
    
    size = np.random.randint(500, 3000, n)
    bedrooms = np.random.randint(1, 6, n)
    age = np.random.randint(0, 50, n)
    
    X = np.column_stack([size, bedrooms, age])
    feature_names = ['Size', 'Bedrooms', 'Age']
    
    y = 50000 + 150*size + 30000*bedrooms - 800*age + np.random.randn(n)*10000
    
    # Train model
    model = LinearRegression()
    model.fit(X, y)
    
    print("\n--- SHAP Explanation ---")
    print("\nSHAP tells us:")
    print("For each prediction, how much did each feature contribute")
    print("compared to the average prediction?")
    
    # Create SHAP explainer
    explainer = shap.LinearExplainer(model, X)
    shap_values = explainer.shap_values(X)
    
    print(f"\nSHAP values calculated for {len(X)} samples")
    print(f"Shape: {shap_values.shape}")
    
    # Explain first sample
    print(f"\n--- Example: First House ---")
    print(f"Features: Size={X[0,0]:.0f}, Bedrooms={X[0,1]:.0f}, Age={X[0,2]:.0f}")
    print(f"Prediction: ${model.predict([X[0]])[0]:,.0f}")
    print(f"Average prediction: ${model.predict(X).mean():,.0f}")
    
    print(f"\nSHAP values (contribution to difference from average):")
    for name, shap_val in zip(feature_names, shap_values[0]):
        direction = "increases" if shap_val > 0 else "decreases"
        print(f"  {name}: ${shap_val:+,.2f} ({direction} prediction)")
    
    # Global feature importance
    print(f"\n--- Global Feature Importance (Average |SHAP|) ---")
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = sorted(zip(feature_names, mean_abs_shap), 
                       key=lambda x: x[1], reverse=True)
    for i, (name, imp) in enumerate(importance, 1):
        print(f"{i}. {name}: ${imp:,.2f}")


# =============================================================================
# TECHNIQUE 4: WHAT-IF ANALYSIS
# =============================================================================

def what_if_analysis():
    """
    Answer questions like:
    "What if we increase bedrooms from 2 to 3?"
    "How much does adding 500 sqft increase price?"
    """
    print("\n" + "="*70)
    print("TECHNIQUE 4: WHAT-IF ANALYSIS")
    print("="*70)
    
    # Train simple model
    np.random.seed(42)
    n = 100
    
    size = np.random.randint(1000, 3000, n)
    bedrooms = np.random.randint(2, 5, n)
    X = np.column_stack([size, bedrooms])
    
    y = 100000 + 100*size + 50000*bedrooms + np.random.randn(n)*10000
    
    model = LinearRegression()
    model.fit(X, y)
    
    print(f"\nModel equation:")
    print(f"Price = ${model.intercept_:,.0f} + "
          f"${model.coef_[0]:.2f}×Size + "
          f"${model.coef_[1]:,.0f}×Bedrooms")
    
    # Base scenario
    base_house = np.array([[2000, 3]])
    base_price = model.predict(base_house)[0]
    
    print(f"\n--- Base Scenario ---")
    print(f"House: 2000 sqft, 3 bedrooms")
    print(f"Predicted Price: ${base_price:,.0f}")
    
    # What-if: Add 500 sqft
    print(f"\n--- What if: Add 500 sqft? ---")
    new_house_1 = np.array([[2500, 3]])
    new_price_1 = model.predict(new_house_1)[0]
    difference_1 = new_price_1 - base_price
    print(f"House: 2500 sqft, 3 bedrooms")
    print(f"Predicted Price: ${new_price_1:,.0f}")
    print(f"Price increase: ${difference_1:,.0f}")
    print(f"Per sqft added: ${difference_1/500:.2f}")
    
    # What-if: Add 1 bedroom
    print(f"\n--- What if: Add 1 bedroom? ---")
    new_house_2 = np.array([[2000, 4]])
    new_price_2 = model.predict(new_house_2)[0]
    difference_2 = new_price_2 - base_price
    print(f"House: 2000 sqft, 4 bedrooms")
    print(f"Predicted Price: ${new_price_2:,.0f}")
    print(f"Price increase: ${difference_2:,.0f}")
    
    # What-if: Both changes
    print(f"\n--- What if: Add 500 sqft AND 1 bedroom? ---")
    new_house_3 = np.array([[2500, 4]])
    new_price_3 = model.predict(new_house_3)[0]
    difference_3 = new_price_3 - base_price
    print(f"House: 2500 sqft, 4 bedrooms")
    print(f"Predicted Price: ${new_price_3:,.0f}")
    print(f"Price increase: ${difference_3:,.0f}")


# =============================================================================
# XAI SUMMARY
# =============================================================================

def xai_summary():
    """
    Summary of when to use each XAI technique
    """
    print("\n" + "="*70)
    print("XAI TECHNIQUES SUMMARY")
    print("="*70)
    
    print("""
TECHNIQUE 1: Coefficient Analysis
  When: Quick global understanding
  Shows: Which features matter most overall
  Limitation: Need scaled features for fair comparison
  
TECHNIQUE 2: Prediction Decomposition
  When: Explaining one specific prediction
  Shows: How each feature contributed to THIS prediction
  Limitation: Only for linear models
  
TECHNIQUE 3: SHAP Values
  When: Need rigorous, fair explanations
  Shows: Feature contributions relative to average
  Benefit: Works for ANY model type!
  
TECHNIQUE 4: What-If Analysis
  When: Answering business questions
  Shows: Impact of changing features
  Benefit: Easy for non-technical people to understand
  
BEST PRACTICE: Use multiple techniques!
Different stakeholders need different explanations.
    """)


# =============================================================================
# RUN ALL EXAMPLES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("EXPLAINABLE AI (XAI) FOR LINEAR REGRESSION")
    print("="*70)
    
    # Run all techniques
    explain_coefficients()
    explain_single_prediction()
    explain_with_shap()
    what_if_analysis()
    xai_summary()
    
    # Final message
    print("\n" + "="*70)
    print("KEY TAKEAWAYS")
    print("="*70)
    print("""
✓ Always explain your models - don't be a black box!
✓ Linear regression is naturally interpretable
✓ Coefficients show feature importance
✓ Break down predictions to understand them
✓ SHAP provides consistent explanations
✓ Use what-if analysis for business decisions

Remember: A model you can't explain is a model you can't trust!
    """)
