"""
EXPLAINABLE AI (XAI) FOR LOGISTIC REGRESSION
=============================================

Understanding WHY the model predicts what it predicts.
Critical for trust, debugging, and compliance!
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import shap  # pip install shap

# =============================================================================
# TECHNIQUE 1: COEFFICIENT INTERPRETATION
# =============================================================================

def explain_coefficients():
    """
    Understanding what coefficients mean in logistic regression
    
    Each coefficient shows how much that feature affects the LOG ODDS
    Positive coefficient → increases probability of class 1
    Negative coefficient → decreases probability of class 1
    """
    print("\n" + "="*70)
    print("TECHNIQUE 1: COEFFICIENT INTERPRETATION")
    print("="*70)
    
    # Medical example: Predicting disease risk
    np.random.seed(42)
    n = 200
    
    # Features: Age, Smoking (0/1), Exercise Hours/week
    age = np.random.randint(20, 80, n)
    smoking = np.random.choice([0, 1], n, p=[0.7, 0.3])
    exercise = np.random.randint(0, 10, n)
    
    X = np.column_stack([age, smoking, exercise])
    feature_names = ['Age', 'Smoking', 'Exercise (hrs/week)']
    
    # Risk increases with age and smoking, decreases with exercise
    z = 0.05*age + 2*smoking - 0.3*exercise - 2
    prob = 1 / (1 + np.exp(-z))
    y = (np.random.rand(n) < prob).astype(int)
    
    # Scale features for fair comparison
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model = LogisticRegression()
    model.fit(X_scaled, y)
    
    print(f"\n--- Coefficient Analysis ---")
    print(f"{'Feature':<20} {'Coefficient':<15} {'Effect'}")
    print("-" * 60)
    
    for name, coef in zip(feature_names, model.coef_[0]):
        if coef > 0:
            effect = f"↑ Increases risk by {abs(coef):.4f} per std dev"
        else:
            effect = f"↓ Decreases risk by {abs(coef):.4f} per std dev"
        print(f"{name:<20} {coef:+.4f}          {effect}")
    
    # Feature importance ranking
    print(f"\n--- Feature Importance (Absolute Coefficients) ---")
    importance = sorted(zip(feature_names, np.abs(model.coef_[0])), 
                       key=lambda x: x[1], reverse=True)
    for i, (name, imp) in enumerate(importance, 1):
        print(f"{i}. {name}: {imp:.4f}")
    
    print(f"\nInterpretation:")
    print(f"  Most important: {importance[0][0]}")
    print(f"  Least important: {importance[-1][0]}")


# =============================================================================
# TECHNIQUE 2: PREDICTION EXPLANATION
# =============================================================================

def explain_single_prediction():
    """
    Break down a single prediction
    
    Shows: How each feature contributed to THIS specific prediction
    """
    print("\n" + "="*70)
    print("TECHNIQUE 2: EXPLAINING INDIVIDUAL PREDICTIONS")
    print("="*70)
    
    # Loan approval example
    np.random.seed(42)
    
    # Features: Income, Credit Score, Debt Ratio
    X = np.array([
        [50000, 700, 0.3],   # Person 1
        [80000, 750, 0.2],   # Person 2
        [30000, 600, 0.5],   # Person 3
        [100000, 800, 0.1],  # Person 4
        [40000, 650, 0.4]    # Person 5
    ])
    
    y = np.array([0, 1, 0, 1, 0])  # 0=Reject, 1=Approve
    feature_names = ['Income ($)', 'Credit Score', 'Debt Ratio']
    
    # Train model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression()
    model.fit(X_scaled, y)
    
    # Explain prediction for Person 2
    person_idx = 1
    person_features = X[person_idx]
    person_scaled = X_scaled[person_idx].reshape(1, -1)
    
    probability = model.predict_proba(person_scaled)[0]
    prediction = model.predict(person_scaled)[0]
    
    print(f"\n--- Explaining Prediction for Person {person_idx + 1} ---")
    print(f"Features:")
    for name, value in zip(feature_names, person_features):
        print(f"  {name}: {value:,.0f}")
    
    print(f"\nModel Output:")
    print(f"  P(Reject): {probability[0]:.2%}")
    print(f"  P(Approve): {probability[1]:.2%}")
    print(f"  Decision: {'✓ APPROVED' if prediction == 1 else '✗ REJECTED'}")
    
    # Show contribution of each feature
    print(f"\n--- Feature Contributions ---")
    
    # Calculate how much each feature pushed the prediction
    contributions = model.coef_[0] * person_scaled[0]
    base_score = model.intercept_[0]
    
    print(f"Base score (intercept): {base_score:.4f}")
    for name, contrib in zip(feature_names, contributions):
        direction = "toward APPROVE" if contrib > 0 else "toward REJECT"
        print(f"{name}: {contrib:+.4f} ({direction})")
    
    total = base_score + contributions.sum()
    print(f"\nTotal score: {total:.4f}")
    print(f"After sigmoid: P(Approve) = {1/(1+np.exp(-total)):.4f}")


# =============================================================================
# TECHNIQUE 3: SHAP VALUES
# =============================================================================

def explain_with_shap():
    """
    SHAP values: Most rigorous explanation method
    
    Shows: Fair contribution of each feature to predictions
    """
    print("\n" + "="*70)
    print("TECHNIQUE 3: SHAP VALUES")
    print("="*70)
    
    # Credit card fraud detection
    np.random.seed(42)
    n = 200
    
    # Features: Transaction Amount, Time of Day, Location Distance
    amount_legit = np.random.normal(100, 50, 150)
    amount_fraud = np.random.normal(500, 200, 50)
    
    time_legit = np.random.uniform(6, 23, 150)
    time_fraud = np.random.uniform(0, 6, 50)
    
    distance_legit = np.random.normal(5, 3, 150)
    distance_fraud = np.random.normal(50, 20, 50)
    
    X = np.vstack([
        np.column_stack([amount_legit, time_legit, distance_legit]),
        np.column_stack([amount_fraud, time_fraud, distance_fraud])
    ])
    y = np.concatenate([np.zeros(150), np.ones(50)])
    
    feature_names = ['Amount ($)', 'Time (hour)', 'Distance (miles)']
    
    # Train model
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LogisticRegression()
    model.fit(X_scaled, y)
    
    print("\n--- SHAP Explanation ---")
    print("\nSHAP values show how each feature contributes to moving")
    print("the prediction away from the base value (average prediction)")
    
    # Create SHAP explainer
    explainer = shap.LinearExplainer(model, X_scaled)
    shap_values = explainer.shap_values(X_scaled)
    
    # Explain first fraud case
    fraud_idx = 150  # First fraud transaction
    print(f"\n--- Example: Transaction #{fraud_idx} (Actual: {'Fraud' if y[fraud_idx]==1 else 'Legit'}) ---")
    print(f"Features:")
    for name, value in zip(feature_names, X[fraud_idx]):
        print(f"  {name}: {value:.2f}")
    
    prediction_prob = model.predict_proba(X_scaled[fraud_idx].reshape(1, -1))[0]
    print(f"\nModel Prediction:")
    print(f"  P(Legit): {prediction_prob[0]:.2%}")
    print(f"  P(Fraud): {prediction_prob[1]:.2%}")
    
    print(f"\nSHAP Values (contribution to fraud probability):")
    base_value = explainer.expected_value
    print(f"Base value (average): {1/(1+np.exp(-base_value)):.2%}")
    
    for name, shap_val in zip(feature_names, shap_values[fraud_idx]):
        direction = "increases" if shap_val > 0 else "decreases"
        print(f"  {name}: {shap_val:+.4f} ({direction} fraud probability)")
    
    # Global feature importance
    print(f"\n--- Global Feature Importance ---")
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = sorted(zip(feature_names, mean_abs_shap), 
                       key=lambda x: x[1], reverse=True)
    for i, (name, imp) in enumerate(importance, 1):
        print(f"{i}. {name}: {imp:.4f}")


# =============================================================================
# TECHNIQUE 4: DECISION BOUNDARY ANALYSIS
# =============================================================================

def decision_boundary_analysis():
    """
    Understanding where the model draws the line between classes
    """
    print("\n" + "="*70)
    print("TECHNIQUE 4: DECISION BOUNDARY ANALYSIS")
    print("="*70)
    
    # Simple 2D example
    np.random.seed(42)
    
    # Generate data
    n = 100
    X_class0 = np.random.randn(n//2, 2) + [2, 2]
    X_class1 = np.random.randn(n//2, 2) + [4, 4]
    
    X = np.vstack([X_class0, X_class1])
    y = np.concatenate([np.zeros(n//2), np.ones(n//2)])
    
    # Train model
    model = LogisticRegression()
    model.fit(X, y)
    
    print(f"\n--- Decision Boundary ---")
    print(f"The decision boundary is where P(y=1) = 0.5")
    print(f"\nThis happens when:")
    print(f"  β₀ + β₁x₁ + β₂x₂ = 0")
    print(f"  {model.intercept_[0]:.4f} + {model.coef_[0,0]:.4f}x₁ + {model.coef_[0,1]:.4f}x₂ = 0")
    
    print(f"\nRearranging:")
    slope = -model.coef_[0,0] / model.coef_[0,1]
    intercept = -model.intercept_[0] / model.coef_[0,1]
    print(f"  x₂ = {slope:.4f}x₁ + {intercept:.4f}")
    print(f"\nThis is the line that separates the two classes")
    
    # Test points on different sides
    print(f"\n--- Testing Points ---")
    test_points = np.array([[2, 2], [4, 4], [3, 3]])
    
    for i, point in enumerate(test_points, 1):
        prob = model.predict_proba([point])[0]
        pred = model.predict([point])[0]
        print(f"Point {i}: {point} → P(Class 1)={prob[1]:.2%} → Predict Class {pred}")


# =============================================================================
# TECHNIQUE 5: WHAT-IF SCENARIOS
# =============================================================================

def what_if_scenarios():
    """
    Answer business questions: "What if we change X?"
    """
    print("\n" + "="*70)
    print("TECHNIQUE 5: WHAT-IF SCENARIO ANALYSIS")
    print("="*70)
    
    # Loan approval model
    np.random.seed(42)
    n = 100
    
    income = np.random.uniform(30000, 120000, n)
    credit_score = np.random.uniform(550, 850, n)
    debt_ratio = np.random.uniform(0.1, 0.6, n)
    
    X = np.column_stack([income, credit_score, debt_ratio])
    
    # Approval based on combination of factors
    z = 0.00002*income + 0.01*credit_score - 5*debt_ratio - 8
    prob = 1 / (1 + np.exp(-z))
    y = (prob > 0.5).astype(int)
    
    # Train model
    model = LogisticRegression()
    model.fit(X, y)
    
    # Base case: Person with specific profile
    base_profile = np.array([[60000, 680, 0.35]])
    base_prob = model.predict_proba(base_profile)[0][1]
    base_decision = "APPROVED" if base_prob >= 0.5 else "REJECTED"
    
    print(f"\n--- Base Scenario ---")
    print(f"Income: $60,000, Credit: 680, Debt Ratio: 35%")
    print(f"Approval Probability: {base_prob:.2%}")
    print(f"Decision: {base_decision}")
    
    # What-if: Increase income
    print(f"\n--- What if: Income increases to $80,000? ---")
    scenario1 = np.array([[80000, 680, 0.35]])
    prob1 = model.predict_proba(scenario1)[0][1]
    print(f"New Approval Probability: {prob1:.2%}")
    print(f"Change: {(prob1 - base_prob)*100:+.1f} percentage points")
    
    # What-if: Improve credit score
    print(f"\n--- What if: Credit score improves to 750? ---")
    scenario2 = np.array([[60000, 750, 0.35]])
    prob2 = model.predict_proba(scenario2)[0][1]
    print(f"New Approval Probability: {prob2:.2%}")
    print(f"Change: {(prob2 - base_prob)*100:+.1f} percentage points")
    
    # What-if: Reduce debt ratio
    print(f"\n--- What if: Debt ratio reduces to 20%? ---")
    scenario3 = np.array([[60000, 680, 0.20]])
    prob3 = model.predict_proba(scenario3)[0][1]
    print(f"New Approval Probability: {prob3:.2%}")
    print(f"Change: {(prob3 - base_prob)*100:+.1f} percentage points")
    
    # Best improvement
    improvements = [
        ("Income +$20k", prob1 - base_prob),
        ("Credit +70", prob2 - base_prob),
        ("Debt -15%", prob3 - base_prob)
    ]
    best = max(improvements, key=lambda x: x[1])
    print(f"\n✓ Best improvement: {best[0]} (+{best[1]*100:.1f} percentage points)")


# =============================================================================
# RUN ALL TECHNIQUES
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("EXPLAINABLE AI FOR LOGISTIC REGRESSION")
    print("="*70)
    
    # Run all techniques
    explain_coefficients()
    explain_single_prediction()
    explain_with_shap()
    decision_boundary_analysis()
    what_if_scenarios()
    
    # Summary
    print("\n" + "="*70)
    print("XAI TECHNIQUES SUMMARY")
    print("="*70)
    print("""
TECHNIQUE 1: Coefficient Analysis
  → Quick global understanding of feature importance
  → Must scale features first!

TECHNIQUE 2: Prediction Explanation
  → Understand why model made THIS specific prediction
  → Great for debugging individual cases

TECHNIQUE 3: SHAP Values
  → Rigorous, fair contribution of each feature
  → Works for any model type
  → Gold standard for XAI

TECHNIQUE 4: Decision Boundary
  → Visualize where model separates classes
  → Best for 2D data

TECHNIQUE 5: What-If Analysis
  → Answer actionable business questions
  → Easy for non-technical stakeholders

BEST PRACTICE: Use multiple techniques!
Different audiences need different explanations.

Remember: "If you can't explain it, you can't trust it!"
    """)
