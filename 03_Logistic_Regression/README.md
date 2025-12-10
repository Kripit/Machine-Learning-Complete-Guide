# Logistic Regression - Simple Explanation

## What Is It?

Predict YES or NO (binary classification).

**Examples**:
- Email: Spam or Not Spam?
- Patient: Disease or Healthy?
- Customer: Buy or Not Buy?

---

## How It Works

1. Calculate score: `z = β₀ + β₁×x₁ + β₂×x₂`
2. Convert to probability: `ŷ = 1/(1+e^(-z))`  (Sigmoid function)
3. Decide: If ŷ > 0.5 → YES, else → NO

---

## The Math - Symbol by Symbol

### Sigmoid Function
```
σ(z) = 1 / (1 + e^(-z))
```

**Each symbol**:
- `σ` = sigmoid (S-shaped curve)
- `z` = linear score (β₀ + β₁x₁ + ...)
- `e` = 2.718... (Euler's number)
- `e^(-z)` = e raised to power -z

**What it does**:
- z = -∞ → σ = 0 (confident NO)
- z = 0 → σ = 0.5 (uncertain)
- z = +∞ → σ = 1 (confident YES)

**Example**:
```
z = 2 → σ = 1/(1+e^(-2)) = 1/(1+0.135) = 0.88
Prediction: 88% chance of YES
```

---

### Cost Function (Log Loss)
```
Cost = -(1/n) Σᵢ₌₁ⁿ [yᵢ·log(ŷᵢ) + (1-yᵢ)·log(1-ŷᵢ)]
```

**Each symbol**:
- `Cost` = how wrong we are
- `-(1/n)` = negative average (makes positive)
- `Σᵢ₌₁ⁿ` = sum from sample 1 to n
- `yᵢ` = actual label (0 or 1)
- `ŷᵢ` = predicted probability (0 to 1)
- `log` = natural logarithm
- `·` = multiply

**Why this formula?**
It automatically picks the right penalty:
- If y=1: Loss = -log(ŷ)
- If y=0: Loss = -log(1-ŷ)

**Example**:
```
Email is Spam (y=1), predicted ŷ=0.9
Loss = -log(0.9) = 0.105 (small penalty, good!)

Email is Spam (y=1), predicted ŷ=0.1  
Loss = -log(0.1) = 2.303 (BIG penalty, bad!)
```

**Why not MSE?**
- MSE creates bumpy surface (hard to optimize)
- Log Loss creates smooth bowl (easy to find minimum)

---

## Training with Gradient Descent

### Gradient
```
∇ = (1/n) × Xᵀ(ŷ - y)
```

**Each symbol**:
- `∇` = gradient (how to change β)
- `Xᵀ` = transpose of features
- `(ŷ - y)` = errors (predicted - actual)

**Note**: Same formula as Linear Regression! (but ŷ is from sigmoid)

### Update Rule
```
β_new = β_old - α × ∇
```

- `α` = learning rate (like 0.01)
- Same as Linear Regression!

---

## Algorithm

```
1. Start: β = [0, 0, 0]
2. Repeat 1000 times:
   a. Calculate z = Xβ
   b. Apply sigmoid: ŷ = 1/(1+e^(-z))
   c. Calculate gradient: ∇ = (1/n)×Xᵀ(ŷ-y)
   d. Update: β = β - α×∇
3. Done!
```

---

## Example with Numbers

### Dataset: Email Spam Detection
```
Features: "free" count, "!!!" count
Label: 1=Spam, 0=Not Spam

Email 1: [5, 3] → Spam (1)
Email 2: [1, 0] → Not Spam (0)
Email 3: [10, 5] → Spam (1)
```

### Training
```
Start: β = [0, 0, 0]

Iteration 1:
  z = [0, 0, 0] (all zeros)
  ŷ = [0.5, 0.5, 0.5] (sigmoid of 0 = 0.5)
  Errors = [0.5-1, 0.5-0, 0.5-1] = [-0.5, 0.5, -0.5]
  
  Gradient:
    ∇β₁ = (1/3)×(5×(-0.5) + 1×0.5 + 10×(-0.5)) = -2.5
    ∇β₂ = (1/3)×(3×(-0.5) + 0×0.5 + 5×(-0.5)) = -1.33
  
  Update (α=0.1):
    β₁ = 0 - 0.1×(-2.5) = 0.25
    β₂ = 0 - 0.1×(-1.33) = 0.133

Iteration 2:
  z = [5×0.25 + 3×0.133, ...] = [1.649, 0.25, 3.165]
  ŷ = [0.839, 0.562, 0.959]
  ...continue...

After 1000 iterations:
  β ≈ [0.8, 0.6]
  
  Predictions:
    Email 1: z=5×0.8+3×0.6=5.8 → ŷ=0.997 → Spam ✓
    Email 2: z=1×0.8+0×0.6=0.8 → ŷ=0.69 → Spam? (borderline)
    Email 3: z=10×0.8+5×0.6=11 → ŷ=0.999 → Spam ✓
```

---

## Making Predictions

```
New email: [7, 4]

1. Calculate z:
   z = β₀ + 0.8×7 + 0.6×4 = 0 + 5.6 + 2.4 = 8

2. Apply sigmoid:
   ŷ = 1/(1+e^(-8)) = 1/(1+0.00034) = 0.9997

3. Decide:
   ŷ = 0.9997 > 0.5 → SPAM! ✅
```

---

## Key Differences from Linear Regression

| Aspect | Linear Regression | Logistic Regression |
|--------|-------------------|---------------------|
| **Output** | Any number | Probability (0 to 1) |
| **Activation** | None | Sigmoid |
| **Cost** | MSE | Log Loss |
| **Use** | Predict prices, quantities | Classify yes/no |

---

## Next Steps

See code examples:
- `scratch_implementation.py` - Build from scratch
- `library_implementation.py` - Using sklearn
- `xai_explanation.py` - Understand predictions
