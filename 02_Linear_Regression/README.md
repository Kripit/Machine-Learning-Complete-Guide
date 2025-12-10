# Linear Regression - Simple Explanation

## What Is It?

Draw the best straight line through data points to make predictions.

**Example**: Predict house price from size
- Line equation: `Price = β₀ + β₁×Size`
- β₀ = intercept (starting price)
- β₁ = slope (price per sqft)

---

## The Math - Explained Simply

### Cost Function (How Wrong Are We?)
```
Cost = (1/n) × Σᵢ₌₁ⁿ (yᵢ - ŷᵢ)²
```

Let's break this down **symbol by symbol**:

**`Cost`** = Total error (how bad our predictions are)
- Goal: Make this as SMALL as possible!
- Lower cost = better predictions

**`(1/n)`** = Divide by number of samples
- `n` = total number of data points (e.g., 5 houses)
- WHY? We want **average** error, not total
- Example: If n=5, we divide by 5

**`Σᵢ₌₁ⁿ`** = Sigma (fancy symbol for "add up")
- Means: "Start at sample 1, go to sample n, add everything"
- It's just a loop that adds things!

**`yᵢ`** = Actual value for sample i
- `y₁` = real price of house 1
- `y₂` = real price of house 2
- These are TRUE values from your data

**`ŷᵢ`** = Predicted value (y-hat)
- What our line THINKS the price should be
- `ŷ₁` = our prediction for house 1
- `ŷ₂` = our prediction for house 2

**`(yᵢ - ŷᵢ)`** = Error for one sample
- If real=300k and predicted=280k → error=20k
- Positive = predicted too low
- Negative = predicted too high

**`²`** = Square it
- WHY square?
  1. Makes negative errors positive (no canceling out!)
  2. Big errors get punished MORE (100² = 10,000 vs 10² = 100)
  3. Math works out cleaner

**Complete Example with 3 Houses**:
```
House 1: Real price (y₁) = 300k, Predicted (ŷ₁) = 280k
House 2: Real price (y₂) = 400k, Predicted (ŷ₂) = 420k  
House 3: Real price (y₃) = 250k, Predicted (ŷ₃) = 240k

Step 1: Calculate each error
Error₁ = 300k - 280k = 20k
Error₂ = 400k - 420k = -20k (predicted too high!)
Error₃ = 250k - 240k = 10k

Step 2: Square each error
Error₁² = (20k)² = 400,000,000 = 400M
Error₂² = (-20k)² = 400,000,000 = 400M (negative becomes positive!)
Error₃² = (10k)² = 100,000,000 = 100M

Step 3: Add them up (that's the Σ part)
Sum = 400M + 400M + 100M = 900M

Step 4: Divide by n (that's the 1/n part)
Cost = 900M / 3 = 300M

So our Cost = 300 million
This means on average, our squared error is 300M
```

**What does Cost=300M mean?**
- It's hard to interpret directly (because of squaring)
- But LOWER is better!
- If we improve our line: Cost might go to 100M → Better!
- If we mess up: Cost might go to 500M → Worse!

---

## Two Methods to Find Best Line

### Method 1: Normal Equation (Direct Solution)

This gives you the answer **instantly** using one big formula!

```
β = (XᵀX)⁻¹Xᵀy
```

**Symbol by Symbol**:

**`β`** (beta) = Coefficients we're solving for
- These are the numbers in our line equation
- Example: Price = β₀ + β₁×Size + β₂×Bedrooms
- β₀ = starting price, β₁ = price per sqft, β₂ = price per bedroom

**`X`** = Feature matrix (your data in table form)
```
X = [Size  Bedrooms]
    [1000    2     ]  ← House 1
    [1500    3     ]  ← House 2
    [2000    4     ]  ← House 3
```

**`Xᵀ`** (X-transpose) = Flip X sideways
```
Xᵀ = [1000  1500  2000]  ← All sizes
     [2      3     4   ]  ← All bedrooms
```
- WHY flip? To make the math work out (matrix shapes must match)

**`y`** = Actual values (target column)
```
y = [200k]  ← House 1 price
    [300k]  ← House 2 price
    [400k]  ← House 3 price
```

**`XᵀX`** = Multiply Xᵀ by X
- This captures **relationships between features**
- Results in a small square matrix

**`(XᵀX)⁻¹`** = Inverse of XᵀX
- Think of it like **division** for matrices
- If regular math: x = 5/2, matrix math: β = (XᵀX)⁻¹Xᵀy

**`Xᵀy`** = Multiply Xᵀ by y
- Captures **relationship between features and target**

**How It Works (The Calculus Behind It)**:

1. **Start with our Cost function**:
   ```
   Cost = (1/n) × (y - Xβ)ᵀ(y - Xβ)
   ```
   This is the MSE formula written in matrix form

2. **Take derivative** (find where slope = 0):
   ```
   ∂Cost/∂β = -(2/n) × Xᵀ(y - Xβ)
   ```
   This tells us how Cost changes when we change β

3. **Set derivative to zero** (minimum is where slope = 0):
   ```
   -(2/n) × Xᵀ(y - Xβ) = 0
   Xᵀ(y - Xβ) = 0
   Xᵀy - XᵀXβ = 0
   XᵀXβ = Xᵀy
   ```

4. **Solve for β** (like solving ax = b → x = b/a):
   ```
   β = (XᵀX)⁻¹Xᵀy
   ```
   Multiply both sides by (XᵀX)⁻¹ to isolate β

**Full Example with Real Numbers**:
```
Dataset:
Size  Bedrooms  Price
1000    2       200k
1500    3       300k
2000    4       400k

Step 1: Set up matrices
X = [1000  2]    y = [200k]
    [1500  3]        [300k]
    [2000  4]        [400k]

Step 2: Calculate Xᵀ (flip it)
Xᵀ = [1000  1500  2000]
     [2     3     4   ]

Step 3: Calculate XᵀX
XᵀX = [1000  1500  2000] × [1000  2]
      [2     3     4   ]   [1500  3]
                           [2000  4]

Result:
XᵀX = [1000×1000 + 1500×1500 + 2000×2000    1000×2 + 1500×3 + 2000×4]
      [1000×2 + 1500×3 + 2000×4              2×2 + 3×3 + 4×4         ]
    
    = [1,000,000 + 2,250,000 + 4,000,000    2,000 + 4,500 + 8,000]
      [2,000 + 4,500 + 8,000                  4 + 9 + 16          ]
    
    = [7,250,000    14,500]
      [14,500       29    ]

Step 4: Calculate (XᵀX)⁻¹ (the inverse)
For a 2×2 matrix [a b; c d], inverse = (1/(ad-bc)) × [d -b; -c a]

ad - bc = 7,250,000×29 - 14,500×14,500
        = 210,250,000 - 210,250,000
        = 0... Wait! This is a problem!

(Let me use simpler numbers - this happens with correlated features)

Simpler example:
X = [1]    y = [200k]
    [2]        [300k]
    [3]        [400k]

XᵀX = [1×1 + 2×2 + 3×3] = [14]
Xᵀy = [1×200k + 2×300k + 3×400k] = [2,000k]

β = (XᵀX)⁻¹Xᵀy = (1/14) × 2,000k = 142.86

So: Price ≈ 143 × Size

Prediction for 1500 sqft house: 143 × 1500 = 214,500
(This is approximate because we only have 1 feature)
```

**Pros**: 
- ✅ Fast for small data (instant answer!)
- ✅ Exact solution (no guessing)
- ✅ No parameters to tune

**Cons**: 
- ❌ Slow for LOTS of features (>10,000)
- ❌ Inverse might not exist if features are correlated
- ❌ Requires lots of memory for big datasets

---

### Method 2: Gradient Descent (Learning Step by Step)

Instead of one big calculation, we **gradually improve** our guess!

**The Idea**: Imagine you're on a foggy mountain and want to reach the bottom:
1. Feel which way is downhill (calculate gradient)
2. Take a small step downhill (update β)
3. Repeat until you reach the bottom (minimum cost)

---

**Step 1: Calculate Gradient (Which Way is Downhill?)**

```
∇ = -(2/n) × Xᵀ(y - ŷ)
```

**Symbol by Symbol**:

**`∇`** (nabla) = Gradient
- Vector that tells us which direction to move
- Has one value for each β (one for β₀, one for β₁, etc.)
- Example: ∇ = [-50, 1000] means "decrease β₀ by 50, increase β₁ by 1000"

**`-(2/n)`** = Constant from calculus
- Comes from taking the derivative
- Negative because we want to go DOWN (minimize)
- The 2 comes from power rule (derivative of x² is 2x)

**`Xᵀ`** = Transpose of features
- Same as before (flip the matrix)

**`(y - ŷ)`** = Errors
- `y` = actual values
- `ŷ` = predicted values (ŷ = Xβ)
- Difference tells us how wrong we are

**How Gradient Works**:
```
If gradient is POSITIVE (+100):
→ Cost increases when β increases
→ To minimize cost, DECREASE β
→ Move left on the curve

If gradient is NEGATIVE (-100):
→ Cost decreases when β increases
→ To minimize cost, INCREASE β
→ Move right on the curve

If gradient is ZERO (0):
→ We're at the bottom! (minimum cost)
→ Stop here!
```

---

**Step 2: Update β (Take a Step)**

```
β_new = β_old - α × ∇
```

**Symbol by Symbol**:

**`β_old`** = Current coefficients
- Where we are right now
- Example: β = [50, 0.15]

**`α`** (alpha) = Learning rate
- Controls how BIG our steps are
- Typical values: 0.001, 0.01, 0.1
- Too big? We overshoot and miss the minimum
- Too small? Takes forever to reach minimum

**`∇`** = Gradient
- Direction to move (from Step 1)

**`β_new`** = Updated coefficients
- Where we move to
- Our new guess for the best β

**Why the MINUS sign?**
- Gradient points UPHILL (where cost increases)
- We want to go DOWNHILL (where cost decreases)
- So we subtract: go OPPOSITE direction!

**Visual Example**:
```
Cost curve (bowl shape):
     ╱        ╲
    ╱          ╲
   ╱     *      ╲  ← We're here, gradient = +5
  ╱              ╲
 ╱________●_______╲ ← Minimum (goal!)

Since gradient is positive (+5):
β_new = β_old - α×(+5)
β_new = β_old - 5α  ← We move LEFT (downhill!)

After a few steps:
     ╱        ╲
    ╱          ╲
   ╱       *    ╲  ← gradient = +2 (smaller!)
  ╱              ╲
 ╱________●_______╲

Keep going:
     ╱        ╲
    ╱          ╲
   ╱         *  ╲  ← gradient = +0.1 (almost there!)
  ╱              ╲
 ╱________●_______╲

Finally:
     ╱        ╲
    ╱          ╲
   ╱          * ╲  ← gradient ≈ 0 (found it!)
  ╱              ╲
 ╱________●_______╲
```

---

**Step 3: The Complete Algorithm**

```python
# Initialize
β = [0, 0, 0]  # Start with zeros
α = 0.01       # Learning rate
n_iterations = 1000

# Loop
for i in range(n_iterations):
    # 1. Make predictions
    ŷ = X @ β  # Matrix multiplication
    
    # 2. Calculate errors
    errors = y - ŷ
    
    # 3. Calculate gradient
    gradient = -(2/n) × Xᵀ @ errors
    
    # 4. Update β
    β = β - α × gradient
    
    # 5. (Optional) Check if converged
    if gradient is very small:
        break  # We found the minimum!

# β now contains the best coefficients!
```

---

**Full Example with Real Numbers**:

```
Dataset:
Size  Price
1000  200k
1500  300k
2000  400k

Goal: Find β so that Price ≈ β × Size

Iteration 1:
  β = 0 (starting guess)
  
  Predictions:
    ŷ₁ = 0 × 1000 = 0
    ŷ₂ = 0 × 1500 = 0
    ŷ₃ = 0 × 2000 = 0
  
  Errors:
    e₁ = 200k - 0 = 200k
    e₂ = 300k - 0 = 300k
    e₃ = 400k - 0 = 400k
  
  Gradient:
    ∇ = -(2/3) × [1000, 1500, 2000] × [200k, 300k, 400k]ᵀ
      = -(2/3) × (1000×200k + 1500×300k + 2000×400k)
      = -(2/3) × (200M + 450M + 800M)
      = -(2/3) × 1,450M
      = -966.67M
  
  Update (α = 0.0000001):
    β_new = 0 - 0.0000001 × (-966.67M)
          = 0 + 96.667
          = 96.667

Iteration 2:
  β = 96.667
  
  Predictions:
    ŷ₁ = 96.667 × 1000 = 96,667
    ŷ₂ = 96.667 × 1500 = 145,000
    ŷ₃ = 96.667 × 2000 = 193,334
  
  Errors:
    e₁ = 200k - 96.7k = 103.3k (getting better!)
    e₂ = 300k - 145k = 155k
    e₃ = 400k - 193.3k = 206.7k
  
  New gradient (smaller now):
    ∇ ≈ -500M (about half of before!)
  
  Update:
    β_new = 96.667 + 50 = 146.667

...keep going...

Iteration 100:
  β ≈ 195
  Predictions close to actual!

Iteration 1000:
  β ≈ 200 (converged!)
  Final: Price ≈ 200 × Size
```

**Why Does This Work?**
- Each step, we move closer to the minimum
- Gradient gets smaller as we approach the bottom
- Eventually gradient ≈ 0 and we stop
- We found the best β!

**Pros**: 
- ✅ Works with HUGE datasets (millions of samples)
- ✅ Can update in real-time (online learning)
- ✅ Memory efficient

**Cons**: 
- ❌ Need to pick learning rate α carefully
- ❌ Takes many iterations (slower than Normal Equation)
- ❌ Might get stuck in local minimum (rare for linear regression)

---

## Learning Rate (α)

Controls step size.

- **Too large** (α=1.0): Overshoots, never converges
- **Too small** (α=0.00001): Takes forever
- **Just right** (α=0.01): Smooth convergence

---

## Example with Numbers

### Dataset
```
Size    Price
1000 → 200k
1500 → 300k
2000 → 400k
```

### Normal Equation
```
X = [1000]  y = [200k]
    [1500]      [300k]
    [2000]      [400k]

XᵀX = [7,690,000]
Xᵀy = [1,550,000k]

β = (XᵀX)⁻¹ × Xᵀy
  = (1/7,690,000) × 1,550,000k
  = 201.56

Result: Price ≈ 200 × Size
```

### Gradient Descent
```
Start: β = 0

Iteration 1:
  Predictions: [0, 0, 0]
  Errors: [200k, 300k, 400k]
  Gradient: ∇ = -(2/3)×(1000×200k + 1500×300k + 2000×400k)
           = -966.67M
  Update: β = 0 - 0.0000000001×(-966.67M) = 0.0967

Iteration 2:
  Predictions: [96.7, 145.05, 193.4]
  Errors: [103.3k, 154.95k, 206.6k]
  ...keep going...

After 10,000 iterations:
  β ≈ 200
  Result: Price ≈ 200 × Size ✓
```

---

## When to Use What?

| Method | Best For |
|--------|----------|
| **Normal Equation** | Small datasets (<10,000 features) |
| **Gradient Descent** | Large datasets, online learning |

---

## Next Steps

See code examples:
- `scratch_implementation.py` - Build from scratch
- `library_implementation.py` - Using sklearn
- `xai_explanation.py` - Understand predictions
