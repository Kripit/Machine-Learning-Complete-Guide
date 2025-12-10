# Decision Trees - Complete Guide 🌳

## What is a Decision Tree?

**Simple Answer**: A series of yes/no questions that leads to a prediction!

**Real-Life Example**:
```
Should I play tennis today?

Is it sunny?
├─ Yes → Is humidity high?
│   ├─ Yes → Don't Play
│   └─ No → Play
└─ No → Is it rainy?
    ├─ Yes → Don't Play
    └─ No → Play
```

Like a flowchart that makes decisions!

---

## How It Works

### 1. The Idea

**Start**: All data at the root
**Process**: Split data based on features
**End**: Each leaf = a prediction

### 2. Example: Predicting if someone will buy a product

```
                [All Customers]
                      |
              Age < 30?
              /         \
           Yes           No
            |             |
      [Buy: 80%]    Income > 50k?
                    /          \
                 Yes            No
                  |              |
            [Buy: 90%]      [Buy: 20%]
```

---

## The Math - DEEP DIVE! 🔥

### 1. How to Choose Best Split?

We use **Impurity Measures**. Lower impurity = better split!

---

### 2. Gini Impurity (Classification) - THE MATH EXPLAINED!

**Formula**:
```
Gini = 1 - Σᵢ₌₁ᶜ (pᵢ²)
```

#### DEEP BREAKDOWN:

**What Each Symbol Means:**
```
Gini = Gini impurity (0 to 0.5 for binary, 0 to ~0.67 for multi-class)
Σ    = Sum over all classes
c    = Number of classes
pᵢ   = Proportion (probability) of class i in the node
pᵢ²  = Square of the proportion
```

**WHY This Formula?**

```
Think of it as "probability of misclassification"

If you randomly pick a sample from the node, 
and randomly assign a class label based on the distribution,
what's the probability you labeled it WRONG?

For 2 classes (A and B):
- Probability pick A and label B: p_A × p_B
- Probability pick B and label A: p_B × p_A
- Total misclassification: 2 × p_A × p_B

But Gini uses a different (equivalent) form:
Gini = 1 - (p_A² + p_B²)

Proof they're related:
1 - (p_A² + p_B²) = 1 - p_A² - p_B²
Since p_A + p_B = 1, we have p_B = 1 - p_A
= 1 - p_A² - (1-p_A)²
= 1 - p_A² - 1 + 2p_A - p_A²
= 2p_A - 2p_A²
= 2p_A(1 - p_A)
= 2 × p_A × p_B  ✓ (same as misclassification probability!)
```

**Step-by-Step Example**:
```
Node with 100 samples: 70 Class A, 30 Class B

Step 1: Calculate proportions
p_A = 70/100 = 0.7
p_B = 30/100 = 0.3

Verify: p_A + p_B = 0.7 + 0.3 = 1.0 ✓

Step 2: Square each proportion
p_A² = 0.7² = 0.49
p_B² = 0.3² = 0.09

Step 3: Sum the squares
Σ(pᵢ²) = 0.49 + 0.09 = 0.58

Step 4: Calculate Gini
Gini = 1 - 0.58 = 0.42

Interpretation: 42% "impurity" or "uncertainty"
```

**Understanding Gini Values:**
```
Pure node (all same class):
100 samples, all Class A
p_A = 1.0, p_B = 0.0
Gini = 1 - (1² + 0²) = 1 - 1 = 0  ← PERFECT!

Maximum impurity (50-50 split):
100 samples, 50 Class A, 50 Class B
p_A = 0.5, p_B = 0.5
Gini = 1 - (0.5² + 0.5²) = 1 - 0.5 = 0.5  ← WORST!

Moderate impurity:
100 samples, 80 Class A, 20 Class B
p_A = 0.8, p_B = 0.2
Gini = 1 - (0.8² + 0.2²) = 1 - 0.68 = 0.32  ← MEDIUM
```

**After Split - Weighted Gini:**
```
Parent node: 100 samples (70 A, 30 B) → Gini = 0.42

Split on feature X at threshold t:

Left child: 60 samples, all Class A
p_A = 60/60 = 1.0
p_B = 0/60 = 0.0
Gini_left = 1 - (1² + 0²) = 0  ← Pure!

Right child: 40 samples, 10 Class A, 30 Class B
p_A = 10/40 = 0.25
p_B = 30/40 = 0.75
Gini_right = 1 - (0.25² + 0.75²) 
           = 1 - (0.0625 + 0.5625)
           = 1 - 0.625
           = 0.375

Weighted Gini = (n_left/n_total)×Gini_left + (n_right/n_total)×Gini_right
              = (60/100)×0 + (40/100)×0.375
              = 0 + 0.15
              = 0.15

Gini Reduction = 0.42 - 0.15 = 0.27  ← This split reduced impurity!
```

**WHY Is This Good?**
```
Before split: Gini = 0.42 (mixed)
After split:  Weighted Gini = 0.15 (more pure!)

We successfully separated the classes!
Choose the split that gives LOWEST weighted Gini.
```

---

### 3. Entropy (Classification) - THE MATH EXPLAINED!

**Formula**:
```
Entropy = -Σᵢ₌₁ᶜ (pᵢ × log₂(pᵢ))
```

#### DEEP BREAKDOWN:

**What Each Symbol Means:**
```
Entropy = Measure of disorder/uncertainty (0 to log₂(c))
Σ       = Sum over all classes
c       = Number of classes
pᵢ      = Proportion of class i
log₂    = Logarithm base 2 (information theory)
-       = Negative sign (makes result positive)
```

**WHY Logarithm Base 2?**

```
Entropy comes from Information Theory!

log₂(p) = "How many bits to encode probability p?"

Example:
If p = 1/2 → log₂(1/2) = log₂(2⁻¹) = -1 bit
If p = 1/4 → log₂(1/4) = log₂(2⁻²) = -2 bits
If p = 1/8 → log₂(1/8) = log₂(2⁻³) = -3 bits

Rarer events need MORE bits to encode!

Entropy = Average number of bits needed to encode class information
```

**Step-by-Step Example**:
```
Node: 100 samples, 80 Class A, 20 Class B

Step 1: Calculate proportions
p_A = 80/100 = 0.8
p_B = 20/100 = 0.2

Step 2: Calculate log₂ for each proportion
log₂(0.8) = log(0.8)/log(2) = -0.0969/-0.3010 = -0.322
log₂(0.2) = log(0.2)/log(2) = -0.699/-0.3010 = -2.322

(Negative because 0 < p < 1)

Step 3: Multiply pᵢ × log₂(pᵢ)
p_A × log₂(p_A) = 0.8 × (-0.322) = -0.258
p_B × log₂(p_B) = 0.2 × (-2.322) = -0.464

Step 4: Sum and negate
Entropy = -((-0.258) + (-0.464))
        = -(-0.722)
        = 0.722

Interpretation: Need ~0.72 bits on average to encode class
```

**Understanding Entropy Values:**
```
Pure node (all one class):
p = 1.0 for one class, 0 for others
Entropy = -(1 × log₂(1)) = -(1 × 0) = 0  ← PERFECT!
(Note: 0×log₂(0) defined as 0 in this context)

Maximum entropy (equal distribution):
Binary: p_A = 0.5, p_B = 0.5
Entropy = -(0.5×log₂(0.5) + 0.5×log₂(0.5))
        = -(0.5×(-1) + 0.5×(-1))
        = -(-0.5 - 0.5)
        = 1.0  ← WORST for binary!

For 4 classes with equal split: Entropy = 2.0
For 8 classes with equal split: Entropy = 3.0
Maximum entropy = log₂(c)
```

**Complete Split Example:**
```
Parent: 100 samples (60 A, 40 B)
p_A = 0.6, p_B = 0.4
Entropy_parent = -(0.6×log₂(0.6) + 0.4×log₂(0.4))
               = -(0.6×(-0.737) + 0.4×(-1.322))
               = -(-0.442 - 0.529)
               = 0.971

After split:

Left: 70 samples (55 A, 15 B)
p_A = 55/70 = 0.786, p_B = 15/70 = 0.214
Entropy_left = -(0.786×log₂(0.786) + 0.214×log₂(0.214))
             = -(0.786×(-0.347) + 0.214×(-2.224))
             = -(-0.273 - 0.476)
             = 0.749

Right: 30 samples (5 A, 25 B)
p_A = 5/30 = 0.167, p_B = 25/30 = 0.833
Entropy_right = -(0.167×log₂(0.167) + 0.833×log₂(0.833))
              = -(0.167×(-2.585) + 0.833×(-0.263))
              = -(-0.432 - 0.219)
              = 0.651

Weighted Entropy = (70/100)×0.749 + (30/100)×0.651
                 = 0.524 + 0.195
                 = 0.719
```

---

### 4. Information Gain - THE MATH EXPLAINED!

**Formula**:
```
Information Gain (IG) = Entropy_parent - Weighted_Entropy_children
```

#### DEEP BREAKDOWN:

**What It Measures:**
```
Information Gain = How much "uncertainty" did we remove by splitting?

Higher IG = Better split (more information gained!)
```

**Using Previous Example:**
```
Entropy before split: 0.971
Entropy after split:  0.719

Information Gain = 0.971 - 0.719 = 0.252

Interpretation: We reduced uncertainty by 0.252 bits!
We gained information about the class by splitting!
```

**Complete CART Algorithm Decision Process:**
```
For each possible split (feature + threshold):

1. Calculate parent impurity (Gini or Entropy)
2. Split data into left and right
3. Calculate child impurities
4. Calculate weighted child impurity
5. Calculate Gain (reduction in impurity)
6. Choose split with MAXIMUM gain!

Example with Gini:
Parent Gini = 0.42

Try split 1: Age < 30
Weighted Gini = 0.25
Gain = 0.42 - 0.25 = 0.17

Try split 2: Income < 50k
Weighted Gini = 0.15
Gain = 0.42 - 0.15 = 0.27  ← BEST! Choose this!

Try split 3: Education < 12
Weighted Gini = 0.35
Gain = 0.42 - 0.35 = 0.07
```

**Gini vs Entropy - Which to Use?**
```
Gini Impurity:
- Faster to compute (no logarithm!)
- Range: 0 to 0.5 (binary)
- Penalizes impurity quadratically
- Default in sklearn

Entropy:
- Based on information theory
- Range: 0 to 1 (binary)
- Penalizes impurity logarithmically
- Slightly more sensitive to changes

Usually give very similar trees!
Gini slightly faster → More commonly used
```

**Choose split with HIGHEST information gain!**

### 5. MSE (Regression Trees)

For predicting numbers (not classes):
```
MSE = (1/n) Σ(yᵢ - ȳ)²
```

Choose split that minimizes MSE!

---

## Symbol Dictionary

| Symbol | Name | Meaning |
|--------|------|---------|
| **pᵢ** | Probability | Proportion of class i |
| **Σ** | Sum | Add all values |
| **log₂** | Log base 2 | Logarithm (for entropy) |
| **ȳ** | Y-bar | Mean/average value |
| **n** | N | Number of samples |

---

## Building the Tree (Algorithm)

### CART Algorithm (Classification And Regression Trees)

```
1. Start with all data at root
2. For each feature and threshold:
   - Try splitting data
   - Calculate impurity (Gini or Entropy)
3. Choose best split (lowest impurity)
4. Split data into left and right child
5. Repeat steps 2-4 for each child
6. Stop when:
   - Node is pure (all same class)
   - Max depth reached
   - Too few samples
```

**Example**:
```
Data: [Age, Income] → Buy?

Step 1: Try Age < 30
  Left (Age<30): 40 samples, 32 Buy, 8 Don't → Gini = 0.32
  Right (Age≥30): 60 samples, 20 Buy, 40 Don't → Gini = 0.44
  
Step 2: Try Income < 50k
  Left (Income<50k): 50 samples, 10 Buy, 40 Don't → Gini = 0.32
  Right (Income≥50k): 50 samples, 42 Buy, 8 Don't → Gini = 0.26
  
Income split is better! Use it.
```

---

## Key Parameters (Hyperparameters)

### 1. max_depth
```
Maximum depth of tree
- Too deep → Overfitting (memorizes data)
- Too shallow → Underfitting (too simple)
- Default: None (unlimited)
- Good range: 3-10
```

### 2. min_samples_split
```
Minimum samples needed to split a node
- Higher → Simpler tree
- Default: 2
- Good range: 10-50
```

### 3. min_samples_leaf
```
Minimum samples in a leaf node
- Higher → Smoother predictions
- Default: 1
- Good range: 5-20
```

### 4. max_features
```
Number of features to consider for best split
- 'sqrt': √(n_features)
- 'log2': log₂(n_features)
- None: All features
```

---

## Advantages ✅

1. **Easy to understand** - Visual tree anyone can follow
2. **No feature scaling needed** - Works with any scale
3. **Handles non-linear relationships** - Unlike linear models
4. **Handles mixed data** - Numbers and categories together
5. **Feature importance** - Shows what matters most
6. **Fast predictions** - Just follow the path

---

## Disadvantages ❌

1. **Overfitting** - Can memorize training data
2. **Unstable** - Small data change → different tree
3. **Biased** - Favors features with more levels
4. **Not smooth** - Predictions are step functions
5. **Greedy** - Might miss global optimal split

**Solution**: Use Random Forests (many trees together)!

---

## Preventing Overfitting

### Techniques:

**1. Pre-pruning** (Stop early):
- Set max_depth
- Set min_samples_split
- Set min_samples_leaf

**2. Post-pruning** (Grow then cut):
- Grow full tree
- Remove branches that don't help
- Use validation set to decide

**3. Ensemble Methods**:
- Random Forest (many trees, vote)
- Gradient Boosting (trees correct each other)

---

## When to Use Decision Trees?

### ✅ Good For:
- Non-linear relationships
- Mixed data types (numbers + categories)
- Interpretability needed
- Feature interactions
- Quick prototyping
- Imbalanced data

### ❌ Not Good For:
- Linear relationships (use linear models)
- When you need smooth predictions
- Very large datasets (slow training)
- When stability is critical (use ensemble)

---

## Classification vs Regression Trees

| Aspect | Classification | Regression |
|--------|---------------|------------|
| **Target** | Categories (0/1, A/B/C) | Numbers (price, temperature) |
| **Leaf Value** | Most common class | Average value |
| **Split Criterion** | Gini or Entropy | MSE or MAE |
| **Example** | Spam detection | House price prediction |

---

## Feature Importance

Decision trees show which features matter most!

**Calculated by**:
```
Importance = (Weighted average impurity decrease)
            caused by that feature
```

**Example**:
```
Feature: Age
  - Used in 5 splits
  - Each split reduced impurity
  - Total importance: 0.35

Feature: Gender  
  - Used in 1 split
  - Small impurity reduction
  - Total importance: 0.05

Age is 7x more important!
```

---

## Quick Comparison

| Model | Interpretability | Accuracy | Training Speed |
|-------|-----------------|----------|----------------|
| Linear Regression | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |
| Logistic Regression | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Decision Tree | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐ |
| Random Forest | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ |
| Neural Network | ⭐ | ⭐⭐⭐⭐⭐ | ⭐ |

---

## Real-World Applications

1. **Medical Diagnosis** - Disease classification
2. **Credit Scoring** - Loan approval/rejection
3. **Customer Segmentation** - Marketing campaigns
4. **Fraud Detection** - Suspicious transactions
5. **Recommendation Systems** - Product suggestions

---

## What's Next?

1. **scratch_implementation.py** - Build from scratch
2. **library_implementation.py** - Use sklearn
3. **xai_explanation.py** - Visualize and explain trees

Let's build! 🚀

---

## Quick Reference Card

```
Split Criteria:
  Gini = 1 - Σ(pᵢ²)
  Entropy = -Σ(pᵢ × log₂(pᵢ))
  Info Gain = Entropy_parent - Weighted_Entropy_children
  MSE = (1/n)Σ(yᵢ - ȳ)²

Key Parameters:
  max_depth: Tree depth limit
  min_samples_split: Min samples to split
  min_samples_leaf: Min samples in leaf
  
Prediction:
  1. Start at root
  2. Follow splits based on features
  3. Reach leaf → That's the prediction!
```
