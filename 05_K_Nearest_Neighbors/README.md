# K-Nearest Neighbors (KNN) - Complete Guide 🎯

## What is KNN?

**Simple Answer**: "Tell me who your neighbors are, and I'll tell you who you are!"

**Real-Life Example**:
```
You move to a new neighborhood and want to know if it's safe.

Look at your 5 nearest neighbors:
- 4 houses never had break-ins → Safe
- 1 house had a break-in → Safe

Prediction: This neighborhood is SAFE (majority vote: 4 vs 1)
```

**That's KNN!** Look at the K closest data points and predict based on them!

---

## How It Works (Step-by-Step)

### Example: Predicting if a fruit is Apple or Orange

**Training Data**:
```
Fruit    | Weight (g) | Color (0-10, red to orange)
---------|------------|---------------------------
Apple    | 150        | 2 (red)
Apple    | 170        | 3 (red)
Orange   | 180        | 8 (orange)
Orange   | 200        | 9 (orange)
Apple    | 160        | 2 (red)
```

**New Fruit**: Weight=165g, Color=4

**Step 1**: Calculate distance to all training points
**Step 2**: Find K=3 nearest neighbors
**Step 3**: Vote! Majority class wins

```
Distances:
Apple (150,2)  → distance = 15.1
Apple (170,3)  → distance = 5.1  ← Nearest
Orange (180,8) → distance = 19.2
Orange (200,9) → distance = 37.7
Apple (160,2)  → distance = 5.4  ← 2nd Nearest

3 Nearest: Apple, Apple, Apple
Vote: 3 Apple, 0 Orange
Prediction: APPLE! 🍎
```

---

## The Math - DEEP DIVE! 🔥

### 1. Distance Calculation - THE MATH EXPLAINED!

---

### 2. Euclidean Distance - DEEP BREAKDOWN!

**Formula**:
```
d = √[Σᵢ₌₁ⁿ (xᵢ - yᵢ)²]
```

#### WHAT EACH SYMBOL MEANS:

```
d      = Distance between two points
√      = Square root
Σ      = Sum from i=1 to i=n
n      = Number of features (dimensions)
xᵢ     = i-th feature of point X
yᵢ     = i-th feature of point Y
(xᵢ-yᵢ) = Difference in i-th dimension
²      = Square (multiply by itself)
```

**WHY This Formula? (PYTHAGOREAN THEOREM!)**

```
In 2D (x, y coordinates):

Point A at (3, 4)
Point B at (6, 8)

Imagine a right triangle:
- Horizontal leg: |6-3| = 3
- Vertical leg:   |8-4| = 4
- Hypotenuse:     distance = ?

Pythagorean Theorem: c² = a² + b²
Distance² = 3² + 4²
Distance² = 9 + 16 = 25
Distance = √25 = 5

This is Euclidean distance!
```

**Extending to N Dimensions:**

```
2D: d = √[(x₁-x₂)² + (y₁-y₂)²]

3D: d = √[(x₁-x₂)² + (y₁-y₂)² + (z₁-z₂)²]

ND: d = √[Σᵢ₌₁ⁿ (xᵢ-yᵢ)²]

It's the same Pythagorean theorem, 
just extended to higher dimensions!
```

**Step-by-Step Example (3 Features):**
```
Training point: (2, 3, 5) = [Age=2, Income=3k, Score=5]
Test point:     (5, 7, 9) = [Age=5, Income=7k, Score=9]

Step 1: Calculate differences for each feature
Feature 1 (Age):    x₁ - y₁ = 5 - 2 = 3
Feature 2 (Income): x₂ - y₂ = 7 - 3 = 4
Feature 3 (Score):  x₃ - y₃ = 9 - 5 = 4

Step 2: Square each difference
(x₁ - y₁)² = 3² = 9
(x₂ - y₂)² = 4² = 16
(x₃ - y₃)² = 4² = 16

Step 3: Sum the squared differences
Σ(xᵢ - yᵢ)² = 9 + 16 + 16 = 41

Step 4: Take square root
d = √41 = 6.403

Interpretation: These two points are 6.4 units apart 
in 3D space!
```

**Complete KNN Example with 5 Training Points:**
```
Training Data (2 features: Weight, Color):
Point 1: (150, 2) → Apple
Point 2: (170, 3) → Apple
Point 3: (180, 8) → Orange
Point 4: (200, 9) → Orange
Point 5: (160, 2) → Apple

Test point: (165, 4) → ?

Calculate distances:

Distance to Point 1: (150, 2)
d₁ = √[(165-150)² + (4-2)²]
   = √[15² + 2²]
   = √[225 + 4]
   = √229
   = 15.13

Distance to Point 2: (170, 3)
d₂ = √[(165-170)² + (4-3)²]
   = √[(-5)² + 1²]
   = √[25 + 1]
   = √26
   = 5.10  ← 2nd Nearest!

Distance to Point 3: (180, 8)
d₃ = √[(165-180)² + (4-8)²]
   = √[(-15)² + (-4)²]
   = √[225 + 16]
   = √241
   = 15.52

Distance to Point 4: (200, 9)
d₄ = √[(165-200)² + (4-9)²]
   = √[(-35)² + (-5)²]
   = √[1225 + 25]
   = √1250
   = 35.36

Distance to Point 5: (160, 2)
d₅ = √[(165-160)² + (4-2)²]
   = √[5² + 2²]
   = √[25 + 4]
   = √29
   = 5.39  ← 3rd Nearest!

Sorted by distance:
1. Point 2 (170,3) → Apple,   d = 5.10  ← Nearest
2. Point 5 (160,2) → Apple,   d = 5.39
3. Point 1 (150,2) → Apple,   d = 15.13
4. Point 3 (180,8) → Orange,  d = 15.52
5. Point 4 (200,9) → Orange,  d = 35.36

For K=3:
3 Nearest neighbors: Apple, Apple, Apple
Vote: 3 Apple, 0 Orange
Prediction: APPLE! 🍎
```

---

### 3. Manhattan Distance (City Block Distance) - DEEP BREAKDOWN!

**Formula**:
```
d = Σᵢ₌₁ⁿ |xᵢ - yᵢ|
```

#### WHAT EACH SYMBOL MEANS:

```
d      = Distance
Σ      = Sum from i=1 to n
n      = Number of features
|xᵢ-yᵢ| = Absolute value of difference (always positive)
```

**WHY Called "Manhattan" Distance?**

```
Imagine walking in Manhattan (grid of streets):
You can't walk diagonally through buildings!
You must walk along streets (horizontal + vertical).

Point A at (3, 4)
Point B at (6, 8)

Euclidean: "As the crow flies" = √[(3²+4²)] = 5
Manhattan: "Walking the streets" = |3| + |4| = 7

You walk 3 blocks right, then 4 blocks up = 7 blocks total!
```

**Step-by-Step Example:**
```
Point A: (2, 3, 5)
Point B: (5, 7, 9)

Step 1: Calculate absolute differences
|x₁ - y₁| = |5 - 2| = |3| = 3
|x₂ - y₂| = |7 - 3| = |4| = 4
|x₃ - y₃| = |9 - 5| = |4| = 4

Step 2: Sum all absolute differences
d = 3 + 4 + 4 = 11

Compare to Euclidean: √[3² + 4² + 4²] = √41 = 6.4

Manhattan (11) > Euclidean (6.4) always!
```

**When to Use Manhattan vs Euclidean?**

```
Use Manhattan when:
- Features are on different scales (don't want to penalize large differences as much)
- You care about total difference, not geometric distance
- Computational speed matters (no square root!)
- Data has high dimensionality

Use Euclidean when:
- Features represent true spatial coordinates
- You want to penalize large differences more
- Standard choice for most KNN problems
```

**Same KNN Example with Manhattan:**
```
Test point: (165, 4)

Distance to Point 2: (170, 3)
d = |165-170| + |4-3| = 5 + 1 = 6

Distance to Point 5: (160, 2)
d = |165-160| + |4-2| = 5 + 2 = 7

Distance to Point 1: (150, 2)
d = |165-150| + |4-2| = 15 + 2 = 17

Distance to Point 3: (180, 8)
d = |165-180| + |4-8| = 15 + 4 = 19

Distance to Point 4: (200, 9)
d = |165-200| + |4-9| = 35 + 5 = 40

Sorted: 6, 7, 17, 19, 40
Same result: 3 nearest are all Apples!
```

---

### 4. Minkowski Distance (Generalization!) - DEEP BREAKDOWN!

**Formula**:
```
d = (Σᵢ₌₁ⁿ |xᵢ - yᵢ|ᵖ)^(1/p)
```

#### WHAT EACH SYMBOL MEANS:

```
p = Power parameter (controls behavior)
|xᵢ-yᵢ|ᵖ = Absolute difference raised to power p
(...)^(1/p) = Take p-th root of the sum
```

**WHY This Formula? (It's a GENERALIZATION!)**

```
Minkowski is a family of distance metrics:

p = 1: Manhattan Distance
d = (Σ|xᵢ-yᵢ|¹)^(1/1) = Σ|xᵢ-yᵢ|

p = 2: Euclidean Distance
d = (Σ|xᵢ-yᵢ|²)^(1/2) = √[Σ(xᵢ-yᵢ)²]

p = ∞: Chebyshev Distance (Maximum difference)
d = max(|xᵢ-yᵢ|)

As p increases, the largest difference dominates more!
```

**Step-by-Step Example with p=3:**
```
Point A: (2, 5)
Point B: (6, 8)

Step 1: Calculate differences
|x₁ - y₁| = |6 - 2| = 4
|x₂ - y₂| = |8 - 5| = 3

Step 2: Raise to power p=3
|x₁ - y₁|³ = 4³ = 64
|x₂ - y₂|³ = 3³ = 27

Step 3: Sum
Σ|xᵢ - yᵢ|³ = 64 + 27 = 91

Step 4: Take cube root (1/3 power)
d = 91^(1/3) = ∛91 = 4.50

Compare:
p=1 (Manhattan): 4 + 3 = 7
p=2 (Euclidean): √(16+9) = 5
p=3 (Minkowski): ∛(64+27) = 4.50
p=∞ (Chebyshev): max(4,3) = 4
```

**Behavior of Different p Values:**
```
p=1: Treats all dimensions equally
     Distance = sum of all differences

p=2: Standard "straight-line" distance
     Penalizes large differences more than small ones

p>2: Emphasizes largest differences even more
     Useful when you care most about worst-case dimension

p→∞: Only the largest difference matters
     Distance = maximum difference across all dimensions
```

---

### 5. Weighted Voting - DEEP BREAKDOWN!

**Simple Majority Vote (Unweighted):**
```
K = 5
Neighbors: Apple, Apple, Orange, Orange, Orange
Votes: Apple=2, Orange=3
Prediction: Orange (majority wins)

Problem: Nearest neighbor (distance=1) and 
         farthest neighbor (distance=100) 
         both get 1 vote!
```

**Distance-Weighted Vote (Better!):**

**Formula**:
```
Weight for neighbor i = 1 / (distance_i + ε)

ε = small constant (e.g., 0.001) to avoid division by zero
```

**WHY This Formula?**

```
Closer neighbors should influence prediction MORE!

If distance = 1: weight = 1/(1+0.001) ≈ 1.0 (strong influence)
If distance = 10: weight = 1/(10+0.001) ≈ 0.1 (weak influence)
If distance = 100: weight = 1/(100+0.001) ≈ 0.01 (very weak)

Inverse relationship: distance ↑ → weight ↓
```

**Step-by-Step Example:**
```
K = 5, Test point: (165, 4)

5 Nearest Neighbors (with distances):
1. Apple   (d = 5.10)
2. Apple   (d = 5.39)
3. Apple   (d = 15.13)
4. Orange  (d = 15.52)
5. Orange  (d = 17.80)

Unweighted Vote:
Apple: 3 votes
Orange: 2 votes
→ Prediction: Apple

Weighted Vote (with ε=0.001):

Neighbor 1 (Apple, d=5.10):
weight₁ = 1/(5.10+0.001) = 1/5.101 = 0.196

Neighbor 2 (Apple, d=5.39):
weight₂ = 1/(5.39+0.001) = 1/5.391 = 0.185

Neighbor 3 (Apple, d=15.13):
weight₃ = 1/(15.13+0.001) = 1/15.131 = 0.066

Neighbor 4 (Orange, d=15.52):
weight₄ = 1/(15.52+0.001) = 1/15.521 = 0.064

Neighbor 5 (Orange, d=17.80):
weight₅ = 1/(17.80+0.001) = 1/17.801 = 0.056

Total weight for Apple:
W_Apple = 0.196 + 0.185 + 0.066 = 0.447

Total weight for Orange:
W_Orange = 0.064 + 0.056 = 0.120

Prediction: Apple (0.447 > 0.120)

Confidence: 0.447/(0.447+0.120) = 0.447/0.567 = 78.8%
```

**WHY Is Weighted Better?**
```
The 2 closest neighbors (distances 5.10 and 5.39) 
are both Apple and contribute weight = 0.381

The 2 Orange neighbors (distances 15.52 and 17.80)
are much farther and only contribute weight = 0.120

Weighted voting says: "Trust the closest neighbors more!"
This makes the prediction more robust!
```

---

### 6. Choosing K - THE MATH EXPLAINED!

**Rule of Thumb:**
```
K = √n

Where n = number of training samples
```

**WHY √n?**

```
Too small K (K=1):
- Overfitting! Noise affects prediction
- High variance (prediction changes a lot)
- Sensitive to outliers

Too large K (K=n):
- Underfitting! Always predicts majority class
- High bias (too simple)
- Ignores local patterns

K = √n balances bias-variance tradeoff!

Example:
n = 100 samples → K = √100 = 10
n = 1000 samples → K = √1000 ≈ 32
```

**K Should Be Odd (for Binary Classification):**
```
K = 4 (even):
Apple: 2 votes
Orange: 2 votes
→ TIE! Need tiebreaker (random or nearest)

K = 5 (odd):
Apple: 3 votes
Orange: 2 votes
→ Clear winner!

Use odd K to avoid ties!
```

---

## Symbol Dictionary

| Symbol | Name | Meaning |
|--------|------|---------|
| **K** | K | Number of neighbors to consider |
| **d** | Distance | Distance between two points |
| **√** | Square root | √x = number that gives x when squared |
| **Σ** | Sigma/Sum | Add all values together |
| **xᵢ** | X-sub-i | The i-th feature value |
| **p** | P | Power parameter (for Minkowski) |

---

## Choosing K (Very Important!)

### What happens with different K values?

**K = 1** (Only nearest neighbor):
```
Very sensitive to noise!
If nearest point is an outlier → Wrong prediction

Example:
- 1 noisy Orange near all Apples
- New point near that Orange
- Predicts Orange (wrong!)
```

**K = 3, 5, 7** (Small K):
```
Good for:
- Clear boundaries
- Less noisy data
- Faster computation

Risk: Still somewhat sensitive to outliers
```

**K = 20, 50, 100** (Large K):
```
Good for:
- Noisy data
- Smooth decision boundaries
- Stable predictions

Risk: 
- Might include too many distant points
- Blurs class boundaries
```

### Rule of Thumb:
```
K = √n  (where n = number of training samples)

For 100 samples: K ≈ 10
For 1000 samples: K ≈ 31

Always use ODD K for binary classification!
(Prevents ties: 2 vs 2 → Use 3 or 5 instead)
```

---

## Classification vs Regression

### Classification (Predicting Categories)

**Method**: Majority voting
```
K=5 neighbors:
- 3 Class A
- 2 Class B

Prediction: Class A (3 > 2)
```

**With weights** (closer neighbors matter more):
```
Neighbors:
1. Class A, distance=1 → weight=1/1=1.0
2. Class A, distance=2 → weight=1/2=0.5
3. Class B, distance=3 → weight=1/3=0.33

Weighted votes:
Class A: 1.0 + 0.5 = 1.5
Class B: 0.33

Prediction: Class A
```

### Regression (Predicting Numbers)

**Method**: Average of neighbors
```
K=3 neighbors with house prices:
- $200k
- $220k
- $210k

Prediction: (200 + 220 + 210) / 3 = $210k
```

**With weights**:
```
Weighted average = Σ(value × weight) / Σ(weights)
```

---

## Feature Scaling (CRITICAL!)

### Why Scaling is Essential for KNN

**Problem without scaling**:
```
Feature 1: Age (20-80 years)
Feature 2: Income ($20k-$200k)

Distance calculation:
Point A: (30 years, $50k)
Point B: (32 years, $100k)

d = √[(32-30)² + (100k-50k)²]
  = √[4 + 2,500,000,000]
  = √2,500,000,004
  ≈ 50,000

Income DOMINATES the distance!
Age difference of 2 years → ignored!
```

**Solution: Scale features to same range**

### Common Scaling Methods

**Min-Max Scaling** (0 to 1):
```
x_scaled = (x - x_min) / (x_max - x_min)

Example:
Age: 30 years (range: 20-80)
scaled = (30-20)/(80-20) = 10/60 = 0.167

Income: $50k (range: $20k-$200k)
scaled = (50-20)/(200-20) = 30/180 = 0.167

Now both features have equal importance!
```

**Standardization** (Mean=0, Std=1):
```
x_scaled = (x - μ) / σ

where:
μ = mean of feature
σ = standard deviation
```

---

## Advantages ✅

1. **Simple to understand** - Very intuitive concept
2. **No training phase** - Just stores data (lazy learning)
3. **Naturally handles multi-class** - Works with any number of classes
4. **Non-linear boundaries** - Can model complex patterns
5. **No assumptions** - Doesn't assume data distribution
6. **Effective for small datasets** - Works well even with few samples

---

## Disadvantages ❌

1. **Slow prediction** - Must calculate distance to ALL training points
2. **Memory intensive** - Stores entire training dataset
3. **Sensitive to irrelevant features** - All features affect distance equally
4. **Curse of dimensionality** - Performance degrades with many features
5. **Requires feature scaling** - Different scales ruin distance calculation
6. **No insight into data** - Can't extract rules or patterns

**Example of slowness**:
```
Training data: 1,000,000 samples
To predict 1 point: Calculate 1,000,000 distances!
To predict 10,000 points: 10 billion distance calculations!
```

---

## The Curse of Dimensionality

### What is it?

**As features increase, all points become equally far apart!**

**Example**:
```
2D space (2 features):
- Clear clusters
- Neighbors are close

10D space (10 features):
- Everything is far from everything
- "Nearest" neighbors aren't really near!

100D space:
- KNN breaks down
- All distances look similar
```

**Math explanation**:
```
In high dimensions:
- Volume of space grows exponentially
- Data becomes sparse
- Distance becomes meaningless

Distance ratio: d_max/d_min → 1 as dimensions ↑
(All points look equidistant!)
```

**Solution**: Use dimensionality reduction (PCA) first!

---

## When to Use KNN?

### ✅ Good For:
- Small to medium datasets (<10,000 samples)
- Low dimensional data (<20 features)
- Non-linear decision boundaries
- Multi-class problems
- When you need probability estimates
- Anomaly detection (outliers)

### ❌ Not Good For:
- Large datasets (too slow)
- High dimensional data (curse of dimensionality)
- Real-time predictions (too slow)
- When interpretability is critical
- Imbalanced datasets (majority class dominates)

---

## Handling Imbalanced Data

**Problem**:
```
Dataset: 95 Class A, 5 Class B
K = 10

Most neighborhoods have mostly Class A
Class B rarely gets predicted!
```

**Solutions**:

**1. Weighted KNN**:
```
Give more weight to minority class neighbors
```

**2. Adjust K**:
```
Use smaller K (like K=3) to focus on local patterns
```

**3. SMOTE** (Synthetic Minority Over-sampling):
```
Generate synthetic Class B samples
Balance the dataset before KNN
```

---

## Algorithm Complexity

### Time Complexity

**Training**: O(1)
- No training! Just stores data

**Prediction**: O(n × d)
- n = number of training samples
- d = number of features
- Must calculate distance to every point

**For K neighbors**: O(n × d + n log K)
- Calculate distances: O(n × d)
- Find K smallest: O(n log K)

### Space Complexity

**O(n × d)**
- Must store entire training dataset

**Optimization**: Use KD-Tree or Ball Tree
- Training: O(n log n)
- Prediction: O(log n) average case
- Only works well with low dimensions (<20)

---

## Quick Comparison

| Model | Training | Prediction | Interpretability | Accuracy |
|-------|----------|------------|------------------|----------|
| **KNN** | ⭐⭐⭐⭐⭐ Instant | ⭐⭐ Slow | ⭐⭐ Low | ⭐⭐⭐ Good |
| **Decision Tree** | ⭐⭐⭐ Fast | ⭐⭐⭐⭐⭐ Fast | ⭐⭐⭐⭐⭐ High | ⭐⭐⭐ Good |
| **Logistic Reg** | ⭐⭐⭐⭐ Fast | ⭐⭐⭐⭐⭐ Fast | ⭐⭐⭐⭐ High | ⭐⭐⭐ Good |
| **Random Forest** | ⭐⭐ Slow | ⭐⭐⭐ Medium | ⭐⭐ Low | ⭐⭐⭐⭐⭐ Excellent |

---

## Real-World Applications

1. **Recommendation Systems** - "Users similar to you also liked..."
2. **Image Recognition** - Find similar images
3. **Anomaly Detection** - Points far from all neighbors
4. **Handwriting Recognition** - MNIST digit classification
5. **Medical Diagnosis** - Find patients with similar symptoms
6. **Credit Scoring** - Compare to similar applicants
7. **Real Estate** - Price prediction based on similar houses

---

## Parameter Tuning Guide

### Key Parameters

**1. n_neighbors (K)**
```
Try: [3, 5, 7, 11, 15, 21]
Use cross-validation to find best K
```

**2. weights**
```
'uniform': All neighbors vote equally
'distance': Closer neighbors have more influence
```

**3. metric**
```
'euclidean': Standard distance (default)
'manhattan': City block distance
'minkowski': Generalized (with p parameter)
```

**4. algorithm**
```
'auto': Automatically choose best (recommended)
'brute': Calculate all distances (slow, accurate)
'kd_tree': Fast for low dimensions (<20)
'ball_tree': Fast for high dimensions
```

---

## Visualization of K Choice

```
K=1:                K=5:                K=15:
High variance       Balanced            High bias
 
●●●●●              ●●●●●              ●●●●●
●○●●●  → Red       ●○●●●  → Red       ●○●●●  → Blue
●●●●●              ●●●●●              ●●●●●
                   ○○○○○              ○○○○○
                   ○○○○○              ○○○○○

Overfitting        Good fit            Underfitting
```

---

## What's Next?

1. **scratch_implementation.py** - Build KNN from scratch
2. **library_implementation.py** - Use sklearn KNeighborsClassifier
3. **xai_explanation.py** - Visualize neighborhoods and decisions

Let's code! 🚀

---

## Quick Reference Card

```
Algorithm:
  1. Store training data (no actual "training")
  2. For new point:
     - Calculate distance to all training points
     - Find K nearest neighbors
     - Classification: Majority vote
     - Regression: Average value
  
Distance:
  Euclidean: d = √[Σ(xᵢ-yᵢ)²]
  Manhattan: d = Σ|xᵢ-yᵢ|
  
Choosing K:
  - Rule of thumb: K = √n
  - Use odd K for binary classification
  - Too small → overfitting
  - Too large → underfitting
  
Remember:
  ⚠️ ALWAYS scale features first!
  ⚠️ KNN is slow for large datasets
  ⚠️ Struggles with high dimensions
```
