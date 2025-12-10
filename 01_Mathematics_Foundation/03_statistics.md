# Statistics & Probability for Machine Learning 📊

## Why Statistics?

Statistics helps us **understand data** and make decisions under **uncertainty**. ML is all about learning patterns from noisy, uncertain data!

---

## Part 1: Descriptive Statistics

### 1.1 Mean (Average)

The **mean** is the sum of all values divided by the count.

**Formula:**
```
μ = (1/n) × ∑ᵢ₌₁ⁿ xᵢ = (x₁ + x₂ + ... + xₙ) / n
```

**Symbol breakdown:**
- **μ** (mu) = population mean
- **x̄** (x-bar) = sample mean
- **n** = number of values
- **∑** = sum

**Example:**
```
Data: [2, 4, 6, 8, 10]
Mean = (2+4+6+8+10)/5 = 30/5 = 6
```

**Python:**
```python
import numpy as np

data = np.array([2, 4, 6, 8, 10])

# Method 1: NumPy
mean = np.mean(data)

# Method 2: Manual
mean = np.sum(data) / len(data)

print(f"Mean: {mean}")  # 6.0
```

**When to use:** Typical/average value, but sensitive to outliers

---

### 1.2 Median (Middle Value)

The **median** is the middle value when data is sorted.

**Steps:**
1. Sort the data
2. If odd count: middle value
3. If even count: average of two middle values

**Example:**
```
Data: [1, 3, 7, 10, 12]
Median = 7 (middle value)

Data: [1, 3, 7, 10]
Median = (3+7)/2 = 5
```

**Python:**
```python
data = np.array([1, 3, 7, 10, 12])
median = np.median(data)
print(f"Median: {median}")  # 7.0
```

**When to use:** Robust to outliers, better for skewed data

---

### 1.3 Mode (Most Common)

The **mode** is the most frequently occurring value.

**Example:**
```
Data: [1, 2, 2, 3, 4, 2, 5]
Mode = 2 (appears 3 times)
```

**Python:**
```python
from scipy import stats

data = np.array([1, 2, 2, 3, 4, 2, 5])
mode = stats.mode(data, keepdims=True)
print(f"Mode: {mode.mode[0]}")  # 2
```

---

### 1.4 Variance (Spread)

**Variance** measures how spread out the data is from the mean.

**Formula:**
```
σ² = (1/n) × ∑ᵢ₌₁ⁿ (xᵢ - μ)²
```

**Symbol breakdown:**
- **σ²** (sigma squared) = population variance
- **s²** = sample variance
- **(xᵢ - μ)** = deviation from mean
- **Squared** = make all positive

**Steps:**
1. Calculate mean
2. Find each deviation from mean
3. Square each deviation
4. Average the squared deviations

**Example:**
```
Data: [2, 4, 6]
Mean = 4

Deviations: [2-4, 4-4, 6-4] = [-2, 0, 2]
Squared: [4, 0, 4]
Variance = (4+0+4)/3 = 8/3 ≈ 2.67
```

**Python:**
```python
data = np.array([2, 4, 6])

# Method 1: NumPy
variance = np.var(data)

# Method 2: Manual
mean = np.mean(data)
squared_deviations = (data - mean) ** 2
variance = np.mean(squared_deviations)

print(f"Variance: {variance:.2f}")  # 2.67
```

**Intuition:** 
- Small variance = data clustered near mean
- Large variance = data spread out

---

### 1.5 Standard Deviation

**Standard deviation** is the square root of variance (same units as data).

**Formula:**
```
σ = √(σ²) = √((1/n) × ∑ᵢ₌₁ⁿ (xᵢ - μ)²)
```

**Example:**
```
Variance = 2.67
Std Dev = √2.67 ≈ 1.63
```

**Python:**
```python
data = np.array([2, 4, 6])

# Method 1: NumPy
std = np.std(data)

# Method 2: Manual
variance = np.var(data)
std = np.sqrt(variance)

print(f"Standard Deviation: {std:.2f}")  # 1.63
```

**68-95-99.7 Rule** (for normal distribution):
- 68% of data within 1 std dev of mean
- 95% within 2 std devs
- 99.7% within 3 std devs

---

## Part 2: Probability

### 2.1 What is Probability?

**Probability** is a number between 0 and 1 representing likelihood.

- **P(A) = 0** = impossible
- **P(A) = 1** = certain
- **P(A) = 0.5** = 50-50 chance

**Formula:**
```
P(Event) = (Number of favorable outcomes) / (Total number of outcomes)
```

**Example:**
```
Probability of rolling a 6 on a die:
P(6) = 1/6 ≈ 0.167 or 16.7%
```

---

### 2.2 Joint Probability

**P(A and B)** = probability both A and B occur

**Formula (independent events):**
```
P(A ∩ B) = P(A) × P(B)
```

**Symbol:** ∩ means "and" or "intersection"

**Example:**
```
P(Coin=Heads) = 0.5
P(Die=6) = 1/6
P(Heads AND 6) = 0.5 × (1/6) ≈ 0.083
```

---

### 2.3 Conditional Probability

**P(A|B)** = probability of A given that B occurred

**Symbol:** | means "given that"

**Formula:**
```
P(A|B) = P(A ∩ B) / P(B)
```

**Example:**
```
P(Rain | Cloudy) = "Probability of rain, given it's cloudy"
```

**Python Example:**
```python
# Dataset: Weather
# Cloudy: 10 days, Rainy: 6 days, Both: 4 days

P_cloudy = 10/30  # 10 out of 30 days
P_rain_and_cloudy = 4/30
P_rain_given_cloudy = P_rain_and_cloudy / P_cloudy

print(f"P(Rain|Cloudy) = {P_rain_given_cloudy:.2f}")  # 0.40 or 40%
```

---

### 2.4 Bayes' Theorem (VERY IMPORTANT!)

**Bayes' theorem** lets us reverse conditional probabilities.

**Formula:**
```
P(A|B) = (P(B|A) × P(A)) / P(B)
```

**English:** 
```
P(Cause|Effect) = (P(Effect|Cause) × P(Cause)) / P(Effect)
```

**Example: Medical Test**
```
- Disease prevalence: P(Disease) = 0.01 (1%)
- Test accuracy: P(Positive|Disease) = 0.99 (99%)
- False positive: P(Positive|No Disease) = 0.05 (5%)

Question: If test positive, what's probability of having disease?

P(Disease|Positive) = ?
```

**Solution:**
```python
# Given
P_disease = 0.01
P_positive_given_disease = 0.99
P_no_disease = 0.99
P_positive_given_no_disease = 0.05

# Calculate P(Positive) using law of total probability
P_positive = (P_positive_given_disease * P_disease + 
              P_positive_given_no_disease * P_no_disease)

# Bayes' theorem
P_disease_given_positive = (P_positive_given_disease * P_disease) / P_positive

print(f"P(Disease|Positive) = {P_disease_given_positive:.4f}")
# Output: 0.1667 or 16.67%

print("\nSurprising! Even with positive test, only 16.67% chance of disease!")
print("This is because the disease is rare (1% prevalence).")
```

**Why important for ML?**
- **Naive Bayes Classifier** uses this directly
- **Bayesian inference** for updating beliefs
- **Spam filters** use Bayes' theorem

---

## Part 3: Probability Distributions

### 3.1 Random Variables

A **random variable** is a variable whose value is determined by chance.

**Types:**
- **Discrete:** Countable values (coin flips, dice rolls)
- **Continuous:** Any value in a range (height, temperature)

**Notation:**
- Capital letter: X (the random variable)
- Lowercase: x (a specific value)

---

### 3.2 Probability Mass Function (PMF)

For **discrete** random variables.

**PMF:** P(X = x) = probability that X equals x

**Example: Fair Die**
```
P(X = 1) = 1/6
P(X = 2) = 1/6
...
P(X = 6) = 1/6
```

**Python:**
```python
import matplotlib.pyplot as plt

# Die rolls
outcomes = [1, 2, 3, 4, 5, 6]
probabilities = [1/6] * 6

plt.bar(outcomes, probabilities)
plt.xlabel('Outcome')
plt.ylabel('Probability')
plt.title('PMF of Fair Die')
plt.savefig('pmf_die.png')
plt.close()
```

---

### 3.3 Probability Density Function (PDF)

For **continuous** random variables.

**PDF:** f(x) = probability density at x

**Note:** P(X = exactly x) = 0 for continuous variables!
Instead: P(a < X < b) = area under PDF from a to b

---

### 3.4 Normal Distribution (Gaussian)

**Most important distribution in ML!**

**Formula:**
```
f(x) = (1 / (σ√(2π))) × e^(-(x-μ)²/(2σ²))
```

**Symbol breakdown:**
- **μ** = mean (center)
- **σ** = standard deviation (spread)
- **π** = 3.14159...
- **e** = 2.71828...

**Notation:** X ~ N(μ, σ²) (read: "X follows a normal distribution with mean μ and variance σ²")

**Properties:**
- Bell-shaped, symmetric
- Mean = Median = Mode
- 68-95-99.7 rule

**Python:**
```python
from scipy import stats
import matplotlib.pyplot as plt

# Create normal distribution
mu = 0      # mean
sigma = 1   # standard deviation
x = np.linspace(-4, 4, 1000)
y = stats.norm.pdf(x, mu, sigma)

# Plot
plt.figure(figsize=(10, 6))
plt.plot(x, y, linewidth=2)
plt.fill_between(x, y, alpha=0.3)
plt.xlabel('x')
plt.ylabel('Probability Density')
plt.title(f'Normal Distribution: μ={mu}, σ={sigma}')
plt.grid(True, alpha=0.3)
plt.savefig('normal_distribution.png')
plt.close()

# Generate random samples
samples = np.random.normal(mu, sigma, 1000)
print(f"Sample mean: {np.mean(samples):.2f}")
print(f"Sample std: {np.std(samples):.2f}")
```

**Why important?**
- **Central Limit Theorem:** Averages tend toward normal
- **Many natural phenomena** follow normal distribution
- **Assumption** in many ML algorithms

---

### 3.5 Bernoulli Distribution

**Binary outcome:** Success (1) or Failure (0)

**PMF:**
```
P(X = 1) = p
P(X = 0) = 1 - p
```

**Example:** Coin flip (p = 0.5)

**Python:**
```python
# Coin flip
p = 0.5  # probability of heads
flip = np.random.binomial(n=1, p=p)  # 0 or 1
print(f"Flip result: {flip}")

# 10 flips
flips = np.random.binomial(n=1, p=p, size=10)
print(f"10 flips: {flips}")
```

**Use in ML:**
- **Binary classification** (cat vs dog)
- **Logistic regression** output

---

### 3.6 Binomial Distribution

**n independent Bernoulli trials**

**PMF:**
```
P(X = k) = C(n,k) × p^k × (1-p)^(n-k)
```

**Symbol breakdown:**
- **n** = number of trials
- **k** = number of successes
- **p** = probability of success
- **C(n,k)** = "n choose k" = n!/(k!(n-k)!)

**Example:** Flip coin 10 times, count heads

**Python:**
```python
# 10 coin flips
n = 10      # number of flips
p = 0.5     # probability of heads
k = 6       # exactly 6 heads

prob = stats.binom.pmf(k, n, p)
print(f"P(exactly {k} heads in {n} flips) = {prob:.4f}")

# Simulate
results = np.random.binomial(n, p, size=10000)
plt.hist(results, bins=range(0, n+2), density=True, alpha=0.7, edgecolor='black')
plt.xlabel('Number of Heads')
plt.ylabel('Probability')
plt.title(f'Binomial Distribution: n={n}, p={p}')
plt.savefig('binomial.png')
plt.close()
```

---

## Part 4: Statistical Measures

### 4.1 Covariance

**Covariance** measures how two variables change together.

**Formula:**
```
Cov(X,Y) = (1/n) × ∑ᵢ₌₁ⁿ (xᵢ - x̄)(yᵢ - ȳ)
```

**Interpretation:**
- **Positive:** Both increase together
- **Negative:** One increases, other decreases  
- **Zero:** No linear relationship

**Example:**
```
Study hours: [1, 2, 3, 4, 5]
Test scores:  [50, 55, 65, 70, 80]

Positive covariance → More study = higher score
```

**Python:**
```python
study_hours = np.array([1, 2, 3, 4, 5])
test_scores = np.array([50, 55, 65, 70, 80])

# Method 1: NumPy
cov_matrix = np.cov(study_hours, test_scores)
covariance = cov_matrix[0, 1]

# Method 2: Manual
mean_hours = np.mean(study_hours)
mean_scores = np.mean(test_scores)
covariance = np.mean((study_hours - mean_hours) * (test_scores - mean_scores))

print(f"Covariance: {covariance:.2f}")
```

**Problem:** Scale-dependent (hard to interpret)

---

### 4.2 Correlation

**Correlation** is normalized covariance (always between -1 and 1).

**Formula:**
```
ρ(X,Y) = Cov(X,Y) / (σₓ × σᵧ)
```

**Symbol:** ρ (rho) = population correlation

**Interpretation:**
- **+1:** Perfect positive correlation
- **0:** No correlation
- **-1:** Perfect negative correlation

**Python:**
```python
study_hours = np.array([1, 2, 3, 4, 5])
test_scores = np.array([50, 55, 65, 70, 80])

# Pearson correlation
correlation = np.corrcoef(study_hours, test_scores)[0, 1]
print(f"Correlation: {correlation:.4f}")  # Should be close to 1

# Visualize
plt.scatter(study_hours, test_scores)
plt.xlabel('Study Hours')
plt.ylabel('Test Score')
plt.title(f'Correlation: {correlation:.2f}')
plt.savefig('correlation.png')
plt.close()
```

**Why important?**
- **Feature selection:** Remove highly correlated features
- **Relationship strength:** Understand dependencies
- **Linear regression:** Measures fit quality

---

### 4.3 Expected Value

**Expected value** is the average over the long run.

**Formula:**
```
E[X] = ∑ xᵢ × P(xᵢ)  (discrete)
E[X] = ∫ x × f(x) dx   (continuous)
```

**Example: Die Roll**
```
E[Die] = 1×(1/6) + 2×(1/6) + 3×(1/6) + 4×(1/6) + 5×(1/6) + 6×(1/6)
       = (1+2+3+4+5+6)/6 = 21/6 = 3.5
```

**Python:**
```python
outcomes = np.array([1, 2, 3, 4, 5, 6])
probabilities = np.array([1/6] * 6)
expected_value = np.sum(outcomes * probabilities)
print(f"Expected value of die roll: {expected_value}")  # 3.5
```

---

## Part 5: Hypothesis Testing

### 5.1 Null Hypothesis (H₀)

**Null hypothesis (H₀):** Default assumption (usually "no effect")

**Alternative hypothesis (H₁):** What we're testing for

**Example:**
- H₀: New drug has no effect
- H₁: New drug does have effect

---

### 5.2 P-Value

**P-value:** Probability of seeing data this extreme if H₀ is true

**Interpretation:**
- Small p-value (< 0.05) → Reject H₀ (effect is real)
- Large p-value (≥ 0.05) → Fail to reject H₀ (not enough evidence)

**Common threshold:** α = 0.05 (5% significance level)

---

### 5.3 T-Test

**T-test:** Compare means of two groups

**Python:**
```python
# Two groups: control and treatment
control = np.random.normal(100, 15, 30)
treatment = np.random.normal(110, 15, 30)

# Perform t-test
t_stat, p_value = stats.ttest_ind(control, treatment)

print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")

if p_value < 0.05:
    print("Reject H₀: Groups are significantly different")
else:
    print("Fail to reject H₀: No significant difference")
```

---

## Summary Table

| Concept | Formula | Use in ML |
|---------|---------|-----------|
| Mean | μ = ∑xᵢ/n | Feature centering |
| Variance | σ² = ∑(xᵢ-μ)²/n | Feature scaling |
| Std Dev | σ = √σ² | Normalization |
| Covariance | Cov(X,Y) = E[(X-μₓ)(Y-μᵧ)] | Feature correlation |
| Correlation | ρ = Cov(X,Y)/(σₓσᵧ) | Feature selection |
| Normal Dist | N(μ,σ²) | Assumption in many models |
| Bayes' Theorem | P(A\|B) = P(B\|A)P(A)/P(B) | Naive Bayes classifier |

---

## Next Steps

Practice everything in:
- `04_practice.py` - Code all concepts
- `02_Linear_Regression/` - Apply to real ML!

**You now have all the mathematical foundations! Time to build ML models!** 🎉
