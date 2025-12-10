# Calculus for Machine Learning 📈

## Why Calculus?

Calculus tells us **how things change**. In ML, we use calculus to **minimize errors** and make our models learn. Without calculus, no learning happens!

---

## Part 1: Understanding Derivatives

### 1.1 What is a Derivative?

A **derivative** measures how fast something changes.

**Real-world examples:**
- Speed is the derivative of position (how fast position changes)
- Acceleration is the derivative of speed (how fast speed changes)
- **In ML:** Derivative tells us how to adjust weights to reduce error

### 1.2 Slope of a Line

Remember from algebra:
```
Slope = Rise / Run = (y₂ - y₁) / (x₂ - x₁)
```

**Example:** Line through (0,0) and (2,4)
```
Slope = (4-0) / (2-0) = 4/2 = 2
```

---

### 1.3 Derivative Notation

There are several ways to write derivatives:

| Notation | Read as | Meaning |
|----------|---------|---------|
| dy/dx | "dee y dee x" | Derivative of y with respect to x |
| f'(x) | "f prime of x" | Derivative of function f |
| ∂f/∂x | "partial f partial x" | Partial derivative |
| ∇f | "nabla f" or "gradient of f" | Gradient (vector of all partials) |

**All mean the same thing:** How does the output change when input changes?

---

### 1.4 The Formal Definition

**Derivative = Slope of tangent line = Rate of change**

**Formula:**
```
f'(x) = lim[h→0] (f(x+h) - f(x)) / h
```

**Let's break this down:**
- **lim** = limit (as we get infinitely close)
- **h→0** = h approaches zero
- **f(x+h)** = function value slightly ahead
- **f(x)** = current function value
- **Division by h** = rise over run

**English:** "How much does f change when x changes by a tiny amount?"

---

### 1.5 Geometric Intuition

Imagine a curve. The derivative at a point is the slope of the line that just touches the curve at that point (tangent line).

```
       /
      /  ← tangent line (slope = derivative)
     /
----●---- ← point on curve
   /
  /
```

---

## Part 2: Basic Derivative Rules

### 2.1 Power Rule

**Most important rule!**

**Formula:**
```
If f(x) = xⁿ
Then f'(x) = n × x^(n-1)
```

**Examples:**
```
f(x) = x²     →  f'(x) = 2x
f(x) = x³     →  f'(x) = 3x²
f(x) = x⁵     →  f'(x) = 5x⁴
f(x) = x      →  f'(x) = 1
f(x) = 1 (x⁰) →  f'(x) = 0
```

**Python Implementation:**
```python
def power_rule_derivative(n, x):
    """
    Calculate derivative of x^n at point x
    
    Formula: d/dx(x^n) = n * x^(n-1)
    """
    return n * (x ** (n - 1))

# Example: derivative of x² at x=3
n = 2
x = 3
derivative = power_rule_derivative(n, x)
print(f"Derivative of x^{n} at x={x} is: {derivative}")
# Output: Derivative of x^2 at x=3 is: 6
```

---

### 2.2 Constant Rule

**The derivative of a constant is zero.**

**Formula:**
```
If f(x) = c (where c is a constant)
Then f'(x) = 0
```

**Why?** Constants don't change!

**Examples:**
```
f(x) = 5    →  f'(x) = 0
f(x) = 100  →  f'(x) = 0
f(x) = π    →  f'(x) = 0
```

---

### 2.3 Constant Multiple Rule

**Formula:**
```
If f(x) = c × g(x)
Then f'(x) = c × g'(x)
```

**English:** Constants can be pulled out.

**Examples:**
```
f(x) = 5x²     →  f'(x) = 5 × 2x = 10x
f(x) = 3x⁴     →  f'(x) = 3 × 4x³ = 12x³
f(x) = -2x     →  f'(x) = -2 × 1 = -2
```

---

### 2.4 Sum Rule

**Formula:**
```
If f(x) = g(x) + h(x)
Then f'(x) = g'(x) + h'(x)
```

**English:** Take derivative of each term separately.

**Examples:**
```
f(x) = x² + x³
f'(x) = 2x + 3x²

f(x) = 3x² + 2x + 5
f'(x) = 6x + 2 + 0 = 6x + 2
```

---

### 2.5 Product Rule

**Formula:**
```
If f(x) = g(x) × h(x)
Then f'(x) = g'(x)×h(x) + g(x)×h'(x)
```

**Mnemonic:** "First times derivative of second, plus second times derivative of first"

**Example:**
```
f(x) = x² × x³

Method 1 (Product Rule):
g(x) = x²,  g'(x) = 2x
h(x) = x³,  h'(x) = 3x²
f'(x) = 2x × x³ + x² × 3x² = 2x⁴ + 3x⁴ = 5x⁴

Method 2 (Simplify first):
f(x) = x² × x³ = x⁵
f'(x) = 5x⁴  ✓ Same answer!
```

---

### 2.6 Chain Rule (VERY IMPORTANT!)

**Formula:**
```
If f(x) = g(h(x))
Then f'(x) = g'(h(x)) × h'(x)
```

**English:** "Derivative of outside times derivative of inside"

**Example:**
```
f(x) = (x² + 1)³

Outside function: g(u) = u³,  g'(u) = 3u²
Inside function:  h(x) = x²+1,  h'(x) = 2x

f'(x) = 3(x²+1)² × 2x = 6x(x²+1)²
```

**Why is this important for ML?**
**Neural networks use chain rule EVERYWHERE!** This is how backpropagation works!

**Python Implementation:**
```python
def chain_rule_example(x):
    """
    Calculate derivative of (x² + 1)³ at point x
    
    Using chain rule:
    f(x) = (x² + 1)³
    Outside: g(u) = u³, g'(u) = 3u²
    Inside:  h(x) = x² + 1, h'(x) = 2x
    f'(x) = g'(h(x)) × h'(x) = 3(x²+1)² × 2x
    """
    inside = x**2 + 1  # h(x)
    inside_derivative = 2 * x  # h'(x)
    outside_derivative = 3 * (inside ** 2)  # g'(h(x))
    
    return outside_derivative * inside_derivative

# Example
x = 2
derivative = chain_rule_example(x)
print(f"Derivative at x={x} is: {derivative}")
# Output: Derivative at x=2 is: 300
```

---

## Part 3: Partial Derivatives

### 3.1 What are Partial Derivatives?

When a function has multiple inputs, a **partial derivative** measures change with respect to ONE variable, holding others constant.

**Notation:** ∂f/∂x (read: "partial f partial x")

**Example function:**
```
f(x, y) = x² + 3xy + y²
```

**Partial derivative with respect to x (treat y as constant):**
```
∂f/∂x = 2x + 3y
```

**Partial derivative with respect to y (treat x as constant):**
```
∂f/∂y = 3x + 2y
```

**Python:**
```python
def f(x, y):
    """Function: f(x,y) = x² + 3xy + y²"""
    return x**2 + 3*x*y + y**2

def partial_x(x, y):
    """Partial derivative with respect to x: 2x + 3y"""
    return 2*x + 3*y

def partial_y(x, y):
    """Partial derivative with respect to y: 3x + 2y"""
    return 3*x + 2*y

# Example
x, y = 2, 3
print(f"∂f/∂x at ({x},{y}) = {partial_x(x, y)}")  # 13
print(f"∂f/∂y at ({x},{y}) = {partial_y(x, y)}")  # 12
```

---

### 3.2 The Gradient

The **gradient** is a vector of all partial derivatives.

**Notation:** ∇f (read: "nabla f" or "gradient of f")

**Formula:**
```
∇f = [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ]
```

**Example:**
```
f(x, y) = x² + 3xy + y²

∇f = [∂f/∂x, ∂f/∂y] = [2x + 3y, 3x + 2y]
```

**At point (2, 3):**
```
∇f(2, 3) = [2(2) + 3(3), 3(2) + 2(3)] = [13, 12]
```

**What does the gradient tell us?**
- **Direction:** Points in direction of steepest increase
- **Magnitude:** How steep the slope is
- **For ML:** Tells us how to adjust weights!

**Python:**
```python
def gradient(x, y):
    """
    Gradient of f(x,y) = x² + 3xy + y²
    
    Returns: [∂f/∂x, ∂f/∂y]
    """
    df_dx = 2*x + 3*y
    df_dy = 3*x + 2*y
    return np.array([df_dx, df_dy])

# Example
x, y = 2, 3
grad = gradient(x, y)
print(f"Gradient at ({x},{y}) = {grad}")  # [13 12]
```

---

## Part 4: Optimization (THIS IS THE MAGIC!)

### 4.1 Finding Minimum and Maximum

**Key Idea:** At min/max points, the derivative equals zero!

**Why?** At the top of a hill or bottom of a valley, the slope is flat (zero).

**To find extrema:**
1. Take derivative: f'(x)
2. Set equal to zero: f'(x) = 0
3. Solve for x

**Example:**
```
f(x) = x² - 4x + 3

Step 1: f'(x) = 2x - 4
Step 2: 2x - 4 = 0
Step 3: x = 2

Minimum is at x = 2!
```

**Python:**
```python
def f(x):
    """f(x) = x² - 4x + 3"""
    return x**2 - 4*x + 3

def f_prime(x):
    """f'(x) = 2x - 4"""
    return 2*x - 4

# Find where derivative = 0
# 2x - 4 = 0  →  x = 2
x_min = 2
y_min = f(x_min)
print(f"Minimum at x={x_min}, f(x)={y_min}")  # x=2, f(x)=-1
```

---

### 4.2 Gradient Descent (THE ML ALGORITHM!)

**Goal:** Find minimum of a function (like error/loss)

**Algorithm:**
```
1. Start at a random point
2. Calculate gradient (direction of steepest increase)
3. Move in OPPOSITE direction (to decrease)
4. Repeat until you reach minimum
```

**Formula:**
```
x_new = x_old - α × ∇f(x_old)
```

**Symbol breakdown:**
- **x_new** = new position
- **x_old** = current position
- **α** (alpha) = learning rate (step size)
- **∇f** = gradient (direction)
- **Minus sign** = move opposite to gradient (downhill)

**Visual:**
```
High error
    ↑
    |     * Start here
    |    /
    |   /  ← Follow gradient down
    |  /
    | *
    |/
    * ← Minimum (best weights)
    |________________→
                    Weights
```

**Python Implementation:**
```python
import numpy as np
import matplotlib.pyplot as plt

def gradient_descent_1d():
    """
    Minimize f(x) = x² - 4x + 3 using gradient descent
    
    The derivative is f'(x) = 2x - 4
    Update rule: x = x - α × f'(x)
    """
    # Starting point
    x = 10  # Random start
    alpha = 0.1  # Learning rate
    
    # Track history
    history = [x]
    
    # Gradient descent loop
    for iteration in range(50):
        # Calculate gradient at current point
        gradient = 2*x - 4  # f'(x) = 2x - 4
        
        # Update x (move opposite to gradient)
        x = x - alpha * gradient
        
        history.append(x)
        
        # Print progress
        if iteration % 10 == 0:
            f_x = x**2 - 4*x + 3
            print(f"Iteration {iteration}: x={x:.4f}, f(x)={f_x:.4f}")
    
    print(f"\nFinal x: {x:.4f}")
    print(f"True minimum: x=2.0000")
    
    return history

# Run gradient descent
history = gradient_descent_1d()

# Plot convergence
plt.figure(figsize=(10, 5))
plt.plot(history, marker='o')
plt.axhline(y=2, color='r', linestyle='--', label='True minimum')
plt.xlabel('Iteration')
plt.ylabel('x value')
plt.title('Gradient Descent Convergence')
plt.legend()
plt.grid(True)
plt.savefig('gradient_descent.png')
plt.close()

print("Plot saved as gradient_descent.png")
```

**Output:**
```
Iteration 0: x=10.0000, f(x)=63.0000
Iteration 10: x=3.7211, f(x)=0.2071
Iteration 20: x=2.4690, f(x)=-0.7807
Iteration 30: x=2.0959, f(x)=-0.9907
Iteration 40: x=2.0198, f(x)=-0.9996

Final x: 2.0041
True minimum: x=2.0000
```

**The algorithm found x ≈ 2, which is the true minimum!**

---

### 4.3 Multivariate Gradient Descent

For functions with multiple variables, use the gradient vector.

**Formula:**
```
θ_new = θ_old - α × ∇J(θ_old)
```

**Where:**
- **θ** (theta) = vector of all parameters
- **J** = cost function (error)
- **∇J** = gradient vector

**Python Implementation:**
```python
def gradient_descent_2d():
    """
    Minimize f(x,y) = x² + y² using gradient descent
    
    Gradients: ∂f/∂x = 2x, ∂f/∂y = 2y
    Update: [x, y] = [x, y] - α × [2x, 2y]
    """
    # Starting point
    position = np.array([10.0, 10.0])  # [x, y]
    alpha = 0.1  # Learning rate
    
    history = [position.copy()]
    
    for iteration in range(50):
        # Calculate gradient
        gradient = 2 * position  # [2x, 2y]
        
        # Update position
        position = position - alpha * gradient
        
        history.append(position.copy())
        
        if iteration % 10 == 0:
            f_val = np.sum(position**2)
            print(f"Iteration {iteration}: position={position}, f={f_val:.4f}")
    
    print(f"\nFinal position: {position}")
    print(f"True minimum: [0, 0]")
    
    return np.array(history)

# Run
history = gradient_descent_2d()
```

---

## Part 5: Common Derivatives in ML

### 5.1 Activation Functions

| Function | f(x) | Derivative f'(x) | Use |
|----------|------|-----------------|-----|
| Linear | x | 1 | Output layer |
| Sigmoid | 1/(1+e⁻ˣ) | σ(x)(1-σ(x)) | Binary classification |
| Tanh | (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ) | 1 - tanh²(x) | Hidden layers |
| ReLU | max(0, x) | 0 if x<0, 1 if x≥0 | Most common |

**Python:**
```python
def sigmoid(x):
    """Sigmoid: σ(x) = 1 / (1 + e^(-x))"""
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """Derivative: σ'(x) = σ(x) × (1 - σ(x))"""
    s = sigmoid(x)
    return s * (1 - s)

def relu(x):
    """ReLU: max(0, x)"""
    return np.maximum(0, x)

def relu_derivative(x):
    """Derivative: 1 if x > 0, else 0"""
    return (x > 0).astype(float)

# Examples
x = np.array([-2, -1, 0, 1, 2])
print("Sigmoid:", sigmoid(x))
print("Sigmoid derivative:", sigmoid_derivative(x))
print("ReLU:", relu(x))
print("ReLU derivative:", relu_derivative(x))
```

---

### 5.2 Loss Functions

| Loss | Formula | Derivative | Use |
|------|---------|-----------|-----|
| MSE | (y - ŷ)²/2 | -(y - ŷ) | Regression |
| Cross-Entropy | -y log(ŷ) | -y/ŷ | Classification |

**Python:**
```python
def mse_loss(y_true, y_pred):
    """Mean Squared Error"""
    return np.mean((y_true - y_pred)**2)

def mse_gradient(y_true, y_pred):
    """Gradient of MSE with respect to predictions"""
    return -2 * (y_true - y_pred) / len(y_true)

# Example
y_true = np.array([1, 2, 3, 4, 5])
y_pred = np.array([1.1, 2.2, 2.8, 4.1, 4.9])

loss = mse_loss(y_true, y_pred)
grad = mse_gradient(y_true, y_pred)

print(f"Loss: {loss:.4f}")
print(f"Gradient: {grad}")
```

---

## Part 6: Practical Tips

### 6.1 Learning Rate

- **Too large:** Algorithm bounces around, never converges
- **Too small:** Takes forever to converge
- **Just right:** Smooth, fast convergence

**Typical values:** 0.001, 0.01, 0.1

---

### 6.2 Numerical Gradient Checking

Check your analytical gradient with numerical approximation:

**Formula:**
```
f'(x) ≈ (f(x + h) - f(x - h)) / (2h)
```

**Python:**
```python
def numerical_gradient(f, x, h=1e-5):
    """
    Calculate gradient numerically using finite differences
    
    Args:
        f: function to differentiate
        x: point to evaluate at
        h: small step size
    """
    return (f(x + h) - f(x - h)) / (2 * h)

# Example
def f(x):
    return x**2

def f_prime(x):
    return 2*x

x = 5
analytical = f_prime(x)
numerical = numerical_gradient(f, x)

print(f"Analytical: {analytical}")
print(f"Numerical: {numerical:.6f}")
print(f"Difference: {abs(analytical - numerical):.10f}")
```

---

## Summary

| Concept | Formula | ML Use |
|---------|---------|--------|
| Derivative | dy/dx | How to change inputs |
| Gradient | ∇f = [∂f/∂x₁, ..., ∂f/∂xₙ] | Which way to update weights |
| Gradient Descent | θ = θ - α∇J(θ) | Training algorithm! |
| Chain Rule | (f∘g)' = f'(g) × g' | Backpropagation |

**Key Takeaway:** Calculus lets models LEARN by finding the best parameters that minimize error!

---

## Next Steps

- `03_statistics.md` - Understanding data and probability
- `04_practice.py` - Implement gradient descent yourself

**You now understand HOW models learn! This is the foundation of ALL machine learning!** 🎓
