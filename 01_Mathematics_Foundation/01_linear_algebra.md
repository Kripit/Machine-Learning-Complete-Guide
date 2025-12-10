# Linear Algebra for Machine Learning 🔢

## Why Linear Algebra?

Machine Learning works with **data in tables**. Linear algebra is the mathematics of tables (matrices) and lists (vectors). It's the foundation of EVERYTHING in ML.

---

## Part 1: Scalars, Vectors, Matrices, and Tensors

### 1.1 Scalars - Single Numbers

A **scalar** is just a single number.

```
Examples:
x = 5
y = 3.14
temperature = 98.6
```

**Mathematical notation:** x ∈ ℝ (read: "x is an element of the real numbers")

---

### 1.2 Vectors - Lists of Numbers

A **vector** is an ordered list of numbers.

#### Example: A house with 3 features
```
house = [1500, 3, 2]  # [square_feet, bedrooms, bathrooms]
```

**Mathematical notation:**
```
x = [x₁]    or    x = [x₁, x₂, x₃]ᵀ
    [x₂]
    [x₃]
```

- x₁, x₂, x₃ are **components** or **elements**
- The subscript (₁, ₂, ₃) is the **index**
- ᵀ means **transpose** (we'll explain this soon)

#### Vector in Python:
```python
import numpy as np

# Create a vector
house = np.array([1500, 3, 2])
print(house)  # [1500 3 2]
print(house.shape)  # (3,) - means 3 elements
```

**Mathematical notation:** x ∈ ℝ³ (read: "x is a vector in 3-dimensional real space")

---

### 1.3 Matrices - Tables of Numbers

A **matrix** is a 2D grid of numbers.

#### Example: 3 houses with 3 features each
```
houses = [
    [1500, 3, 2],  # House 1
    [2000, 4, 3],  # House 2
    [1200, 2, 1]   # House 3
]
```

**Mathematical notation:**
```
    [a₁₁  a₁₂  a₁₃]
A = [a₂₁  a₂₂  a₂₃]
    [a₃₁  a₃₂  a₃₃]
```

- **aᵢⱼ** means: element at row i, column j
- **a₂₃** = element at row 2, column 3
- First subscript = row, Second subscript = column

#### Matrix in Python:
```python
houses = np.array([
    [1500, 3, 2],
    [2000, 4, 3],
    [1200, 2, 1]
])
print(houses.shape)  # (3, 3) - 3 rows, 3 columns
print(houses[1, 2])  # 3 - element at row 1 (0-indexed), column 2
```

**Mathematical notation:** A ∈ ℝᵐˣⁿ (read: "A is a matrix with m rows and n columns")

---

### 1.4 Tensors - Multi-dimensional Arrays

A **tensor** is a multi-dimensional array. Think of it as a stack of matrices.

#### Example: Images
```
An RGB image of 256x256 pixels = tensor of shape (256, 256, 3)
- 256 rows
- 256 columns  
- 3 color channels (Red, Green, Blue)
```

**In ML:**
- Scalar = 0D tensor (just a number)
- Vector = 1D tensor (list)
- Matrix = 2D tensor (table)
- Tensor = 3D+ array (stack of tables)

---

## Part 2: Vector Operations

### 2.1 Vector Addition

**Rule:** Add corresponding elements

```
[1]   [4]   [1+4]   [5]
[2] + [5] = [2+5] = [7]
[3]   [6]   [3+6]   [9]
```

**Mathematical notation:**
```
c = a + b
cᵢ = aᵢ + bᵢ  (for all i)
```

**Python:**
```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
c = a + b
print(c)  # [5 7 9]
```

**Important:** Vectors must have the same size!

---

### 2.2 Scalar Multiplication

**Rule:** Multiply every element by the scalar

```
    [1]   [2×1]   [2]
2 × [2] = [2×2] = [4]
    [3]   [2×3]   [6]
```

**Mathematical notation:**
```
b = α × a  (where α is a scalar)
bᵢ = α × aᵢ  (for all i)
```

**Python:**
```python
a = np.array([1, 2, 3])
b = 2 * a
print(b)  # [2 4 6]
```

---

### 2.3 Dot Product (VERY IMPORTANT!)

The **dot product** multiplies corresponding elements and adds them up.

**Formula:**
```
a · b = a₁b₁ + a₂b₂ + a₃b₃ + ... + aₙbₙ
```

**Mathematical notation:**
```
a · b = ∑ᵢ₌₁ⁿ aᵢbᵢ
```

Let's break this down:
- **∑** = sum (add up)
- **i=1** = start at i=1
- **n** = end at i=n
- **aᵢbᵢ** = multiply aᵢ and bᵢ

**Example:**
```
[1]   [4]
[2] · [5] = 1×4 + 2×5 + 3×6 = 4 + 10 + 18 = 32
[3]   [6]
```

**Python:**
```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Method 1: Using np.dot
result = np.dot(a, b)

# Method 2: Using @ operator
result = a @ b

# Method 3: Manual
result = np.sum(a * b)

print(result)  # 32
```

**Why is dot product important?**
- **Linear Regression:** Predictions = weights · features
- **Neural Networks:** Every layer uses dot products
- **Similarity:** Large dot product = similar vectors

---

### 2.4 Vector Magnitude (Length)

The **magnitude** (or **norm**) is the length of a vector.

**Formula:**
```
||a|| = √(a₁² + a₂² + a₃² + ... + aₙ²)
```

**Mathematical notation:**
```
||a|| = √(∑ᵢ₌₁ⁿ aᵢ²) = √(a · a)
```

Symbol breakdown:
- **|| ||** = norm (magnitude)
- **√** = square root
- **∑** = sum
- **aᵢ²** = square of element i

**Example:**
```
||[3, 4]|| = √(3² + 4²) = √(9 + 16) = √25 = 5
```

**Python:**
```python
a = np.array([3, 4])

# Method 1: Using np.linalg.norm
magnitude = np.linalg.norm(a)

# Method 2: Manual
magnitude = np.sqrt(np.sum(a**2))

print(magnitude)  # 5.0
```

**Why is magnitude important?**
- **Normalization:** Make all vectors same length
- **Distance:** Measure how far apart points are
- **Regularization:** Penalize large weights

---

## Part 3: Matrix Operations

### 3.1 Matrix Addition

**Rule:** Add corresponding elements (like vectors)

```
[1  2]   [5  6]   [6   8]
[3  4] + [7  8] = [10  12]
```

**Python:**
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
C = A + B
print(C)
# [[ 6  8]
#  [10 12]]
```

---

### 3.2 Matrix Multiplication (CRITICAL!)

**This is NOT element-wise!**

**Rule:** Dot product of rows and columns

```
      [e  f]
[a b]          [ae+bg  af+bh]
[c d] × [g  h] = [ce+dg  cf+dh]
```

**Detailed example:**
```
[1  2]   [5  6]
[3  4] × [7  8]

Result[0,0] = 1×5 + 2×7 = 5 + 14 = 19
Result[0,1] = 1×6 + 2×8 = 6 + 16 = 22
Result[1,0] = 3×5 + 4×7 = 15 + 28 = 43
Result[1,1] = 3×6 + 4×8 = 18 + 32 = 50

Answer: [19  22]
        [43  50]
```

**Mathematical notation:**
```
C = A × B
Cᵢⱼ = ∑ₖ₌₁ⁿ Aᵢₖ × Bₖⱼ
```

Breaking it down:
- **Cᵢⱼ** = element at row i, column j of result
- **∑ₖ₌₁ⁿ** = sum over k from 1 to n
- **Aᵢₖ** = element from row i of A
- **Bₖⱼ** = element from column j of B

**Python:**
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# Method 1: Using np.dot
C = np.dot(A, B)

# Method 2: Using @ operator (recommended)
C = A @ B

print(C)
# [[19 22]
#  [43 50]]
```

**Size rule:** 
- A is (m × n)
- B is (n × p)
- C is (m × p)
- **The inner dimensions must match!**

**Why is matrix multiplication important?**
- **Neural Networks:** Every layer is matrix multiplication
- **Linear Transformations:** Rotation, scaling, etc.
- **System of Equations:** Solve Ax = b

---

### 3.3 Transpose

**Transpose** flips rows and columns.

**Symbol:** Aᵀ

**Example:**
```
     [1  2  3]ᵀ   [1  4]
A =  [4  5  6]  = [2  5]
                   [3  6]
```

**Rule:** (Aᵀ)ᵢⱼ = Aⱼᵢ

**Python:**
```python
A = np.array([[1, 2, 3], [4, 5, 6]])
A_T = A.T
print(A_T)
# [[1 4]
#  [2 5]
#  [3 6]]
```

**Why transpose?**
- **Matrix multiplication:** Sometimes need to flip dimensions
- **Dot product:** xᵀy is same as x·y
- **Gradient descent:** Mathematical convenience

---

### 3.4 Identity Matrix

The **identity matrix** (I) is like the number 1 for matrices.

**Property:** A × I = I × A = A

**Example:**
```
    [1  0  0]
I = [0  1  0]
    [0  0  1]
```

**Rule:** 
- 1s on diagonal
- 0s everywhere else

**Python:**
```python
I = np.eye(3)  # 3×3 identity matrix
print(I)
# [[1. 0. 0.]
#  [0. 1. 0.]
#  [0. 0. 1.]]
```

---

### 3.5 Matrix Inverse

The **inverse** of A (written A⁻¹) satisfies:

**A × A⁻¹ = A⁻¹ × A = I**

**Example:**
```
A = [1  2]    A⁻¹ = [-2    1]
    [3  4]          [1.5  -0.5]
```

**Python:**
```python
A = np.array([[1, 2], [3, 4]])
A_inv = np.linalg.inv(A)
print(A_inv)
# [[-2.   1. ]
#  [ 1.5 -0.5]]

# Verify
print(A @ A_inv)
# [[1. 0.]
#  [0. 1.]]  # Identity matrix!
```

**Why inverse?**
- **Solving equations:** x = A⁻¹b solves Ax = b
- **Linear Regression:** Normal equation uses inverse
- **Not all matrices have inverses!** (singular matrices)

---

## Part 4: Important Concepts for ML

### 4.1 Linear Combinations

A **linear combination** is adding scaled vectors.

**Formula:**
```
y = c₁v₁ + c₂v₂ + ... + cₙvₙ
```

**Example:**
```
2[1] + 3[0] = [2] + [0] = [2]
 [0]    [1]   [0]   [3]   [3]
```

**In ML:** Your prediction is a linear combination of features!

---

### 4.2 Span

The **span** of vectors is all possible linear combinations.

**Example:** 
- Span of [1,0] and [0,1] is all of 2D space
- Span of [1,1] is just a diagonal line

---

### 4.3 Linear Independence

Vectors are **linearly independent** if none can be written as a combination of others.

**Example:**
- [1,0] and [0,1] are independent ✓
- [1,0] and [2,0] are NOT independent ✗ (second is 2× first)

**Why care?** In ML, redundant features don't add information!

---

### 4.4 Eigenvalues and Eigenvectors

For a matrix A, if:

**A × v = λ × v**

Then:
- **v** is an **eigenvector**
- **λ** (lambda) is an **eigenvalue**

**English:** The matrix A stretches v by factor λ, but doesn't rotate it.

**Example:**
```
A = [2  0]    v = [1]    Av = [2]  = 2[1]
    [0  3]        [0]         [0]     [0]

Eigenvalue λ = 2, Eigenvector v = [1, 0]
```

**Python:**
```python
A = np.array([[2, 0], [0, 3]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print("Eigenvalues:", eigenvalues)   # [2. 3.]
print("Eigenvectors:\n", eigenvectors)
```

**Why in ML?**
- **PCA:** Find directions of maximum variance (eigenvectors!)
- **Stability:** Eigenvalues show if system is stable
- **Dimensionality Reduction:** Keep top eigenvectors

---

## Part 5: Practice Problems

### Problem 1: Dot Product
Calculate: [2, 3, 4] · [1, 0, 2]

### Problem 2: Matrix Multiplication
Calculate:
```
[1  2]   [5]
[3  4] × [6]
```

### Problem 3: Real ML Example
You have weights w = [0.5, 0.3, 0.2] and features x = [1000, 2, 1].
Calculate prediction: ŷ = w · x

---

## Summary

| Concept | Symbol | Meaning | ML Use |
|---------|--------|---------|--------|
| Scalar | x | Single number | Learning rate, bias |
| Vector | x | List of numbers | Features, weights |
| Matrix | X | Table of numbers | Dataset, weight matrix |
| Dot Product | a·b | Sum of element products | Predictions! |
| Magnitude | \|\|a\|\| | Length of vector | Normalization |
| Transpose | Aᵀ | Flip rows/columns | Math convenience |
| Inverse | A⁻¹ | "Division" for matrices | Solving equations |

---

## Next Steps

Now you understand the language of ML! Next:
- `02_calculus.md` - How models learn
- `03_statistics.md` - Understanding data
- `04_practice.py` - Code everything we learned

**Remember:** Every ML algorithm uses these concepts. Master them and you'll understand everything! 🚀
