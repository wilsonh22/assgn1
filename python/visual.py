import numpy as np

# example data (n x 2)
pts = np.array([
    [0.0, 0.1],
    [1.0, 1.1],
    [2.0, 1.9],
    [3.0, 3.05],
    [4.0, 3.9]
])

# build A (n x 3)
X = pts[:,0]
Y = pts[:,1]
A = np.column_stack([X, Y, np.ones_like(X)])   # shape (n,3)

# compute M = A^T A
M = A.T @ A

# symmetric eigendecomposition (returns eigenvalues in ascending order with eigh)
eigvals, eigvecs = np.linalg.eigh(M)

# eigenvector of smallest eigenvalue
ell = eigvecs[:, 0]   # shape (3,)

# normalize so that sqrt(a^2 + b^2) = 1 (geometric form)
a, b, c = ell
norm_ab = np.hypot(a, b)
if norm_ab == 0:
    raise ValueError("degenerate: a=b=0")
a, b, c = a / norm_ab, b / norm_ab, c / norm_ab
ell = np.array([a, b, c])

# residuals (signed distances if normalized)
residuals = A @ ell   # a*x + b*y + c
ssr = np.sum(residuals**2)

print("line params a,b,c:", ell)
print("sum squared residuals:", ssr)
print("residuals for each point:", residuals)
