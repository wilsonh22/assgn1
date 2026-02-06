import numpy as np
import matplotlib.pyplot as plt

# Points
points = [(10, 10), (20, 20), (30, 30)]

# Theta range for Hough space
theta = np.linspace(0, np.pi, 100)  # 0 to π

#Plot Hough Spacce
plt.figure(figsize=(8, 6))
for (x, y) in points:
    rho = x * np.cos(theta) + y * np.sin(theta)
    plt.plot(theta, rho, label=f"Point ({x},{y})")

plt.xlabel(r"$\theta$ (radians)")
plt.ylabel(r"$\rho$")
plt.title("Hough Space Curves")
plt.legend()
plt.grid(True)
plt.show()

#(m,c)
(x1, y1), (x2, y2) = points[0], points[1]
m = (y2 - y1) / (x2 - x1)
c = y1 - m * x1

print(f"Slope (m): {m}")
print(f"Intercept (c): {c}")

# Plot line
x_vals = np.linspace(0, 40, 100)
y_vals = m * x_vals + c

plt.figure(figsize=(6, 6))
for (x, y) in points:
    plt.scatter(x, y, s=50, label=f"Point ({x},{y})")

plt.plot(x_vals, y_vals, 'r-', label=f"Line y={m:.2f}x + {c:.2f}")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Line results")
plt.legend()
plt.grid(True)
plt.axis('equal')
plt.show()
