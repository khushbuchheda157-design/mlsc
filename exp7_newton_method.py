
# IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt

# ORIGINAL FUNCTION
def f(x):
    return x**2 + 4*x + 4

# FIRST DERIVATIVE
def df(x):
    return 2*x + 4

# SECOND DERIVATIVE
def ddf(x):
    return 2

# INITIAL VALUE
x = 5

# STORE ITERATIONS
iterations = []
values = []

# NEWTON'S METHOD
for i in range(10):

    if ddf(x) == 0:
        print("Second derivative is zero")
        break

    x = x - df(x)/ddf(x)

    iterations.append(i+1)
    values.append(f(x))

    print("Iteration:", i+1)
    print("X:", x)
    print("Function Value:", f(x))

# FINAL RESULT
print("Minimum X:", x)
print("Minimum Value:", f(x))

# FUNCTION GRAPH
x_values = np.linspace(-8, 4, 100)
y_values = f(x_values)

plt.plot(x_values, y_values, label='Function')
plt.scatter(x, f(x), color='red', label='Minimum')

plt.xlabel("X")
plt.ylabel("f(X)")
plt.title("Newton Method Optimization")
plt.legend()
plt.grid()
plt.show()

# ITERATION GRAPH
plt.plot(iterations, values, marker='o')

plt.xlabel("Iteration")
plt.ylabel("Function Value")
plt.title("Newton Method Convergence")
plt.grid()
plt.show()
