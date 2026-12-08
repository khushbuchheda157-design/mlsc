
# IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt

# CREATE FUZZY SETS
A = np.array([0.2, 0.5, 0.7, 0.9])
B = np.array([0.4, 0.6, 0.3, 0.8])

# DISPLAY SETS
print("Set A:", A)
print("Set B:", B)

# DATA VALIDATION
A = np.clip(A, 0, 1)
B = np.clip(B, 0, 1)

# UNION
union = np.maximum(A, B)
print("Union:", union)

# INTERSECTION
intersection = np.minimum(A, B)
print("Intersection:", intersection)

# COMPLEMENT
complement = 1 - A
print("Complement:", complement)

# DIFFERENCE
difference = np.minimum(A, 1-B)
print("Difference:", difference)

# ALGEBRAIC SUM
algebraic_sum = A + B - A*B
print("Algebraic Sum:", algebraic_sum)

# ALGEBRAIC PRODUCT
algebraic_product = A*B
print("Algebraic Product:", algebraic_product)

# GRAPH
x = np.arange(len(A))

plt.plot(x, A, marker='o', label='Set A')
plt.plot(x, B, marker='o', label='Set B')
plt.plot(x, union, marker='o', label='Union')
plt.plot(x, intersection, marker='o', label='Intersection')

plt.xlabel("Elements")
plt.ylabel("Membership Values")
plt.title("Fuzzy Set Operations")
plt.legend()
plt.grid()
plt.show()
