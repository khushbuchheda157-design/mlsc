
# IMPORT LIBRARIES
import random
import matplotlib.pyplot as plt

# FITNESS FUNCTION
def fitness(x):
    return x**2

# CREATE POPULATION
population = [
    random.randint(0, 10) for i in range(6)
]

# STORE BEST VALUES
best_values = []

# GENETIC ALGORITHM
for generation in range(10):

    # SELECTION
    population.sort(key=fitness, reverse=True)

    parent1 = population[0]
    parent2 = population[1]

    # CROSSOVER
    child = (parent1 + parent2) // 2

    # MUTATION
    if random.random() < 0.2:
        child = random.randint(0, 10)

    # REPLACEMENT
    population[-1] = child

    best = max(population)

    best_values.append(fitness(best))

    print("Generation:", generation+1)
    print("Best Solution:", best)
    print("Fitness:", fitness(best))

# FINAL RESULT
best = max(population)

print("Final Best Solution:", best)
print("Maximum Fitness:", fitness(best))

# GRAPH
plt.plot(best_values, marker='o')

plt.xlabel("Generation")
plt.ylabel("Fitness")
plt.title("Genetic Algorithm Optimization")

plt.grid()
plt.show()
