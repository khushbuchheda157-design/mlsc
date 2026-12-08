
# IMPORT LIBRARIES
import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# CREATE INPUT AND OUTPUT
temperature = ctrl.Antecedent(
    np.arange(0, 41, 1), 'temperature'
)

fan = ctrl.Consequent(
    np.arange(0, 101, 1), 'fan'
)

# MEMBERSHIP FUNCTIONS
temperature['low'] = fuzz.trimf(
    temperature.universe, [0, 0, 20]
)

temperature['medium'] = fuzz.trimf(
    temperature.universe, [10, 20, 30]
)

temperature['high'] = fuzz.trimf(
    temperature.universe, [20, 40, 40]
)

fan['slow'] = fuzz.trimf(
    fan.universe, [0, 0, 50]
)

fan['medium'] = fuzz.trimf(
    fan.universe, [25, 50, 75]
)

fan['fast'] = fuzz.trimf(
    fan.universe, [50, 100, 100]
)

# CREATE RULES
rule1 = ctrl.Rule(temperature['low'], fan['slow'])
rule2 = ctrl.Rule(temperature['medium'], fan['medium'])
rule3 = ctrl.Rule(temperature['high'], fan['fast'])

# CREATE CONTROLLER
system = ctrl.ControlSystem([rule1, rule2, rule3])

simulation = ctrl.ControlSystemSimulation(system)

# INPUT VALIDATION
temp = 35

if temp < 0 or temp > 40:
    raise ValueError("Temperature must be between 0 and 40")

# GIVE INPUT
simulation.input['temperature'] = temp

# CALCULATE OUTPUT
simulation.compute()

print("Temperature:", temp)
print("Fan Speed:", simulation.output['fan'])

# MEMBERSHIP FUNCTION GRAPHS
temperature.view()
plt.title("Temperature Membership Functions")
plt.show()

fan.view()
plt.title("Fan Speed Membership Functions")
plt.show()

# OUTPUT GRAPH
plt.bar(
    ['Temperature', 'Fan Speed'],
    [temp, simulation.output['fan']]
)
plt.title("Fuzzy Controller Output")
plt.show()
