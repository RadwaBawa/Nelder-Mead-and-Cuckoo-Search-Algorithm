import numpy as np
import matplotlib.pyplot as plt
import math

# 1. Objective Function: f(x, y) = (x - 2)^2 + (y - 2)^2
def objective_function(x):
    return (x[0] - 2)**2 + (x[1] - 2)**2

# 2. Lévy Flight Implementation (using Mantegna's algorithm)
def levy_flight(Lambda):
    # Calculate sigma for the step distribution
    numerator = math.gamma(1 + Lambda) * np.sin(np.pi * Lambda / 2)
    denominator = math.gamma((1 + Lambda) / 2) * Lambda * 2**((Lambda - 1) / 2)
    sigma_u = (numerator / denominator)**(1 / Lambda)
    
    # Generate random steps
    u = np.random.normal(0, sigma_u, 2)
    v = np.random.normal(0, 1, 2)
    step = u / (np.abs(v)**(1 / Lambda))
    return step

# 3. Cuckoo Search Algorithm
def cuckoo_search():
    # Assignment Parameters
    n = 20                 # Number of nests
    pa = 0.25              # Discovery probability
    alpha = 1              # Step size
    iterations = 100       # Iterations
    lb, ub = -5, 5         # Variable Range
    Lambda = 1.5           # Levy exponent

    # Step 1: Initialize nests
    nests = np.random.uniform(lb, ub, (n, 2))
    fitness = np.apply_along_axis(objective_function, 1, nests)
    
    best_fitness_history = []
    avg_fitness_history = []

    for t in range(iterations):
        # Step 2: Generate new solutions via Lévy flights
        for i in range(n):
            step = levy_flight(Lambda)
            # Global random walk
            new_position = nests[i] + alpha * step * (nests[i] - nests[np.random.randint(n)])
            
            # Boundary control
            new_position = np.clip(new_position, lb, ub)
            
            # Step 3 & 4: Evaluate fitness and Replace worse nests
            new_fitness = objective_function(new_position)
            random_j = np.random.randint(n)
            if new_fitness < fitness[random_j]:
                nests[random_j] = new_position
                fitness[random_j] = new_fitness

        # Step 5: Abandon some nests with probability pa
        for i in range(n):
            if np.random.rand() < pa:
                nests[i] = np.random.uniform(lb, ub, 2)
                fitness[i] = objective_function(nests[i])

        # Logging results for the report
        best_fitness_history.append(np.min(fitness))
        avg_fitness_history.append(np.mean(fitness))

    # Return final results
    best_idx = np.argmin(fitness)
    return best_fitness_history, avg_fitness_history, nests[best_idx]

# Execute the search
best_hist, avg_hist, best_sol = cuckoo_search()

# 4. Visualization (Required for your report)
plt.figure(figsize=(10, 6))
plt.plot(best_hist, label='Best Fitness', color='blue', linewidth=2)
plt.plot(avg_hist, label='Average Fitness', color='red', linestyle='--')
plt.title('Cuckoo Search Optimization (Minimizing (x-2)^2 + (y-2)^2)')
plt.xlabel('Generations')
plt.ylabel('Fitness Value')
plt.legend()
plt.grid(True)
plt.show()

print(f"Optimal Solution Found: x = {best_sol[0]:.4f}, y = {best_sol[1]:.4f}")
print(f"Minimum Fitness Value: {objective_function(best_sol):.8f}")