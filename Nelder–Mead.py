import numpy as np
import matplotlib.pyplot as plt

# Function
def f(x):
    return (x[0] - 2)**2 + (x[1] - 2)**2


def nelder_mead(elitism=False):
    alpha = 1
    beta = 0.5
    gamma = 2

    simplex = [
        np.array([0.0, 0.0]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0])
    ]

    best_values = []
    avg_values = []

    for _ in range(50):
        simplex.sort(key=lambda x: f(x))

        best = simplex[0].copy()  # save best if elitism

        values = [f(p) for p in simplex]
        best_values.append(min(values))
        avg_values.append(sum(values)/len(values))

        worst = simplex[2]
        second = simplex[1]

        centroid = (simplex[0] + simplex[1]) / 2

        xr = centroid + alpha * (centroid - worst)

        if f(xr) < f(simplex[0]):
            xe = centroid + gamma * (xr - centroid)
            simplex[2] = xe if f(xe) < f(xr) else xr

        elif f(xr) < f(second):
            simplex[2] = xr

        else:
            xc = centroid + beta * (worst - centroid)
            if f(xc) < f(worst):
                simplex[2] = xc
            else:
                simplex[1] = simplex[0] + 0.5 * (simplex[1] - simplex[0])
                simplex[2] = simplex[0] + 0.5 * (simplex[2] - simplex[0])

        # 🔥 Elitism: restore best if lost
        if elitism:
            simplex.sort(key=lambda x: f(x))
            if f(best) < f(simplex[0]):
                simplex[0] = best

    return best_values, avg_values


# Run both versions
best_no_elite, avg_no_elite = nelder_mead(elitism=False)
best_elite, avg_elite = nelder_mead(elitism=True)


# Plot
plt.figure()

plt.plot(best_elite, linestyle='--', label="Best Fitness")
plt.plot(avg_elite, linestyle='--', label="Average Fitness")

plt.xlabel("Iterations")
plt.ylabel("Fitness Value")
plt.title("Nelder-Mead Comparison")
plt.legend()

plt.show()