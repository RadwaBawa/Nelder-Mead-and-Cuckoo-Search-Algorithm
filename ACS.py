import numpy as np
import matplotlib.pyplot as plt
import os

class ACS_Assignment_Final:
    def __init__(self, filename):
        # 1. READ FILE ONLY - No random numbers, no brain logic
        self.nodes = self.load_raw_file(filename)
        if self.nodes is None: return
        
        # 2. PARAMETERS
        self.n = len(self.nodes)
        self.m = self.n  # One ant for every city (29 ants)
        self.generations = 20
        self.alpha, self.beta, self.rho = 1.0, 2.0, 0.5
        
        # 3. INITIALIZATION
        self.dist_matrix = self.calculate_euclidean()
        self.eta = 1.0 / (self.dist_matrix + 1e-15)
        np.fill_diagonal(self.eta, 0)
        
        # Lnn and Tau0
        self.Lnn = self.get_lnn_value()
        self.tau0 = 1.0 / (self.n * self.Lnn)
        self.tau = np.full((self.n, self.n), self.tau0)
        
        self.best_dist = float('inf')
        self.best_path = None
        self.best_history = []
        self.avg_history = []

    def load_raw_file(self, filename):
        if not os.path.exists(filename):
            print("File not found! Make sure TSPDATA.txt is in this folder.")
            return None
        # Reads the 3 columns: ID, X, Y
        data = np.loadtxt(filename)
        # Keeps ONLY the small decimals from the file
        return data[:, 1:]

    def calculate_euclidean(self):
        # Math using 0.009 and 0.105 directly
        diff = self.nodes[:, np.newaxis, :] - self.nodes[np.newaxis, :, :]
        return np.sqrt(np.sum(diff**2, axis=-1))

    def get_lnn_value(self):
        visited, current, total = [0], 0, 0
        for _ in range(self.n - 1):
            dists = self.dist_matrix[current].copy()
            for v in visited: dists[v] = np.inf
            next_node = np.argmin(dists)
            total += self.dist_matrix[current, next_node]
            visited.append(next_node)
            current = next_node
        return total + self.dist_matrix[current, 0]

    def solve(self):
        for gen in range(self.generations):
            gen_dists = []
            for ant in range(self.m):
                path = self.make_tour(ant)
                d = self.get_len(path)
                gen_dists.append(d)
                if d < self.best_dist:
                    self.best_dist, self.best_path = d, path
            
            self.best_history.append(self.best_dist)
            self.avg_history.append(np.mean(gen_dists))
            
            # Pheromone Update
            self.tau *= (1 - self.rho)
            for i in range(self.n - 1):
                self.tau[self.best_path[i], self.best_path[i+1]] += 1.0 / self.best_dist
            self.tau[self.best_path[-1], self.best_path[0]] += 1.0 / self.best_dist
            
            print(f"Gen {gen+1}: Distance = {self.best_dist:.6f}")
        
        self.plot_assignment()

    def make_tour(self, start):
        tour = [start]
        while len(tour) < self.n:
            i = tour[-1]
            prob = (self.tau[i]**self.alpha) * (self.eta[i]**self.beta)
            for v in tour: prob[v] = 0
            if np.sum(prob) == 0:
                next_city = np.random.choice([c for c in range(self.n) if c not in tour])
            else:
                next_city = np.random.choice(self.n, p=prob/np.sum(prob))
            tour.append(next_city)
        return tour

    def get_len(self, p):
        return sum(self.dist_matrix[p[k], p[k+1]] for k in range(self.n-1)) + self.dist_matrix[p[-1], p[0]]

    def plot_assignment(self):
        plt.figure(figsize=(10, 5))
        
        # Plot 1: Small numbers on axis
        plt.subplot(1, 2, 1)
        plt.plot(self.best_history, 'b-', label='Best')
        plt.plot(self.avg_history, 'r--', label='Avg')
        plt.title("Fitness Curve")
        plt.legend()

        # Plot 2: Small coordinates (0.0 to 1.0)
        plt.subplot(1, 2, 2)
        plt.scatter(self.nodes[:, 0], self.nodes[:, 1], color='red', s=30)
        for i in range(self.n - 1):
            u, v = self.best_path[i], self.best_path[i+1]
            plt.plot([self.nodes[u,0], self.nodes[v,0]], [self.nodes[u,1], self.nodes[v,1]], 'b-')
        u, v = self.best_path[-1], self.best_path[0]
        plt.plot([self.nodes[u,0], self.nodes[v,0]], [self.nodes[u,1], self.nodes[v,1]], 'b-')
        
        # Real Scale Axis
        plt.xlim(-0.05, 1.05)
        plt.ylim(-0.05, 1.05)
        plt.title(f"Shortest Tour\nDist: {self.best_dist:.4f}")
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Just run this. It uses your file directly.
    ACS_Assignment_Final('TSPDATA.txt').solve()