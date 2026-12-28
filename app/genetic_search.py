"""Genetic algorithm that searches for good model settings (hyperparameters)."""
import random

import numpy as np
from sklearn.metrics import r2_score

# Values the search can choose from
FOREST_GRID = {
    "n_estimators": [50, 100, 150, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}
XGBOOST_GRID = {
    "n_estimators": [50, 100, 150],
    "learning_rate": [0.01, 0.1, 0.2],
    "max_depth": [3, 4, 5],
    "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "gamma": [0, 0.1, 0.2],
}


class GeneticAlgorithmOptimizer:
    """Keep the best settings, mix them, change a few at random, repeat."""

    def __init__(self, model_class, param_grid, n_generations=5, population_size=10,
                 elite_size=2, mutation_rate=0.1, seed=42):
        """Save the search settings.

        :param model_class: Model to tune, e.g. RandomForestRegressor.
        :param param_grid: Allowed values for each setting.
        """
        self.model_class = model_class
        self.param_grid = param_grid
        self.n_generations = n_generations
        self.population_size = population_size
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate

        # Fixed random numbers, so every run gives the same answer
        self.random_numbers = random.Random(seed)

        # Best settings and best validation R^2 so far
        self.best_individual = None
        self.best_score = -np.inf

    def _generate_individual(self):
        """One random value for every setting (an 'individual')."""
        individual = {}

        # Go through every setting
        for name in self.param_grid:
            individual[name] = self.random_numbers.choice(self.param_grid[name])
        return individual

    def _evaluate_individual(self, individual, x_train, y_train, x_valid, y_valid):
        """score = R^2 on the validation rows (never the test rows)."""
        model = self.model_class(**individual, random_state=42, n_jobs=-1)
        model.fit(x_train, y_train)
        return r2_score(y_valid, model.predict(x_valid))

    def _crossover(self, first_parent, second_parent):
        """Child: each setting comes from one of the two parents."""
        child = {}

        # Go through every setting
        for name in self.param_grid:
            child[name] = self.random_numbers.choice([first_parent[name], second_parent[name]])
        return child

    def _mutate(self, individual):
        """Change each setting with probability = mutation rate."""
        mutated = individual.copy()

        # Go through every setting
        for name in self.param_grid:

            # If random number in [0, 1) < mutation rate -> pick a new value
            if self.random_numbers.random() < self.mutation_rate:
                mutated[name] = self.random_numbers.choice(self.param_grid[name])
        return mutated

    def optimize(self, x_train, y_train, x_valid, y_valid):
        """Run the search.

        :return: settings with the highest validation R^2
        """
        # 1. Start with random settings
        population = []
        for _ in range(self.population_size):
            population.append(self._generate_individual())

        # 2. Improve them, one generation at a time
        for generation in range(self.n_generations):

            # R^2 of every individual
            scores = []
            for i in range(len(population)):
                scores.append(self._evaluate_individual(population[i], x_train, y_train,
                                                        x_valid, y_valid))

            # Best first: sort by -R^2
            order = np.argsort(-np.array(scores))

            # If max R^2 > best so far -> save it
            if scores[order[0]] > self.best_score:
                self.best_score = scores[order[0]]
                self.best_individual = population[order[0]]

            # Elites: the best few go straight to the next generation
            new_population = []
            for i in range(self.elite_size):
                new_population.append(population[order[i]])

            # Parents come from the better half
            better_half = order[:max(2, len(population) // 2)]

            # Fill the rest with children
            while len(new_population) < self.population_size:
                first_parent = population[self.random_numbers.choice(better_half)]
                second_parent = population[self.random_numbers.choice(better_half)]
                child = self._crossover(first_parent, second_parent)
                new_population.append(self._mutate(child))
            population = new_population
            print(f"Generation {generation + 1}: best validation R^2 = {self.best_score:.4f}")

        return self.best_individual
