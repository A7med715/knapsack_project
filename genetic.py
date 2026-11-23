"""A beginner-friendly Genetic Algorithm for both knapsack variants."""

import random
import time

from knapsack import (
    calculate_value,
    is_valid_solution,
    make_random_solution,
    repair_solution,
    result_dictionary,
    validate_instance,
)


def tournament(population, values, generator, size=3):
    """Choose the best chromosome from a small random group."""
    contestants = generator.sample(population, min(size, len(population)))
    return max(contestants, key=lambda solution: calculate_value(solution, values))[:]


def crossover(parent_one, parent_two, generator):
    """Swap the parts after one random point."""
    if len(parent_one) < 2:
        return parent_one[:], parent_two[:]

    point = generator.randint(1, len(parent_one) - 1)
    child_one = parent_one[:point] + parent_two[point:]
    child_two = parent_two[:point] + parent_one[point:]
    return child_one, child_two


def mutate(solution, variant, weights, values, capacity, rate, generator):
    """Flip bits for 0-1, or increase/decrease counts for unbounded."""
    changed = solution[:]

    for item in range(len(changed)):
        if generator.random() < rate:
            if variant == "0-1":
                changed[item] = 1 - changed[item]
            elif generator.random() < 0.5:
                changed[item] += 1
            else:
                changed[item] = max(0, changed[item] - 1)

    return repair_solution(changed, weights, values, capacity, variant)


def run_ga(weights, values, capacity, variant="0-1", population_size=40,
            generations=60, crossover_rate=0.85, mutation_rate=0.08,
            elite_count=2, tournament_size=3, initialization="random",
            patience=None, seed=1):
    """Run GA and return its best solution and a value history."""
    if variant not in ("0-1", "unbounded"):
        raise ValueError("variant must be '0-1' or 'unbounded'")
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    validate_instance(weights, values, capacity)

    generator = random.Random(seed)
    start_time = time.perf_counter()
    population = [make_random_solution(weights, capacity, variant, generator, values, initialization)
                  for _ in range(population_size)]
    evaluations = len(population)
    history = []
    best_solution = max(population, key=lambda x: calculate_value(x, values))[:]
    best_value = calculate_value(best_solution, values)
    generations_without_improvement = 0

    for generation in range(generations):
        population.sort(key=lambda x: calculate_value(x, values), reverse=True)
        next_population = [person[:] for person in population[:min(elite_count, population_size)]]

        while len(next_population) < population_size:
            parent_one = tournament(population, values, generator, tournament_size)
            parent_two = tournament(population, values, generator, tournament_size)

            if generator.random() < crossover_rate:
                child_one, child_two = crossover(parent_one, parent_two, generator)
            else:
                child_one, child_two = parent_one[:], parent_two[:]

            child_one = mutate(child_one, variant, weights, values, capacity, mutation_rate, generator)
            child_two = mutate(child_two, variant, weights, values, capacity, mutation_rate, generator)
            next_population.append(child_one)
            if len(next_population) < population_size:
                next_population.append(child_two)

        population = next_population
        evaluations += len(population) - min(elite_count, population_size)
        current_best = max(population, key=lambda x: calculate_value(x, values))
        current_value = calculate_value(current_best, values)
        if current_value > best_value:
            best_solution = current_best[:]
            best_value = current_value
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1
        history.append(best_value)
        if patience is not None and generations_without_improvement >= patience:
            break

    if not is_valid_solution(best_solution, weights, capacity, variant):
        raise RuntimeError("GA returned an invalid solution")

    result = result_dictionary(best_solution, weights, values, history, evaluations, start_time)
    result["population"] = [person[:] for person in population]
    return result
