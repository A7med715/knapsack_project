"""A Memetic Algorithm: GA offspring plus a small hill-climbing search."""

import random
import time

from genetic import crossover, mutate, tournament
from knapsack import (
    calculate_value,
    is_valid_solution,
    make_random_solution,
    repair_solution,
    result_dictionary,
    validate_instance,
)


def make_neighbors(solution, weights, values, capacity, variant):
    """List add/remove moves, plus swaps or quantity transfers."""
    neighbors = []

    for item in range(len(solution)):
        changed = solution[:]
        if variant == "0-1":
            changed[item] = 1 - changed[item]
            neighbors.append(changed)
        else:
            increased = solution[:]
            increased[item] += 1
            neighbors.append(increased)
            if solution[item] > 0:
                decreased = solution[:]
                decreased[item] -= 1
                neighbors.append(decreased)

    if variant == "0-1":
        for selected_item in range(len(solution)):
            for unselected_item in range(len(solution)):
                if solution[selected_item] == 1 and solution[unselected_item] == 0:
                    swapped = solution[:]
                    swapped[selected_item] = 0
                    swapped[unselected_item] = 1
                    neighbors.append(swapped)
    else:
        for from_item in range(len(solution)):
            for to_item in range(len(solution)):
                if from_item != to_item and solution[from_item] > 0:
                    transferred = solution[:]
                    transferred[from_item] -= 1
                    transferred[to_item] += 1
                    neighbors.append(transferred)

    return [repair_solution(x, weights, values, capacity, variant) for x in neighbors]


def hill_climb(solution, weights, values, capacity, variant, budget):
    """Keep the first feasible improving neighbor found within the budget."""
    current = solution[:]
    current_value = calculate_value(current, values)
    evaluations = 0

    while evaluations < budget:
        improved = False
        neighbors = make_neighbors(current, weights, values, capacity, variant)

        for neighbor in neighbors:
            if evaluations >= budget:
                break
            evaluations += 1
            neighbor_value = calculate_value(neighbor, values)

            if (is_valid_solution(neighbor, weights, capacity, variant)
                    and neighbor_value > current_value):
                current = neighbor
                current_value = neighbor_value
                improved = True
                break

        if not improved:
            break

    return current, evaluations


def run_ma(weights, values, capacity, variant="0-1", population_size=40,
            generations=60, crossover_rate=0.85, mutation_rate=0.08,
            elite_count=2, tournament_size=3, local_search_probability=0.4,
            local_search_budget=20, initialization="random", patience=None, seed=1):
    """Run GA with budgeted hill climbing applied to selected children."""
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
    local_evaluations = 0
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

            children = [child_one, child_two]
            for child in children:
                child = mutate(child, variant, weights, values, capacity, mutation_rate, generator)
                evaluations += 1

                if generator.random() < local_search_probability:
                    child, used = hill_climb(
                        child, weights, values, capacity, variant, local_search_budget
                    )
                    local_evaluations += used
                    evaluations += used

                next_population.append(child)
                if len(next_population) == population_size:
                    break

        population = next_population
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
        raise RuntimeError("MA returned an invalid solution")

    result = result_dictionary(best_solution, weights, values, history, evaluations, start_time)
    result["local_search_evaluations"] = local_evaluations
    result["population"] = [person[:] for person in population]
    return result
