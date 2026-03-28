import random
import copy
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import os

import numpy as np

mapa = []
with open("map.txt", "r") as file:
    for line in file:
        toks = line.strip().split()
        if not toks:
            continue
        row = []
        for t in toks:
            if t == 'K':
                row.append('K')
            else:
                try:
                    row.append(int(t))
                except ValueError:
                    row.append(t)
        mapa.append(row)
original_map = copy.deepcopy(mapa)


def visualize_final_map(final_map, out_path="final_map_viz.png", show=True):
    if final_map is None:
        return

    rows = len(final_map)
    cols = len(final_map[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return
    # Veľkosť obrázka a základné nastavenia
    cell_size = 0.6
    fig_w = max(6, cols * cell_size)
    fig_h = max(4, rows * cell_size)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(0, cols)
    ax.set_ylim(0, rows)
    ax.invert_yaxis()  # Prvý riadok matice sa zobrazí navrchu
    ax.set_aspect('equal')  # Bunky sú štvorcové

    ax.add_patch(patches.Rectangle((0, 0), cols, rows, facecolor='#f7f6e7', edgecolor='none', zorder=0))

    cmap = plt.get_cmap('tab10')

    for i in range(rows):
        ax.text(-0.3, i + 0.5, str(i), ha='center', va='center', fontsize=10,
                color='#333333', fontweight='bold', zorder=5)

    for j in range(cols):
        ax.text(j + 0.5, -0.3, str(j), ha='center', va='center', fontsize=10,
                color='#333333', fontweight='bold', zorder=5)
    for i in range(rows):
        for j in range(cols):
            cell = final_map[i][j]
            x, y = j, i  # V Matplotlib je súradnicový systém odlišný (x vodorovne, y zvisle)
            face = "#ffffff"
            edge = "#d0cfc6"

            if cell == 'K':
                face = "#6e6e6e"
                rect = patches.Rectangle((x, y), 1, 1, linewidth=1, edgecolor=edge, facecolor=face, zorder=2)
                ax.add_patch(rect)
                ax.text(x + 0.5, y + 0.5, "K", ha='center', va='center', fontsize=12,
                        fontweight='bold', color='white', zorder=3)
                continue

            if isinstance(cell, int):
                if cell == 0:
                    face = "#ffffff"
                    text = "0"
                    rect = patches.Rectangle((x, y), 1, 1, linewidth=1, edgecolor=edge,
                                             facecolor=face, zorder=1)
                    ax.add_patch(rect)
                    ax.text(x + 0.5, y + 0.5, text, ha='center', va='center',
                            fontsize=10, color="#b0b0b0", zorder=3)
                else:
                    color_idx = cell % 10
                    rect = patches.Rectangle((x, y), 1, 1, linewidth=1, edgecolor=edge,
                                             facecolor=face, zorder=1)
                    ax.add_patch(rect)
                    txt_color = cmap(color_idx)
                    ax.text(x + 0.5, y + 0.5, str(cell), ha='center', va='center',
                            fontsize=10, color=txt_color, zorder=3)
            else:
                rect = patches.Rectangle((x, y), 1, 1, linewidth=1, edgecolor=edge,
                                         facecolor=face, zorder=1)
                ax.add_patch(rect)
                ax.text(x + 0.5, y + 0.5, str(cell), ha='center', va='center',
                        fontsize=10, color="#333333", zorder=3)

    for i in range(rows + 1):
        ax.plot([0, cols], [i, i], linewidth=0.7, color="#c8c6b9", zorder=4)
    for j in range(cols + 1):
        ax.plot([j, j], [0, rows], linewidth=0.7, color="#c8c6b9", zorder=4)

    ax.axis('off')

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)


def gen_random_start(mapa):
    """Vložíme všetky súradnice, ktoré sa nachádzajú na okraji hracej plochy, do zoznamu,
    a potom z nich náhodne vyberieme takú súradnicu, ktorej hodnota je 0"""
    rows = len(mapa)
    cols = len(mapa[0])
    if rows == 0 or cols == 0:
        return None
    perimeter = []
    for y in range(cols):
        perimeter.append(((0, y), 'd'))
        perimeter.append(((rows - 1, y), 'u'))
    for x in range(1, rows - 1):
        perimeter.append(((x, 0), 'r'))
        perimeter.append(((x, cols - 1), 'l'))
    candidates = [entry for entry in perimeter if mapa[entry[0][0]][entry[0][1]] == 0]
    if not candidates:
        return None
    return random.choice(candidates)


def simulate_with_reentry(mapa, start_points):
    rows = len(mapa)
    cols = len(mapa[0])
    current_map = copy.deepcopy(mapa)
    all_paths = []
    all_visited = []
    current_gene_index = 0
    traversal_mark = 1
    deltas = {'d': (1, 0), 'r': (0, 1), 'u': (-1, 0), 'l': (0, -1)}
    right = {'u': 'r', 'r': 'd', 'd': 'l', 'l': 'u'}
    left = {v: k for k, v in right.items()}
    simulation_stopped = False
    while current_gene_index < len(start_points) and not simulation_stopped:  # iterujeme cez geny
        sp = start_points[current_gene_index]  # dany gen, suradnice a smer
        if sp is None:
            current_gene_index += 1
            continue
        start, direction = sp  # Získanie súradníc smer z daného génu
        x, y = start  # Získanie os z suradnic
        "Skontroluje, či nevychádzame z mapy, či dané políčko nie je kameň a či ešte nebolo navštívené"
        if (x < 0 or x >= rows or y < 0 or y >= cols or
                current_map[x][y] == 'K' or
                (isinstance(current_map[x][y], int) and current_map[x][y] != 0)):
            current_gene_index += 1
            continue
        path = []
        visited = []
        current_map[x][y] = traversal_mark
        visited.append((x, y))
        max_iterations = max(1, rows * cols)
        iteration = 0
        exited = False
        stuck = False
        while iteration < max_iterations and not exited and not stuck:
            iteration += 1
            dx, dy = deltas[direction]  # Získame tie súradnice, pomocou ktorých môžeme vykonať krok daným smerom
            nx, ny = x + dx, y + dy  # pohybujeme
            if nx < 0 or nx >= rows or ny < 0 or ny >= cols:  # Skontroluje, či nevychádzame z mapy
                exited = True
                break
            next_cell = current_map[nx][ny]
            if next_cell == 0 or (isinstance(next_cell, int) and next_cell == 0):
                x, y = nx, ny  # Aby sme vykonali krok, z nasledujúcich súradníc sa stanú súčasné.
                path.append(direction)
                visited.append((x, y))
                current_map[x][y] = traversal_mark  # oznacime policku
                continue
            else:  # Ak je nasledujúci krok prekážka
                candidates = []
                for turn_dir in (right[direction], left[direction]):  # iterujeme cez retazcov odbocenie
                    ddx, ddy = deltas[turn_dir]  # vkladame suradnice odbocenia
                    wx, wy = x + ddx, y + ddy  # vypocytame dalsi krok
                    if 0 <= wx < rows and 0 <= wy < cols:  # ak neideme von z mapy
                        target_cell = current_map[wx][wy]  # Pomocou target_cell skúmame, či vieme prekonať daný krok
                        if target_cell == 0 or (isinstance(target_cell, int) and target_cell == 0):
                            candidates.append(
                                turn_dir)  # Ak vieme prekonať daný krok, priradíme ho ku kandidátom candidates
                if not candidates:  # ak candidates prazdny, tak zasekneme sa
                    stuck = True
                    break
                direction = random.choice(candidates)  # Ak vieme odbočiť doprava aj doľava, rozhodneme sa náhodne
        if visited:  # Ak máme navštívené aspoň jedno políčko
            all_paths.extend(path)  # Priradíme kroky vykonané daným génom k zoznamu všetkých krokov
            all_visited.extend(visited)
            traversal_mark += 1
        if stuck:
            simulation_stopped = True
        else:
            current_gene_index += 1  # iterujeme na dalsi gen
    return all_paths, all_visited, current_map


def compute_fitness(phenotype):
    if phenotype is None:
        return 0
    _, visited, _ = phenotype
    if not visited:
        return 0
    return len(set(visited))


def first_generation(population_size, mapa):
    rows = len(mapa)
    cols = len(mapa[0])
    countK = sum(1 for row in mapa for cell in row if cell == 'K')
    max_iterations = cols + rows + countK  # Maximálny počet génov
    individuals = []  # populacia
    for _ in range(population_size):
        start_points = [gen_random_start(mapa) for _ in range(max_iterations)]  # vygenerujeme geny
        paths, visited, final_map = simulate_with_reentry(mapa, start_points)  # simulujeme kroky
        phenotype = (paths, visited, final_map)  # phenotype je struktura
        fitness = compute_fitness(phenotype)  # vypocitame fitness
        individuals.append({
            "genome": start_points,
            "phenotype": phenotype,
            "fitness": fitness
        })  # priradime hodnoty jedincovi
    return individuals


def tournament_select(population, n_selected):
    pool = population.copy()  # Vytvoríme kópiu pôvodnej populácie
    selected = []  # Zoznam, do ktorého budeme zbierať vybrané jedince
    n_wanted = min(n_selected, len(pool))  # Vypočítame, koľko jedincov chceme po výbere
    while len(selected) < n_wanted and len(pool) >= 2:  # Cyklus, ktorým iterujeme, kým nedosiahneme požadovaný výber
        i, j = random.sample(range(len(pool)), 2)  # nahodne vyberame jedincov
        a, b = pool[i], pool[j]
        if a["fitness"] > b["fitness"]:
            winner_idx = i
        elif b["fitness"] > a["fitness"]:
            winner_idx = j
        else:
            winner_idx = random.choice([i, j])  # Ak je fitnes rovnaký, vyberieme náhodne
        selected.append(pool[winner_idx])  # Priradíme víťaza k reťazcu víťazov
        pool.pop(winner_idx)  # odstránime víťaza z reťazca
    return selected


def crossover_pair(parent1, parent2, mapa, crossover_point):
    p1 = list(parent1["genome"])  # geny z parent A
    p2 = list(parent2["genome"])  # geny z parant B
    cp = min(crossover_point, len(p1))  # Koľko génov chceme ponechať z rodiča A
    child_genome = p1[:cp] + p2[cp:]  # Pripravíme potomka na základe bodu cp
    paths, visited, final_map = simulate_with_reentry(mapa, child_genome)  # simulujeme pohyb
    phenotype = (paths, visited, final_map)  # vkladame vypocitane hodnoty
    fitness = compute_fitness(phenotype)  # vypocitame fitness
    return {"genome": child_genome, "phenotype": phenotype, "fitness": fitness}


def crossover_population(parents, mapa, crossover_point, num_children=None):
    size = len(parents)
    if size < 2:
        return []
    if num_children is None:
        num_children = size // 2  # Ak sme v prvej generácii, potom nasledujúca generácia bude tvorená polovicou potomkov
    children = []  # Reťazec pre všetkých potomkov
    while len(children) < num_children:
        i, j = random.sample(range(size), 2)  # nahodne vyberame parenty
        child = crossover_pair(parents[i], parents[j], mapa, crossover_point)  # krizenie
        child["parents"] = (copy.deepcopy(parents[i]["genome"]),
                            copy.deepcopy(parents[j]["genome"]))  # Vkladáme do child jeho rodičov pre výpis
        children.append(child)
    return children


def mutate(individual, mapa, mutation_rate, force=False):
    if individual is None or "genome" not in individual or individual["genome"] is None:
        return individual  # ak mutacia nie je mozna
    genome = list(individual["genome"])  # vkladame suradnice a smer
    mutated_indices = []  # retazec s ktorym vieme sledovat kde sa stalo mutacia
    n = len(genome)
    if n > 0:  # iterujeme cez geny
        count = int(round(n * mutation_rate))  # vypocitame kolko genov budeme mutovat
        count = max(0, min(count, n))
        if count > 0:
            indices = random.sample(range(n), count)  # indexi na ktorych bude matacia
            for idx in indices:
                genome[idx] = gen_random_start(mapa)  # globalna mutacia
                mutated_indices.append(idx)  # vkladame indexi kde sa udialo mutacia
        elif force and n > 0:  # force znamená, že mutáciu aplikujeme aj vtedy, ak by podľa hodnoty mutation rate nemala byť mutácia na žiadnom géne
            idx = random.randrange(n)  # nahodne aplikujeme mutaciu
            genome[idx] = gen_random_start(mapa)
            mutated_indices.append(idx)
    if mutated_indices:
        paths, visited, final_map = simulate_with_reentry(mapa, genome)
        phenotype = (paths, visited, final_map)
        fitness = compute_fitness(phenotype)
        individual["genome"] = genome
        individual["phenotype"] = phenotype
        individual["fitness"] = fitness
    individual["last_mutated_indices"] = mutated_indices
    return individual


def replace_population(old_population, children, population_size, mapa, elitism):
    sorted_old = sorted(old_population, key=lambda ind: ind["fitness"], reverse=True)
    elites = copy.deepcopy(sorted_old[:elitism]) if sorted_old else []  # vyberame najlepsieho jedinca
    for e in elites:
        e["_origin"] = "elite"
    new_pop = elites  # Vkladáme najlepších jedincov do novej generácie
    slots_left = population_size - len(new_pop)  # vypocitame este kolko jedincov potrebujeme
    if slots_left <= 0:
        return new_pop[:population_size]  # ak nova generacia je plna
    if children:
        if len(children) > slots_left:  # Ak mame viac potomkov než miest v novej generácii
            chosen_children = random.sample(children, slots_left)
        else:
            chosen_children = children
        for c in copy.deepcopy(chosen_children):
            c["_origin"] = "child"
            new_pop.append(c)  # Nahratie potomkov do novej generácie
        slots_left = population_size - len(new_pop)  # Po nahratí potomkov vypočítame, koľko miest nám ešte zostáva
        if slots_left <= 0:  # Ak už nie sú žiadne miesta
            return new_pop[:population_size]
    while len(new_pop) < population_size:  # Ak ešte máme voľné miesta, náhodne vygenerujeme nových jedincov
        new_ind = first_generation(1, mapa)[0]
        new_ind["_origin"] = "generated"
        new_pop.append(new_ind)
    return new_pop[:population_size]


def print_mutation_indices_from_parents(parent_a_genome, parent_b_genome, child_genome):
    mutated = []
    length = min(len(parent_a_genome), len(parent_b_genome), len(child_genome))
    for i in range(length):
        if child_genome[i] != parent_a_genome[i] and child_genome[i] != parent_b_genome[i]:
            mutated.append(i)
    if mutated:
        print("Mutated indices:", ", ".join(str(i) for i in mutated))
    else:
        print("Mutated indices: None")


def run_ea(mapa,
           population_size,
           generations,
           crossover_point,
           mutation_rate,
           elitism,
           verbose=True,
           sep_line="--------------------"):
    population = first_generation(population_size, mapa)
    best_overall = None

    # História pre sledovanie vývoja fitness
    max_fitness_history = []
    avg_fitness_history = []
    min_fitness_history = []

    for gen in range(generations):
        if gen == 0:
            selection_method = "initial"
            children = []
            mutated_children = []

            orig_genomes = [str(ind["genome"]) for ind in population]
            current_pop_size = len(population)
            count_elite = 0
            count_children = 0
            count_generated = current_pop_size

            unique_before = len(set(orig_genomes))
            unique_after_final = unique_before
            num_new_unique_in_final = 0

            best = max(population, key=lambda ind: ind["fitness"])
            if best_overall is None or best["fitness"] > best_overall["fitness"]:
                best_overall = best

            # Zaznamenanie fitness hodnôt pre históriu
            fitness_values = [ind["fitness"] for ind in population]
            max_fitness_history.append(max(fitness_values))
            avg_fitness_history.append(np.mean(fitness_values))
            min_fitness_history.append(min(fitness_values))

            if verbose:
                print(sep_line)
                print(f"Gen {gen + 1:2d}/{generations}  ({selection_method})")
                print(f"  Best fitness : {best['fitness']}")
                print(f"  Avg fitness  : {np.mean(fitness_values):.2f}")
                print(f"  Min fitness  : {min(fitness_values)}")
                print(
                    f"  Population   : {current_pop_size}  (elites: {count_elite}, children: {count_children}, generated: {count_generated})")
                print(f"  Children     : produced=0, mutated_children_with_changes=0")
                print(
                    f"  Uniqueness   : before={unique_before}, after={unique_after_final}, new_unique_in_final={num_new_unique_in_final}")
                print("  Mutated indices: None")
                print(f"  Genome (best) : {best['genome']}")
                print("  Mutations: None")
                print(sep_line)

            _, _, final_map = best["phenotype"]
            zeros_left = any(cell == 0 for row in final_map for cell in row)
            if not zeros_left:
                if verbose:
                    print(f"Early stop at generation {gen + 1}: all cells covered.")
                break

        else:
            if (gen + 1) % 2 == 1:
                n_selected = population_size // 2
                parents = tournament_select(population, n_selected)
                selection_method = "tournament"
            else:
                sorted_pop = sorted(population, key=lambda ind: ind["fitness"], reverse=True)
                half = max(2, population_size // 2)
                parents = sorted_pop[:half]
                if len(parents) < 2:
                    parents = tournament_select(population, 2)
                selection_method = "fitness_top_half"

            num_children_needed = population_size // 2
            children = crossover_population(parents, mapa, crossover_point, num_children=num_children_needed)
            mutated_children = [mutate(child, mapa, mutation_rate, force=True) for child in children]

            orig_genomes = [str(ind["genome"]) for ind in population]
            population = replace_population(population, mutated_children, population_size, mapa, elitism)

            count_elite = sum(1 for ind in population if ind.get("_origin") == "elite")
            count_children = sum(1 for ind in population if ind.get("_origin") == "child")
            count_generated = sum(1 for ind in population if ind.get("_origin") == "generated")
            current_pop_size = len(population)
            final_genomes = [str(ind["genome"]) for ind in population]
            unique_before = len(set(orig_genomes))
            unique_after_final = len(set(final_genomes))
            num_new_unique_in_final = len([g for g in set(final_genomes) if g not in set(orig_genomes)])
            best = max(population, key=lambda ind: ind["fitness"])
            if best_overall is None or best["fitness"] > best_overall["fitness"]:
                best_overall = best

            # Zaznamenanie fitness hodnôt pre históriu
            fitness_values = [ind["fitness"] for ind in population]
            max_fitness_history.append(max(fitness_values))
            avg_fitness_history.append(np.mean(fitness_values))
            min_fitness_history.append(min(fitness_values))

            if verbose:
                print(sep_line)
                print(f"Gen {gen + 1:2d}/{generations}  ({selection_method})")
                print(f"  Best fitness : {best['fitness']}")
                print(f"  Avg fitness  : {np.mean(fitness_values):.2f}")
                print(f"  Min fitness  : {min(fitness_values)}")
                print(
                    f"  Population   : {current_pop_size}  (elites: {count_elite}, children: {count_children}, generated: {count_generated})")
                print(
                    f"  Children     : produced={len(mutated_children)}, mutated_children_with_changes={sum(1 for c in mutated_children if c.get('last_mutated_indices'))}")
                print(
                    f"  Uniqueness   : before={unique_before}, after={unique_after_final}, new_unique_in_final={num_new_unique_in_final}")

                if "parents" in best and best["parents"] is not None:
                    p1, p2 = best["parents"]
                    print("  Parents:")
                    print(f"    Parent A genome: {p1}")
                    print(f"    Parent B genome: {p2}")
                    print("    (Indices in child that differ from both parents are shown below if any)")
                    print_mutation_indices_from_parents(p1, p2, best["genome"])
                elif "last_mutated_indices" in best and best["last_mutated_indices"]:
                    print("  Mutated indices:", ", ".join(str(i) for i in best["last_mutated_indices"]))
                else:
                    print("  Mutated indices: None")

                print(f"  Genome (best) : {best['genome']}")
                if "last_mutated_indices" in best and best["last_mutated_indices"]:
                    print("  Mutations (index -> new start):")
                    for idx in best["last_mutated_indices"]:
                        if 0 <= idx < len(best["genome"]):
                            print(f"    {idx} -> {best['genome'][idx]}")
                        else:
                            print(f"    {idx} -> <out of range>")
                else:
                    print("  Mutations: None")
                print(sep_line)

        best_current = best if 'best' in locals() else max(population, key=lambda ind: ind["fitness"])

        _, _, final_map = best_current["phenotype"]
        zeros_left = any(cell == 0 for row in final_map for cell in row)
        if not zeros_left:
            if verbose:
                print(f"Early stop at generation {gen + 1}: all cells covered.")
            break

    # Vytvorenie grafu vývoja fitness
    plt.figure(figsize=(12, 8))

    generations_range = range(1, len(max_fitness_history) + 1)

    plt.plot(generations_range, max_fitness_history, 'g-', linewidth=2, label='Max Fitness')
    plt.plot(generations_range, avg_fitness_history, 'b-', linewidth=2, label='Avg Fitness')
    plt.plot(generations_range, min_fitness_history, 'r-', linewidth=2, label='Min Fitness')

    # Vyplnenie oblasti medzi min a max
    plt.fill_between(generations_range, min_fitness_history, max_fitness_history, alpha=0.1, color='gray')

    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('Evolution of Fitness Over Generations')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # Uloženie grafu
    plt.tight_layout()
    plt.savefig('fitness_evolution.png', dpi=150, bbox_inches='tight')
    if verbose:
        plt.show()
    plt.close()

    with open("matrix.txt", "w") as f:
        f.write(f"=== Best Individual Final Map (fitness={best_overall['fitness']}) ===\n")
        _, _, final_map = best_overall["phenotype"]
        for row in final_map:
            f.write(" ".join(str(cell) for cell in row) + "\n")
    _, _, final_map = best_overall["phenotype"]
    try:
        visualize_final_map(final_map, out_path=    "final_map_viz.png", show=True)
        print(f": {os.path.abspath('final_map_viz.png')}")
    except Exception as e:
        if verbose:
            print("error:", e)

    return best_overall, max_fitness_history, avg_fitness_history, min_fitness_history


if __name__ == "__main__":
    POP_SIZE = 100
    GENERATIONS = 100
    CROSSOVER_POINT = 6
    MUT_RATE = 0.3
    ELITISM = 1

    best_ind, max_fitness, avg_fitness, min_fitness = run_ea(original_map,
                                                             population_size=POP_SIZE,
                                                             generations=GENERATIONS,
                                                             crossover_point=CROSSOVER_POINT,
                                                             mutation_rate=MUT_RATE,
                                                             elitism=ELITISM,
                                                             verbose=True)

    print(f"\n--- Best Individual Overall ---")
    print(f" Fitness: {best_ind['fitness']}")
    genome_preview = best_ind['genome']
    print(f" Genome (all start points): {genome_preview}")

    if "last_mutated_indices" in best_ind and best_ind["last_mutated_indices"]:
        print(" Mutations (index -> new start):")
        for idx in best_ind["last_mutated_indices"]:
            if 0 <= idx < len(best_ind["genome"]):
                print(f"   {idx} -> {best_ind['genome'][idx]}")
            else:
                print(f"   {idx} -> <out of range>")
    else:
        print(" Mutations: None")

    print(f"\n--- Fitness Evolution Summary ---")
    print(f"Final Max Fitness: {max_fitness[-1]}")
    print(f"Final Avg Fitness: {avg_fitness[-1]:.2f}")
    print(f"Final Min Fitness: {min_fitness[-1]}")
    print(f"Fitness improvement: {max_fitness[-1] - max_fitness[0]} units")