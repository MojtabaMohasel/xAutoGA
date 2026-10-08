import glob
import os
import pickle
import re
from typing import List, Tuple
import numpy as np


def load_individual_generations(checkpoints_dir: str, prefix: str) -> List[list]:
    """
    Robustly loads and sorts all archived generation checkpoint files from disk.

    Input:
        checkpoints_dir (str): Path to the 'archive_checkpoints' folder of a run.
        prefix (str): Run prefix string used in filenames (e.g. 'har_ga_run_AREM').

    Processing:
        1. Queries matching files using pattern: '<prefix>-gen*.pkl'.
        2. Extracts the generation index from filenames using regex: '-gen(\\d+)_'.
        3. Sorts file paths in ascending numerical order by generation index.
        4. Deserializes each pickle file containing the generation's population,
           skipping any corrupted or incomplete files gracefully.

    Output:
        List[list]: Ordered list where each element represents one generation's
        population of individuals. Each individual is a tuple: (chromosome_parts, fitness_score).
        Returns an empty list if no checkpoint files are found.

    Subsequent Stage:
        - In 'plot.py': Passed directly to generate_plots() to extract generational
          gene frequencies and render evolution dynamics charts.
        - In 'rule.py': Passed to flatten_generations_data() and get_num_classes_from_generations()
          as the raw source data for RuleOpt explainability extraction.
    """
    gen_files = glob.glob(os.path.join(checkpoints_dir, f"{prefix}-gen*.pkl"))
    if not gen_files:
        return []

    def get_gen_num(filepath: str) -> int:
        match = re.search(r'-gen(\d+)_', os.path.basename(filepath))
        return int(match.group(1)) if match else -1

    gen_files.sort(key=get_gen_num)

    all_populations = []
    for f in gen_files:
        try:
            with open(f, "rb") as file:
                all_populations.append(pickle.load(file))
        except (pickle.UnpicklingError, EOFError) as e:
            print(f"Warning: Could not load {f}, it may be corrupted. Skipping. Error: {e}")

    print(f"Successfully loaded {len(all_populations)} individual generation files.")
    return all_populations


def flatten_generations_data(all_generations_list: List[list]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flattens hierarchical generation data into 2D feature and fitness arrays.

    Input:
        all_generations_list (List[list]): Nested generations list produced by
        load_individual_generations(), containing individuals across all generations.

    Processing:
        1. Iterates over each generation and individual.
        2. Unpacks individual tuple into (chromosome_parts, fitness_score).
        3. Flattens the 6-part segmented chromosome into a single 1D list of genes
           using: sum(chromosome_parts, []).
        4. Stacks all flattened chromosomes into a 2D matrix X and fitness values
           into a 1D vector y.

    Output:
        Tuple[np.ndarray, np.ndarray]:
            - population_array (np.ndarray): 2D array of shape (N_total_individuals, N_genes)
              serving as the feature matrix X.
            - fitness_array (np.ndarray): 1D array of shape (N_total_individuals,)
              containing corresponding Macro-F1 fitness scores.

    Subsequent Stage:
        - In 'rule.py': X (population) and y (fitness) are used to partition models
          into quartile classes (Top 25% vs Bottom 25%) and fitted into RuleOpt's
          RUGClassifier to discover interpretable design rules.
    """
    if not all_generations_list:
        return np.array([]), np.array([])

    population_list = []
    fitness_list = []

    for generation in all_generations_list:
        for individual in generation:
            chromosome_parts, fitness_score = individual
            flattened_chromosome = sum(chromosome_parts, [])
            population_list.append(flattened_chromosome)
            fitness_list.append(fitness_score)

    population_array = np.array(population_list, dtype=object)
    fitness_array = np.array(fitness_list)

    print(f"Successfully flattened {len(population_array)} individuals from {len(all_generations_list)} generations.")
    return population_array, fitness_array


def get_num_classes_from_generations(all_generations_list: List[list]) -> int:
    """
    Infers the number of dataset classes from the chromosome structure.

    Input:
        all_generations_list (List[list]): Nested generations population list
        loaded from checkpoint archive.

    Processing:
        1. Inspects the first individual's first chromosome part (data_part).
        2. In xAutoGA, data_part has 4 fixed genes: [window_size, overlap, loss, gamma],
           followed by one class-weight multiplier gene per target class.
        3. Computes: num_classes = len(data_part) - 4.

    Output:
        int: Number of target classes represented in the dataset.
        Returns 0 if population data is empty.

    Subsequent Stage:
        - In 'plot.py': Passed to get_gene_indices() to offset chromosome slicing.
        - In 'rule.py': Passed to generate_features_and_types() to construct exact
          column names (Data_ClassWeight_0_Idx, etc.) corresponding to each class.
    """
    if not all_generations_list or not all_generations_list[0]:
        print("Warning: Population data is empty, cannot determine number of classes.")
        return 0

    first_individual = all_generations_list[0][0]
    chromosome_parts = first_individual[0]
    data_part = chromosome_parts[0]

    num_classes = len(data_part) - 4

    print(f"Robustly detected num_classes = {num_classes} from chromosome structure.")
    return num_classes
