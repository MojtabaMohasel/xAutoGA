import random
import numpy as np
import pickle
import os
import datetime
import json
from functools import lru_cache
from model_architectures import ModelBuilder
from trainer import ModelTrainer
import tensorflow as tf
import gc
import io
from contextlib import redirect_stdout
import traceback




def update_best_model_info(ga_instance, best_chromosome_parts, config, logger, run_dir):
    """
    Builds the current best model from a live GA run, evaluates it, and updates the analysis context file.

    1. Input:
       - ga_instance (GeneticAlgorithm): Active genetic algorithm execution instance.
       - best_chromosome_parts (list): 6-part unified chromosome of the current generation champion.
       - config (SimpleNamespace): Global configuration namespace.
       - logger (logging.Logger): Active logging instance.
       - run_dir (str): Working directory path containing run_analysis_context.json.

    2. Processing:
       - Loads run_analysis_context.json from run_dir.
       - Loads matching cached .npz dataset for the champion's window size and overlap genes.
       - Decodes chromosome and builds champion neural network via ModelBuilder.build_model.
       - Captures textual model summary and human-readable hyperparameter string.
       - Evaluates model on validation and test partitions via ModelTrainer.evaluate_on_validation_set.
       - Updates analysis context dictionary with validation/test reports, confusion matrices, summary, and hyperparameters.
       - Saves best_model_checkpoint.keras to run_dir.
       - Cleans up memory via tf.keras.backend.clear_session() and gc.collect().

    3. Output:
       - None (updates run_analysis_context.json and saves best_model_checkpoint.keras).

    4. Subsequent Stage:
       - Read asynchronously by AnalysisContextWatcher in app/gui.py to update GUI dashboards and rule mining tabs.
    """
    context_filepath = os.path.join(run_dir, "run_analysis_context.json")
    try:
        with open(context_filepath, 'r') as f:
            context = json.load(f)
    except FileNotFoundError:
        logger.warning(f"Could not find analysis context file at {context_filepath}. Skipping update.")
        return

    logger.info("Updating analysis context with new best model information...")


    data_part = best_chromosome_parts[0]
    win_idx, over_idx = data_part[0], data_part[1]
    win_size_s = config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS[win_idx]
    overlap_r = config.data_preprocessing.OVERLAP_RATIO_OPTIONS[over_idx]
    data_filename = f"{config.general.DATANAME_PREFIX}_ws_{win_size_s}s_ol_{overlap_r}.npz"
    data_filepath = os.path.join(config.data_preprocessing.DATA_CACHE_DIR, data_filename)

    try:
        data_dict = np.load(data_filepath, allow_pickle=True)
    except FileNotFoundError:
        logger.error(f"Data file not found for best chromosome: {data_filename}. Cannot update context.")
        return


    hp1d, hp2d, hp_lstm, hp_mlp, loss, gamma, weights, batch = ga_instance._decode_chromosome(best_chromosome_parts)
    num_classes = int(data_dict["num_classes"])
    model_builder = ModelBuilder(
        input_shape_1d=data_dict["X_time_valid"].shape[1:],
        input_shape_2d=data_dict["X_freq_valid"].shape[1:],
        num_classes=num_classes, config=config, logger=logger
    )

    model = model_builder.build_model(hp1d, hp2d, hp_lstm, hp_mlp, loss, gamma, weights)


    summary_stream = io.StringIO()
    with redirect_stdout(summary_stream):
        model.summary(expand_nested=True)
    hyperparameters_str = pretty_print_chromosome(best_chromosome_parts, config, num_classes)

    trainer = ModelTrainer(config, logger)
    val_report, val_cm, test_report, test_cm = trainer.evaluate_on_validation_set(model, data_dict)


    context['BEST_MODEL_VALIDATION_REPORT'] = val_report
    context['BEST_MODEL_VALIDATION_CONFUSION'] = val_cm
    context['BEST_MODEL_TEST_REPORT'] = test_report
    context['BEST_MODEL_TEST_CONFUSION'] = test_cm
    context['BEST_MODEL_SUMMARY'] = summary_stream.getvalue()
    context['BEST_HYPERPARAMETERS'] = hyperparameters_str


    with open(context_filepath, 'w') as f:
        json.dump(context, f, indent=4)

    logger.info("Successfully updated analysis context file.")

    try:
        model_save_path = os.path.join(run_dir, "best_model_checkpoint.keras")
        model.save(model_save_path)
        logger.info(f"Saved best Keras model checkpoint to {model_save_path}")
    except Exception as e:
        logger.warning(f"Could not save best model checkpoint file: {e}")

    del model, model_builder, trainer
    tf.keras.backend.clear_session()
    gc.collect()







def pretty_print_chromosome(chromosome_parts, config, num_classes):
    """
    Converts a multi-part chromosome into a structured, human-readable text representation.

    1. Input:
       - chromosome_parts (list): 6-part unified chromosome [data_part, hp1d, hp2d, hp_lstm, hp_mlp, batch_idx_part].
       - config (SimpleNamespace): Global configuration namespace with mappings and parameter choices.
       - num_classes (int): Number of target classification classes.

    2. Processing:
       - Decodes data preprocessing parameters (window size, overlap ratio, batch size, loss objective, focal gamma, class weights).
       - Parses active stream blocks (1D Conv, 2D Conv, LSTM, MLP) using configured gene boundaries and mappings.
       - Formats block configuration lines detailing active status, filters, kernels, strides, activations, normalization, and pooling.
       - Formats post-convolutional global pooling / dropout and shared dense head parameters.
       - Formats L1 regularization and optimizer learning rate.

    3. Output:
       - str: Formatted multi-line text block describing the entire individual configuration.

    4. Subsequent Stage:
       - Displayed in terminal logs, saved in run_analysis_context.json, and rendered in GUI Architecture tabs.
    """
    output = []
    ns = config.network_structure
    active_streams = config.ga.ACTIVE_STREAMS




    data_part = chromosome_parts[0]
    win_idx, over_idx, loss_idx, gamma_idx = data_part[0:4]


    class_weight_genes = data_part[4:]
    class_weights_vals = [config.loss_function.CLASS_WEIGHT_MULTIPLIER_OPTIONS[g] for g in class_weight_genes]

    win_size = config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS[win_idx]
    overlap = config.data_preprocessing.OVERLAP_RATIO_OPTIONS[over_idx]
    loss_fn = "Categorical Crossentropy" if loss_idx == 0 else "Focal Loss"
    gamma = config.loss_function.GAMMA_OPTIONS[gamma_idx]


    batch_idx = chromosome_parts[-1][0]
    batch_size = config.ga.BATCH_SIZES_OPTIONS[batch_idx]

    output.append(f"--- 📊 Data & Training Configuration ---")
    output.append(f"  • Window Size:    {win_size}s")
    output.append(f"  • Overlap Ratio:  {int(overlap*100)}%")
    output.append(f"  • Batch Size:     {batch_size}")
    output.append(f"  • Loss Function:  {loss_fn}" + (f" (Gamma: {gamma})" if loss_idx == 1 else ""))


    cw_str = ", ".join([f"Cls{i}:{w}" for i, w in enumerate(class_weights_vals)])
    output.append(f"  • Class Weights:  [{cw_str}]")




    output.append("\n--- 🧠 Network Architecture ---")


    def print_conv_block(block_num, block_genes, prefix):
        if not block_genes[0]: return [f"  └─ {prefix} Block {block_num}: ❌ Inactive"]
        filters, kernel, act_idx = block_genes[1], block_genes[2], block_genes[3]
        activation = config.mappings.ACTIVATION_MAP[act_idx]
        strides, use_bn, use_pool = block_genes[5], bool(block_genes[6]), bool(block_genes[7])
        pool_type = "Max" if block_genes[8] == 0 else "Avg"

        details = f"Filters={filters}, Kernel={kernel}, Stride={strides}, Act={activation}"
        extras = []
        if use_bn: extras.append("BN")
        if use_pool: extras.append(f"{pool_type}Pool")

        return [f"  ├─ {prefix} Block {block_num}: ✅ {details} [{'|'.join(extras)}]"]

    def print_post_conv(genes):

        glob_pool = "Global Avg Pooling" if genes[0] else "Flatten"
        drop_str = f", Dropout={genes[2]:.2f}" if genes[1] else ""
        return [f"  └─ Output: {glob_pool}{drop_str}"]

    def print_lstm_block(block_num, block_genes):
        if not block_genes[0]: return [f"  └─ LSTM Block {block_num}: ❌ Inactive"]
        units, act_idx, rec_drop = block_genes[1], block_genes[2], block_genes[3]
        activation = config.mappings.ACTIVATION_MAP[act_idx]
        use_bn, use_drop, drop_rate = bool(block_genes[4]), bool(block_genes[5]), block_genes[6]

        details = f"Units={units}, Act={activation}, RecDrop={rec_drop:.2f}"
        extras = []
        if use_bn: extras.append("BN")
        if use_drop: extras.append(f"Drop={drop_rate:.2f}")

        return [f"  ├─ LSTM Block {block_num}: ✅ {details} [{'|'.join(extras)}]"]

    def print_mlp_block(block_num, block_genes):

        if not block_genes[0]: return [f"  └─ MLP Block {block_num}: ❌ Inactive"]
        units, act_idx, use_drop, drop_rate = block_genes[3], block_genes[4], bool(block_genes[5]), block_genes[6]
        activation = config.mappings.ACTIVATION_MAP[act_idx]

        details = f"Units={units}, Act={activation}"
        extras = []
        if bool(block_genes[1]): extras.append("BN")
        if use_drop: extras.append(f"Drop={drop_rate:.2f}")

        return [f"  ├─ MLP Block {block_num}: ✅ {details} [{'|'.join(extras)}]"]


    genes_per_conv = len(vars(ns.conv_block_bounds))
    genes_per_lstm = len(vars(ns.lstm_block_bounds))
    genes_per_mlp = len(vars(ns.mlp_block_bounds))


    if active_streams.cnn_1d:
        output.append("👉 Stream: 1D CNN (Time)")
        hp_part = chromosome_parts[1]
        for i in range(ns.N_CONV_BLOCKS_1D):
            start, end = i * genes_per_conv, (i + 1) * genes_per_conv
            output.extend(print_conv_block(i, hp_part[start:end], "Conv1D"))

        output.extend(print_post_conv(hp_part[ns.N_CONV_BLOCKS_1D * genes_per_conv:]))


    if active_streams.cnn_2d:
        output.append("👉 Stream: 2D CNN (Frequency)")
        hp_part = chromosome_parts[2]
        for i in range(ns.N_CONV_BLOCKS_2D):
            start, end = i * genes_per_conv, (i + 1) * genes_per_conv
            output.extend(print_conv_block(i, hp_part[start:end], "Conv2D"))
        output.extend(print_post_conv(hp_part[ns.N_CONV_BLOCKS_2D * genes_per_conv:]))


    if active_streams.lstm:
        output.append("👉 Stream: LSTM (Time)")
        hp_part = chromosome_parts[3]
        for i in range(ns.N_LSTM_BLOCKS):
            start, end = i * genes_per_lstm, (i + 1) * genes_per_lstm
            output.extend(print_lstm_block(i, hp_part[start:end]))


    output.append("👉 Shared MLP Head & Optimizer")
    hp_part = chromosome_parts[4]

    for i in range(ns.N_MLP_BLOCKS):
        start, end = i * genes_per_mlp, (i + 1) * genes_per_mlp
        output.extend(print_mlp_block(i, hp_part[start:end]))


    net_params_start = ns.N_MLP_BLOCKS * genes_per_mlp
    net_params = hp_part[net_params_start:]


    if len(net_params) >= 2:
        l1_reg = net_params[0]
        learning_rate = net_params[1]
        output.append(f"  🔹 L1 Regularization: {l1_reg:.6f}")
        output.append(f"  🔹 Learning Rate:     {learning_rate:.6f}")

    return "\n".join(output)


class ChromosomeHelper:
    """
    Chromosome encoding, mutation, and crossover manager for the Genetic Algorithm.

    Manages the 6-part unified chromosome structure:
    1. `data_part`: Preprocessing indices (window size, overlap ratio, loss type, focal gamma, class weights).
    2. `hp1d_part`: 1D-CNN block genes (is_active, filters, kernel_size, activation, padding, strides, use_bn, use_pool, pool_type, global_pooling, dropout).
    3. `hp2d_part`: 2D-CNN block genes (is_active, filters, kernel_size, activation, padding, strides, use_bn, use_pool, pool_type, global_pooling, dropout).
    4. `hp_lstm_part`: LSTM block genes (is_active, units, activation, recurrent_dropout, use_bn, use_dropout, dropout_rate).
    5. `hp_mlp_part`: Shared dense head and optimizer parameters (units, activation, use_bn, use_dropout, l1_reg, learning_rate).
    6. `batch_idx_part`: Training batch size option index.
    """

    def __init__(self, num_classes, config, logger):
        """
        Initializes the ChromosomeHelper chromosome manager.

        1. Input:
           - num_classes (int): Number of target classification classes.
           - config (SimpleNamespace): Configuration namespace containing search space bounds.
           - logger (logging.Logger): Active logging instance.

        2. Processing:
           - Stores num_classes, config, and logger references.
           - Caches variable bounds (varbound_*) and variable types (vartype_*) for 1D-CNN, 2D-CNN, LSTM, and MLP parts.
           - Calculates fixed data gene length (4) and total data chromosome length (4 + num_classes).

        3. Output:
           - Initialized ChromosomeHelper instance.

        4. Subsequent Stage:
           - Stored in GeneticAlgorithm to govern population generation, mutation, and crossover.
        """
        self.num_classes = num_classes
        self.config = config
        self.logger = logger

        self.varbound_conv1d = config.derived_ga_params.VARBOUND_CONV1D
        self.vartype_conv1d = config.derived_ga_params.VARTYPE_CONV1D
        self.varbound_conv2d = config.derived_ga_params.VARBOUND_CONV2D
        self.vartype_conv2d = config.derived_ga_params.VARTYPE_CONV2D
        self.varbound_hp_lstm = config.derived_ga_params.VARBOUND_HP_LSTM
        self.vartype_hp_lstm = config.derived_ga_params.VARTYPE_HP_LSTM
        self.varbound_mlp_shared = config.derived_ga_params.VARBOUND_MLP_SHARED
        self.vartype_mlp_shared = config.derived_ga_params.VARTYPE_MLP_SHARED

        self.len_data_fixed_part = 4
        self.len_data_chromosome = self.len_data_fixed_part + self.num_classes

    def get_class_weights_from_chromosome(self, data_part, cache_dir):
        """
        Extracts and maps cost-sensitive class weight multipliers from chromosome genes.

        1. Input:
           - data_part (list): Preprocessing and loss chromosome slice.
           - cache_dir (str): Path to data cache directory (retained for backward signature compatibility).

        2. Processing:
           - Slices class weight genes starting from index self.len_data_fixed_part.
           - Resolves multiplier values from config.loss_function.CLASS_WEIGHT_MULTIPLIER_OPTIONS.
           - Converts multipliers into a numpy float array.

        3. Output:
           - np.ndarray: Array of class weight multipliers of length num_classes.

        4. Subsequent Stage:
           - Consumed by ModelBuilder._compile_model and ModelTrainer.train_and_evaluate for class balancing.
        """
        class_weight_genes = data_part[self.len_data_fixed_part:]
        return np.array([self.config.loss_function.CLASS_WEIGHT_MULTIPLIER_OPTIONS[g] for g in class_weight_genes])

    def decode_hp1d_part(self, hp1d_part):
        """
        Passes through 1D convolutional hyperparameter genes for model generation.

        1. Input:
           - hp1d_part (list): Encoded 1D-CNN gene parameters.

        2. Processing:
           - Returns the gene list directly for 1D branch assembly.

        3. Output:
           - list: Decoded gene parameters for 1D convolutional blocks.

        4. Subsequent Stage:
           - Fed into ModelBuilder._build_1d_branch.
        """
        return hp1d_part

    def decode_hp2d_part(self, hp2d_part):
        """
        Passes through 2D convolutional hyperparameter genes for model generation.

        1. Input:
           - hp2d_part (list): Encoded 2D-CNN gene parameters.

        2. Processing:
           - Returns the gene list directly for 2D branch assembly.

        3. Output:
           - list: Decoded gene parameters for 2D convolutional blocks.

        4. Subsequent Stage:
           - Fed into ModelBuilder._build_2d_branch.
        """
        return hp2d_part


    def generate_conv1d_part(self):
        """
        Generates random chromosome genes encoding 1D convolutional blocks.

        1. Input:
           - None (accesses self.vartype_conv1d and self.varbound_conv1d).

        2. Processing:
           - Iterates across variable types and bounds, sampling random valid alleles via _generate_gene.

        3. Output:
           - list: Gene sequence parameterizing 1D convolutional layers and post-conv operations.

        4. Subsequent Stage:
           - Placed as element 1 of full chromosome during create_full_random_chromosome.
        """
        return [self._generate_gene(self.vartype_conv1d[i], self.varbound_conv1d[i]) for i in range(len(self.vartype_conv1d))]

    def generate_conv2d_part(self):
        """
        Generates random chromosome genes encoding 2D convolutional blocks for spectrograms.

        1. Input:
           - None (accesses self.vartype_conv2d and self.varbound_conv2d).

        2. Processing:
           - Iterates across variable types and bounds, sampling random valid alleles via _generate_gene.

        3. Output:
           - list: Gene sequence parameterizing 2D convolutional layers and post-conv operations.

        4. Subsequent Stage:
           - Placed as element 2 of full chromosome during create_full_random_chromosome.
        """
        return [self._generate_gene(self.vartype_conv2d[i], self.varbound_conv2d[i]) for i in range(len(self.vartype_conv2d))]

    def generate_hp_lstm_part(self):
        """
        Generates random chromosome genes encoding recurrent LSTM blocks.

        1. Input:
           - None (accesses self.vartype_hp_lstm and self.varbound_hp_lstm).

        2. Processing:
           - Iterates across variable types and bounds, sampling random valid alleles via _generate_gene.

        3. Output:
           - list: Gene sequence parameterizing recurrent LSTM layers.

        4. Subsequent Stage:
           - Placed as element 3 of full chromosome during create_full_random_chromosome.
        """
        return [self._generate_gene(self.vartype_hp_lstm[i], self.varbound_hp_lstm[i]) for i in range(len(self.vartype_hp_lstm))]


    def generate_mlp_shared_part(self):
        """
        Generates random chromosome genes encoding dense MLP head and optimizer settings.

        1. Input:
           - None (accesses self.vartype_mlp_shared and self.varbound_mlp_shared).

        2. Processing:
           - Iterates across variable types and bounds, sampling random valid alleles via _generate_gene.

        3. Output:
           - list: Gene sequence parameterizing dense MLP layers, L1 regularization, and learning rate.

        4. Subsequent Stage:
           - Placed as element 4 of full chromosome during create_full_random_chromosome.
        """
        return [self._generate_gene(self.vartype_mlp_shared[i], self.varbound_mlp_shared[i]) for i in range(len(self.vartype_mlp_shared))]


    def _generate_gene(self, vartype, varbound):
        """
        Generates a single allele value bounded by specified type and interval.

        1. Input:
           - vartype (str): Allele data type descriptor ('int' or 'real').
           - varbound (tuple/list): Lower and upper parameter bounds [min_val, max_val].

        2. Processing:
           - Generates random integer via random.randint if vartype == 'int'.
           - Generates random float via random.uniform if vartype == 'real'.

        3. Output:
           - int or float: Sampled random allele value within bounds.

        4. Subsequent Stage:
           - Invoked during gene generation and random mutation operations.
        """
        if vartype == "int":
            return random.randint(varbound[0], varbound[1])
        elif vartype == "real":
            return random.uniform(varbound[0], varbound[1])
        return None

    def generate_data_chromosome_part(self):
        """
        Generates random chromosome genes encoding preprocessing options and loss configuration.

        1. Input:
           - None (accesses preprocessing and loss options in self.config).

        2. Processing:
           - Samples discrete index for window duration in seconds.
           - Samples discrete index for window overlap ratio.
           - Samples binary loss function selector (0 = CrossEntropy, 1 = Focal Loss).
           - Samples discrete index for focal gamma parameter.
           - Samples discrete indices for class weight multipliers across all classes.

        3. Output:
           - list: Preprocessing and loss gene segment of length 4 + num_classes.

        4. Subsequent Stage:
           - Placed as element 0 of full chromosome during create_full_random_chromosome.
        """

        winsize_gene = random.randint(0, len(self.config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS) - 1)


        jmp_gene = random.randint(0, len(self.config.data_preprocessing.OVERLAP_RATIO_OPTIONS) - 1)


        loss_type_gene = random.randint(0, 1)


        gamma_gene = random.randint(0, len(self.config.loss_function.GAMMA_OPTIONS) - 1)

        data_genes = [winsize_gene, jmp_gene, loss_type_gene, gamma_gene]


        for _ in range(self.num_classes):
            data_genes.append(random.randint(0, len(self.config.loss_function.CLASS_WEIGHT_MULTIPLIER_OPTIONS) - 1))
        return data_genes


    def create_full_random_chromosome(self):
        """
        Creates a complete unified 6-part random chromosome for a candidate architecture.

        1. Input:
           - None (accesses configured active streams and generator methods).

        2. Processing:
           - Generates data_part via generate_data_chromosome_part.
           - Samples random batch size index into batch_idx_part.
           - Conditionally generates conv1d_part, conv2d_part, and lstm_part according to active streams.
           - Generates mlp_shared_part via generate_mlp_shared_part.

        3. Output:
           - list: Unified 6-part chromosome [data_part, conv1d_part, conv2d_part, lstm_part, mlp_shared_part, batch_idx_part].

        4. Subsequent Stage:
           - Evaluated and added to initial population in GeneticAlgorithm.initialize_population.
        """
        data_part = self.generate_data_chromosome_part()
        batch_idx_part = [random.randint(0, len(self.config.ga.BATCH_SIZES_OPTIONS) - 1)]

        active = self.config.ga.ACTIVE_STREAMS
        conv1d_part = self.generate_conv1d_part() if active.cnn_1d else []
        conv2d_part = self.generate_conv2d_part() if active.cnn_2d else []
        lstm_part = self.generate_hp_lstm_part() if active.lstm else []

        mlp_shared_part = self.generate_mlp_shared_part()

        return [data_part, conv1d_part, conv2d_part, lstm_part, mlp_shared_part, batch_idx_part]





    def _mutate_hp_part(self, hp_part, vartypes, varbounds):
        """
        Applies probabilistic gene-level mutation to a hyperparameter chromosome part.

        1. Input:
           - hp_part (list): Hyperparameter chromosome slice to mutate.
           - vartypes (list): Allele type descriptors ('int' or 'real').
           - varbounds (list): Boundary intervals for each allele.

        2. Processing:
           - Copies the input chromosome part.
           - For each gene, evaluates mutation chance (10% probability).
           - For real-valued genes undergoing mutation, applies bounded local perturbation with 80% probability; otherwise resamples uniformly.
           - For integer-valued genes, resamples uniformly within bounds.

        3. Output:
           - list: Mutated hyperparameter chromosome part.

        4. Subsequent Stage:
           - Called within GeneticAlgorithm.apply_mutation across architectural chromosome segments.
        """
        mutated_part = hp_part[:]

        gene_mut_prob = 0.10

        for i in range(len(mutated_part)):
            if random.random() < gene_mut_prob:

                original_value = mutated_part[i]
                mutated_value = self._generate_gene(vartypes[i], varbounds[i])


                if vartypes[i] == "real" and random.random() < 0.8:
                    perturb_range = (varbounds[i][1] - varbounds[i][0]) * 0.1
                    perturbation = random.uniform(-perturb_range, perturb_range)
                    mutated_value = np.clip(original_value + perturbation, varbounds[i][0], varbounds[i][1])

                mutated_part[i] = mutated_value
        return mutated_part

    def mutate_data_part(self, data_part):
        """
        Applies probabilistic gene-level mutation to the data preprocessing and loss chromosome part.

        1. Input:
           - data_part (list): Data preprocessing chromosome slice.

        2. Processing:
           - Copies data_part slice.
           - For each gene, evaluates mutation chance (10% probability).
           - Resamples discrete indices for window size (i=0), overlap ratio (i=1), loss function (i=2), focal gamma (i=3), or class weights (i>=4).

        3. Output:
           - list: Mutated data preprocessing chromosome slice.

        4. Subsequent Stage:
           - Called within GeneticAlgorithm.apply_mutation.
        """
        mutated_part = data_part[:]
        gene_mut_prob = 0.10

        for i in range(len(mutated_part)):
            if random.random() < gene_mut_prob:
                if i == 0:
                    mutated_part[i] = random.randint(0, len(self.config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS) - 1)
                elif i == 1:
                    mutated_part[i] = random.randint(0, len(self.config.data_preprocessing.OVERLAP_RATIO_OPTIONS) - 1)
                elif i == 2:
                    mutated_part[i] = random.randint(0, 1)
                elif i == 3:
                    mutated_part[i] = random.randint(0, len(self.config.loss_function.GAMMA_OPTIONS) - 1)
                else:
                    mutated_part[i] = random.randint(0, len(self.config.loss_function.CLASS_WEIGHT_MULTIPLIER_OPTIONS) - 1)
        return mutated_part



    def _crossover_single_point(self, p1_part, p2_part):
        """
        Executes single-point crossover between two chromosome parts.

        1. Input:
           - p1_part (list): Chromosome part from parent 1.
           - p2_part (list): Chromosome part from parent 2.

        2. Processing:
           - Returns direct copies if part length <= 1.
           - Selects a random integer split point within (1, len - 1).
           - Splices p1[:point] + p2[point:] for child 1, and p2[:point] + p1[point:] for child 2.

        3. Output:
           - tuple: (c1_part, c2_part) containing recombined offspring parts.

        4. Subsequent Stage:
           - Called within crossover_part when single-point crossover is selected.
        """
        if len(p1_part) <= 1: return p1_part[:], p2_part[:]
        point = random.randint(1, len(p1_part) - 1)
        c1_part = p1_part[:point] + p2_part[point:]
        c2_part = p2_part[:point] + p1_part[point:]
        return c1_part, c2_part

    def crossover_part(self, p1_part, p2_part, uniform_prob=0.9):
        """
        Recombines two parent chromosome parts, dynamically selecting between uniform and single-point crossover.

        1. Input:
           - p1_part (list): Chromosome part from parent 1.
           - p2_part (list): Chromosome part from parent 2.
           - uniform_prob (float, default=0.9): Probability of selecting uniform crossover over single-point crossover.

        2. Processing:
           - Returns direct copies if part length <= 1 or lengths mismatch.
           - If uniform crossover selected (prob < uniform_prob), swaps each gene independently with 50% probability.
           - Otherwise invokes _crossover_single_point.

        3. Output:
           - tuple: (c1_part, c2_part) containing two recombined child chromosome parts.

        4. Subsequent Stage:
           - Invoked in GeneticAlgorithm.crossover_and_mutate for each chromosome segment.
        """
        if len(p1_part) <= 1 or len(p1_part) != len(p2_part):
            return p1_part[:], p2_part[:]


        if random.random() < uniform_prob:
            c1_part, c2_part = [], []
            for i in range(len(p1_part)):
                if random.random() < 0.5:
                    c1_part.append(p1_part[i])
                    c2_part.append(p2_part[i])
                else:
                    c1_part.append(p2_part[i])
                    c2_part.append(p1_part[i])
            return c1_part, c2_part
        else:

            return self._crossover_single_point(p1_part, p2_part)


class GeneticAlgorithm:
    """
    Evolutionary Optimization Engine for Neural Architecture Search (NAS).

    Executes a population-based evolutionary search optimizing multi-stream
    neural network topologies and preprocessing hyperparameter configurations.

    Key Mechanisms:
    - Initialization: Evaluates initial random population with validity build checks.
    - Fitness Evaluation: Multi-trial model training on dev partition with Macro-F1 scoring.
    - Selection: Tournament selection picking parents based on ranked fitness.
    - Crossover & Mutation: Multi-part crossover and bounds-constrained mutation.
    - Checkpointing: Generation-by-generation serialization supporting paused/resumed runs.
    - Early Stopping: Terminates search if no fitness improvement occurs over `patience` generations.
    """

    def __init__(self, chromosome_helper, config, logger, run_dir, add_generations=None):
        """
        Initializes the Genetic Algorithm search instance.

        Args:
            chromosome_helper: Helper instance managing chromosome operations.
            config: Configuration namespace containing search hyperparameters.
            logger: Standard logging instance.
            run_dir (str): Working directory for logs, checkpoints, and model weights.
            add_generations (Optional[int]): Number of generations to extend if resuming.
        """
        self.chromosome_helper = chromosome_helper
        self.config = config
        self.logger = logger
        self.run_dir = run_dir
        self.add_generations = add_generations

        self.population_size = self.config.ga.POPULATION_SIZE
        self.generations = self.config.ga.GENERATIONS

        self.model_trainer = ModelTrainer(self.config, self.logger)



        self.all_generations_population = []
        self.fitness_cache = {}



        self.max_children = int(self.population_size * self.config.ga.MAX_CHILDREN_PER_GENERATION_FACTOR)
        if self.max_children == 0 and self.population_size > 0 : self.max_children = 1
        self.crossover_prob = self.config.ga.CROSSOVER_PROBABILITY
        self.mutation_prob = self.config.ga.MUTATION_PROBABILITY
        self.n_trials = self.config.ga.N_TRIALS_PER_EVALUATION
        self.epochs = self.config.ga.EPOCHS_PER_TRIAL
        self.fit_verbose = self.config.ga.FITNESS_VERBOSE_LEVEL
        self.patience = self.config.ga.PATIENCE_EARLY_STOPPING
        self.batch_size_options = self.config.ga.BATCH_SIZES_OPTIONS

        self.population = []
        self.best_fitness_history = []

    def _save_config(self):
        """Saves the configuration to a JSON file in the run directory."""
        config_path = os.path.join(self.run_dir, 'config.json')

        def sns_to_dict(sns):
            if isinstance(sns, list):
                return [sns_to_dict(item) for item in sns]
            if not hasattr(sns, '__dict__'):
                return sns
            return {key: sns_to_dict(value) for key, value in sns.__dict__.items()}

        with open(config_path, 'w') as f:
            json.dump(sns_to_dict(self.config), f, indent=4)
        self.logger.info(f"Configuration saved to {config_path}")




    def apply_mutation(self, chromosome_parts):
        """Applies mutation to all parts of a chromosome."""
        mutated_parts = [part[:] for part in chromosome_parts]


        if random.random() < self.mutation_prob:
            mutated_parts[0] = self.chromosome_helper.mutate_data_part(mutated_parts[0])


        if random.random() < self.mutation_prob:
            mutated_parts[1] = self.chromosome_helper._mutate_hp_part(mutated_parts[1], self.chromosome_helper.vartype_conv1d, self.chromosome_helper.varbound_conv1d)
        if random.random() < self.mutation_prob:
            mutated_parts[2] = self.chromosome_helper._mutate_hp_part(mutated_parts[2], self.chromosome_helper.vartype_conv2d, self.chromosome_helper.varbound_conv2d)
        if random.random() < self.mutation_prob:
             mutated_parts[3] = self.chromosome_helper._mutate_hp_part(mutated_parts[3], self.chromosome_helper.vartype_hp_lstm, self.chromosome_helper.varbound_hp_lstm)
        if random.random() < self.mutation_prob:
            mutated_parts[4] = self.chromosome_helper._mutate_hp_part(mutated_parts[4], self.chromosome_helper.vartype_mlp_shared, self.chromosome_helper.varbound_mlp_shared)
        if random.random() < self.mutation_prob:
            mutated_parts[5] = [random.randint(0, len(self.batch_size_options) - 1)]

        return mutated_parts


    def _decode_chromosome(self, chromosome_parts):
        """Decodes the unified chromosome structure."""
        data_part, hp1d, hp2d, hp_lstm, hp_mlp, batch_idx_part = chromosome_parts

        batch_size = self.batch_size_options[batch_idx_part[0]]
        loss_gene = data_part[2]
        gamma_gene = data_part[3]
        gamma = self.config.loss_function.GAMMA_OPTIONS[gamma_gene]
        class_weights = self.chromosome_helper.get_class_weights_from_chromosome(data_part, self.config.data_preprocessing.DATA_CACHE_DIR)

        return hp1d, hp2d, hp_lstm, hp_mlp, loss_gene, gamma, class_weights, batch_size


    def _calculate_fitness(self, chromosome_tuple):
        chromosome_parts = [list(part) for part in chromosome_tuple]
        self.logger.debug(f"Evaluating fitness for chromosome (hash: {hash(chromosome_tuple)})")

        data_part = chromosome_parts[0]
        win_size_idx, overlap_idx = data_part[0], data_part[1]
        win_size_s = self.config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS[win_size_idx]
        overlap_r = self.config.data_preprocessing.OVERLAP_RATIO_OPTIONS[overlap_idx]
        data_filename = f"{self.config.general.DATANAME_PREFIX}_ws_{win_size_s}s_ol_{overlap_r}.npz"
        data_filepath = os.path.join(self.config.data_preprocessing.DATA_CACHE_DIR, data_filename)

        try:
            loaded_data = np.load(data_filepath, allow_pickle=True)
            self.logger.info(f"Successfully loaded data from {data_filepath}")
        except FileNotFoundError:
            self.logger.error(f"Data file not found: {data_filepath}. Returning 0 fitness.")
            return 0.0

        temp_data_dict = {key: loaded_data[key] for key in loaded_data}


        hp1d, hp2d, hp_lstm, hp_mlp, loss_gene, gamma, class_weights, batch_size = self._decode_chromosome(chromosome_parts)

        total_f1_score = 0
        if temp_data_dict["y_dev"].shape[0] == 0 or temp_data_dict["y_valid"].shape[0] == 0:
            self.logger.warning("Training or validation data is empty. Returning 0 fitness.")
            return 0.0

        for trial in range(self.n_trials):
            self.logger.info(f"Fitness trial {trial + 1}/{self.n_trials}")
            model_builder = ModelBuilder(
                    input_shape_1d=temp_data_dict["X_time_dev"].shape[1:],
                    input_shape_2d=temp_data_dict["X_freq_dev"].shape[1:],
                    num_classes=int(temp_data_dict["num_classes"]),
                    config=self.config,
                    logger=self.logger
            )
            try:
                model = model_builder.build_model(
                    hp1d=hp1d, hp2d=hp2d, hp_lstm=hp_lstm, hp_mlp=hp_mlp, loss_gene=loss_gene,
                    gamma=gamma, class_weights=class_weights
                )
                total_params = model.count_params()
                model_size_kb = (total_params * 4) / 1024.0  # 4 bytes per float32 parameter
                max_size_kb = getattr(self.config.ga, 'MAX_MODEL_SIZE_KB', None)

                if max_size_kb is not None and model_size_kb > max_size_kb:
                    self.logger.info(f"Model size ({model_size_kb:.2f} KB) exceeds limit of {max_size_kb} KB. Skipping.")
                    del model, model_builder
                    tf.keras.backend.clear_session()
                    gc.collect()
                    return 0.0  # Assign 0 fitness to models that exceed the limit
            except Exception as e:
                self.logger.debug(f"Error building model: {e}. Returning 0 fitness.")
                return 0.0

            try:
                f1 = self.model_trainer.train_and_evaluate(
                    model, temp_data_dict, batch_size, self.epochs,
                    loss_gene, class_weights, self.fit_verbose, self.run_dir
                )
            except Exception as e:
                self.logger.error(f"Error training the trainer: {e}. Setting F1 to zero.")
                f1 = 0.0

            total_f1_score += f1
            del model, model_builder
            tf.keras.backend.clear_session()
            gc.collect()

        avg_f1_score = total_f1_score / self.n_trials if self.n_trials > 0 else 0
        self.logger.info(f"==> Evaluated Fitness: {avg_f1_score:.4f}")
        return avg_f1_score

    def _get_fitness(self, chromosome_parts):
        """Wrapper to handle caching for the fitness function."""
        chromosome_tuple = tuple(map(tuple, chromosome_parts))
        if chromosome_tuple in self.fitness_cache:
            self.logger.debug("Fitness cache HIT.")
            return self.fitness_cache[chromosome_tuple]

        self.logger.debug("Fitness cache MISS.")
        fitness = self._calculate_fitness(chromosome_tuple)
        self.fitness_cache[chromosome_tuple] = fitness
        return fitness

    def initialize_population(self):
        self.logger.info(f"Initializing population of size {self.population_size}")

        try:
            sample_win_size = self.config.data_preprocessing.WINDOW_SIZE_SECONDS_OPTIONS[0]
            sample_overlap = self.config.data_preprocessing.OVERLAP_RATIO_OPTIONS[0]
            sample_data_filename = f"{self.config.general.DATANAME_PREFIX}_ws_{sample_win_size}s_ol_{sample_overlap}.npz"
            sample_data_filepath = os.path.join(self.config.data_preprocessing.DATA_CACHE_DIR, sample_data_filename)
            sample_data = np.load(sample_data_filepath, allow_pickle=True)
            self.logger.info(f"Loaded sample data for initialization from {sample_data_filepath}")

            n_train_sample = len(sample_data["X_time_train"])
            n_dev_sample = int(n_train_sample * self.config.ga.DEV_RATIO)
            if n_dev_sample == 0 and n_train_sample > 0: n_dev_sample = 1

            if n_train_sample > 0:
                dev_indices_sample = np.random.choice(n_train_sample, size=n_dev_sample, replace=False)
                sample_x_time_dev_shape = sample_data["X_time_train"][dev_indices_sample].shape[1:]
                sample_x_freq_dev_shape = sample_data["X_freq_train"][dev_indices_sample].shape[1:]
            else:
                self.logger.warning("Sample training data is empty. Using validation data shapes.")
                sample_x_time_dev_shape = sample_data["X_time_valid"].shape[1:]
                sample_x_freq_dev_shape = sample_data["X_freq_valid"].shape[1:]

            sample_num_classes = int(sample_data["num_classes"])

        except Exception as e:
            self.logger.error(f"Could not load sample data for initialization. Error: {e}. Population initialization will fail.")
            return

        self.population = []
        while len(self.population) < self.population_size:
            chromosome_parts = self.chromosome_helper.create_full_random_chromosome()

            try:
                _hp1d, _hp2d, _hp_lstm, _hp_mlp, _, _, _, _ = self._decode_chromosome(chromosome_parts)
                temp_model_builder = ModelBuilder(
                    input_shape_1d=sample_x_time_dev_shape,
                    input_shape_2d=sample_x_freq_dev_shape,
                    num_classes=sample_num_classes,
                    config=self.config,
                    logger=self.logger
                )

                temp_model_builder.build_model(_hp1d, _hp2d, _hp_lstm, _hp_mlp, 0, 2.0, np.ones(sample_num_classes))
                tf.keras.backend.clear_session()
            except Exception as e:
                self.logger.warning(f"Initial chromosome failed build check. Retrying generation.")







                continue

            fitness = self._get_fitness(chromosome_parts)
            self.population.append([chromosome_parts, fitness])
            self.logger.info(f"Initialized individual {len(self.population)}/{self.population_size} with fitness {fitness:.4f}")

        self.population.sort(key=lambda x: x[1], reverse=True)

    def select_parents(self):
        tournament_size = max(2, self.population_size // 5)
        if not self.population: return None, None

        best_p1, best_p2 = None, None

        tournament_p1 = random.sample(self.population, tournament_size)
        tournament_p1.sort(key=lambda x: x[1], reverse=True)
        best_p1 = tournament_p1[0][0]

        while True:
            tournament_p2 = random.sample(self.population, tournament_size)
            tournament_p2.sort(key=lambda x: x[1], reverse=True)
            current_best_p2_parts = tournament_p2[0][0]
            if current_best_p2_parts != best_p1 or self.population_size <=1 :
                best_p2 = current_best_p2_parts
                break
            if tournament_size == self.population_size and self.population_size > 1:
                self.logger.warning("Could not find a different parent 2, re-using parent 1. Population might be converging.")
                best_p2 = best_p1
                break

        return best_p1, best_p2





    def _save_checkpoint(self, generation, patience_counter):
        """Saves the current state of the GA to a checkpoint file."""
        checkpoint_path = os.path.join(self.run_dir, "ga_checkpoint.pkl")
        state = {
            'generation': generation,
            'population': self.population,
            'best_fitness_history': self.best_fitness_history,
            'patience_counter': patience_counter,
            'cache_dump': self.fitness_cache,
            'random_state': random.getstate(),
            'numpy_random_state': np.random.get_state(),
        }
        try:
            with open(checkpoint_path, "wb") as f:
                pickle.dump(state, f)
            self.logger.info(f"Successfully saved GA checkpoint for generation {generation} to {checkpoint_path}")



            if self.population:
                best_individual_path = os.path.join(self.run_dir, "best_individual.pkl")
                with open(best_individual_path, "wb") as f:

                    pickle.dump(self.population[0], f)
                self.logger.info(f"Updated best_individual.pkl with fitness {self.population[0][1]:.4f}")

        except Exception as e:
            self.logger.error(f"Failed to save checkpoint: {e}")

    def _load_checkpoint(self):
        """Loads the GA state from a checkpoint file if it exists."""
        checkpoint_path = os.path.join(self.run_dir, "ga_checkpoint.pkl")
        if not os.path.exists(checkpoint_path):
            self.logger.info("No checkpoint file found. Starting a new GA run.")
            return 0, 0

        try:
            with open(checkpoint_path, "rb") as f:
                state = pickle.load(f)

            start_gen = state['generation'] + 1
            self.population = state['population']
            self.best_fitness_history = state['best_fitness_history']
            patience_counter = state['patience_counter']
            random.setstate(state['random_state'])
            np.random.set_state(state['numpy_random_state'])


            self.fitness_cache = state.get('cache_dump', {})


            self.logger.info(f"Successfully loaded GA state from checkpoint. Resuming from generation {start_gen}.")
            self.logger.info(f"Restored population size: {len(self.population)}. Best fitness so far: {self.best_fitness_history[-1]:.4f}")
            self.logger.info(f"Restored fitness cache with {len(self.fitness_cache)} entries.")
            return start_gen, patience_counter

        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {e}. Starting a new run.")


            return 0, 0

    def crossover_and_mutate(self, p1_parts, p2_parts):
        """Performs crossover on all parts, then applies mutation to children."""
        c1_parts, c2_parts = [], []


        for i in range(len(p1_parts)):
            c1_part, c2_part = self.chromosome_helper.crossover_part(p1_parts[i], p2_parts[i])
            c1_parts.append(c1_part)
            c2_parts.append(c2_part)


        c1_parts = self.apply_mutation(c1_parts)
        c2_parts = self.apply_mutation(c2_parts)

        c1_fitness = self._get_fitness(c1_parts)
        c2_fitness = self._get_fitness(c2_parts)

        return [[c1_parts, c1_fitness], [c2_parts, c2_fitness]]

    def run(self):
        self.logger.info("Starting Genetic Algorithm...")
        self._save_config()


        archive_checkpoints_dir = os.path.join(self.run_dir, "archive_checkpoints")
        os.makedirs(archive_checkpoints_dir, exist_ok=True)

        start_gen, patience_counter = self._load_checkpoint()

        if self.add_generations is not None and start_gen > 0:


            new_target_generation = start_gen + self.add_generations
            self.generations = new_target_generation
            self.logger.info(f"EXTENDING RUN by {self.add_generations} generations. New target generation count: {self.generations}")

        if start_gen == 0:

            self.initialize_population()
            if not self.population:
                self.logger.error("Population initialization failed. Exiting.")
                return None, False
            self.best_fitness_history.append(self.population[0][1])
            self.logger.info(f"Initial best fitness: {self.best_fitness_history[0]:.4f}")
            self._save_checkpoint(generation=0, patience_counter=patience_counter)
            update_best_model_info(
                ga_instance=self,
                best_chromosome_parts=self.population[0][0],
                config=self.config,
                logger=self.logger,
                run_dir=self.run_dir
            )

        for gen in range(start_gen, self.generations):
            self.logger.info(f"--- Generation {gen + 1}/{self.generations} ---")


            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_filename = os.path.join(archive_checkpoints_dir,
                                          f"{self.config.general.DATANAME_PREFIX}-gen{gen}_{timestamp}.pkl")
            with open(archive_filename, "wb") as f:
                pickle.dump(self.population, f)
            self.logger.info(f"Archived population for start of generation {gen + 1} to {archive_filename}")

            existing_chromosomes = {tuple(map(tuple, ind[0])) for ind in self.population}

            new_children = []
            attempts = 0
            max_attempts = self.max_children * 5


            while len(new_children) < self.max_children and attempts < max_attempts:
                p1_parts, p2_parts = self.select_parents()
                if p1_parts is None or p2_parts is None:
                    attempts += 1
                    continue


                if random.random() < self.crossover_prob:
                    children = self.crossover_and_mutate(p1_parts, p2_parts)
                else:

                    child1_mutated = self.apply_mutation(p1_parts)
                    child2_mutated = self.apply_mutation(p2_parts)
                    children = [
                        [child1_mutated, self._get_fitness(child1_mutated)],
                        [child2_mutated, self._get_fitness(child2_mutated)]
                    ]



                for child_parts, fitness in children:
                    child_tuple = tuple(map(tuple, child_parts))
                    if child_tuple not in existing_chromosomes:
                        new_children.append([child_parts, fitness])
                        existing_chromosomes.add(child_tuple)
                        self.logger.info(f"Generated a unique child with fitness {fitness:.4f}")

                        if len(new_children) >= self.max_children:
                            break
                attempts += 1

            if attempts >= max_attempts:
                self.logger.warning(f"Could not generate enough unique children after {max_attempts} attempts. Population may be stagnating.")


            self.population.extend(new_children)
            self.population.sort(key=lambda x: x[1], reverse=True)
            self.population = self.population[:self.population_size]
            self.all_generations_population.append(list(self.population))

            current_best_fitness = self.population[0][1]

            new_best_found = len(self.best_fitness_history) == 0 or current_best_fitness > self.best_fitness_history[-1]

            if new_best_found:
                 previous_best = self.best_fitness_history[-1] if self.best_fitness_history else 0.0
                 self.logger.info(f"✨ New Best Fitness Found: {current_best_fitness:.4f} (previously {previous_best:.4f}) ✨")
                 self.best_fitness_history.append(current_best_fitness)
            else:
                 # Maintain fitness history tracking without printing the "New Best" banner
                 self.best_fitness_history.append(self.best_fitness_history[-1])

            # Call this at the end of EVERY generation to refresh the GUI dashboard
            self.logger.info(f"Updating generation {gen + 1} metrics for the GUI...")
            update_best_model_info(self, self.population[0][0], self.config, self.logger, self.run_dir)

            self.logger.info(f"Generation {gen + 1} best fitness: {current_best_fitness:.4f}")

            self.logger.info(f"Top 3 fitnesses: {[round(ind[1], 4) for ind in self.population[:3]]}")

            best_chromosome = self.population[0][0]
            pretty_string = pretty_print_chromosome(best_chromosome, self.config, self.chromosome_helper.num_classes)
            self.logger.info(f"--- Best Architecture in Gen {gen + 1} ---\n{pretty_string}\n---------------------------------")


            if len(self.best_fitness_history) > 1 and current_best_fitness > self.best_fitness_history[-2]:
                patience_counter = 0
            else:
                patience_counter += 1


            self._save_checkpoint(generation=gen, patience_counter=patience_counter)

            if patience_counter >= self.patience:
                self.logger.info(f"Early stopping at generation {gen + 1} due to no improvement for {self.patience} generations.")
                break


        self.logger.info("Genetic Algorithm search phase finished.")
        self.logger.info(f"Final Best Fitness Achieved: {self.population[0][1]:.4f}")
        self.logger.info("--- Final Best Architecture Found by GA ---")
        best_chromosome_final = self.population[0][0]
        final_pretty_string = pretty_print_chromosome(best_chromosome_final, self.config, self.chromosome_helper.num_classes)
        self.logger.info(f"\n{final_pretty_string}\n" + "-"*45)



        final_pop_filename = os.path.join(self.run_dir, f"{self.config.general.DATANAME_PREFIX}-final_population.pkl")
        with open(final_pop_filename, "wb") as f:
            pickle.dump(self.population, f)
        self.logger.info(f"Saved final population to {final_pop_filename}")

        all_pops_filename = os.path.join(self.run_dir,
                                 f"{self.config.general.DATANAME_PREFIX}-all_generations_population.pkl")
        with open(all_pops_filename, "wb") as f:
            pickle.dump(self.all_generations_population, f)
        self.logger.info(f"Saved all generations population data to {all_pops_filename}")


        return self.population[0], True
