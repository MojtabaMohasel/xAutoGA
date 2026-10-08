import glob
import json
import math
import os
import pickle
import re
from collections import defaultdict

import numpy as np
from ruleopt import RUGClassifier
from ruleopt.explainer import Explainer
from ruleopt.rule_cost import Gini
from ruleopt.solver import HiGHSSolver
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_loader import load_individual_generations, flatten_generations_data, get_num_classes_from_generations


def get_gene_type(gene_name):
    """
    Determines the variable data type ('float', 'int', or 'categorical') for a named chromosome gene.

    Input:
        gene_name (str): Identifier of the hyperparameter (e.g. 'dropout_rate', 'filters', 'activation').

    Processing:
        - Returns 'float' for continuous regularizers ('dropout_rate', 'l1_reg', 'learning_rate', 'recurrent_dropout').
        - Returns 'int' for integer discrete counts ('filters', 'kernel_size', 'strides', 'units').
        - Returns 'categorical' for discrete choices and binary toggles ('is_active', 'activation', 'padding', 'pool_type', etc.).

    Output:
        str: Gene type classifier string ('float', 'int', or 'categorical').

    Subsequent Stage:
        - In rule.py: Passed into generate_features_and_types() to align each column of feature matrix X
          with its mathematical interpretation during RuleOpt decision tree extraction.
    """
    if gene_name in ["dropout_rate", "l1_reg", "learning_rate", 'recurrent_dropout']:
        return "float"
    elif gene_name in ["filters", "kernel_size", "strides", "units"]:
        return "int"
    else:
        return "categorical"







def generate_features_and_types(config, num_classes):
    """
    Constructs feature column names and data types matching the flattened chromosome layout.

    Input:
        config (dict): Run configuration dictionary containing network_structure and active stream flags.
        num_classes (int): Number of target classification categories.

    Processing:
        1. Emits data-level feature names and types ('Data_WindowSize_Index', 'Data_OverlapRatio_Index',
           'Data_LossFunction_Type', 'Data_LossFunction_Gamma_Index', 'Data_ClassWeight_<k>_Idx').
        2. Iterates over active neural streams (CNN-1D, CNN-2D, LSTM) adding block-level feature names
           (e.g. 'Conv1D_Block_0_filters', 'Conv1D_Post_dropout_rate') and querying get_gene_type().
        3. Appends shared MLP head features and global network learning parameters ('Network_l1_reg', 'Network_learning_rate').
        4. Appends training batch size feature name ('Training_BatchSize_Idx').
        5. Validates identical lengths between feature_names and feature_types via assertion.

    Output:
        Tuple[List[str], List[str]]:
            - feature_names (List[str]): Ordered column names corresponding to columns of matrix X.
            - feature_types (List[str]): Corresponding variable types ('float', 'int', 'categorical').

    Subsequent Stage:
        - In rule.py: Passed to build_decoding_maps() and Explainer.retrieve_rule_details() to map
          mathematical tree splits back to human-readable design rules.
    """
    feature_names, feature_types = [], []
    ns = config["network_structure"]
    active_streams = config["ga"]["ACTIVE_STREAMS"]


    CONV_GENE_ORDER = ['is_active', 'filters', 'kernel_size', 'activation', 'padding', 'strides', 'use_bn', 'use_pool', 'pool_type']
    POST_CONV_GENE_ORDER = ['global_pooling', 'use_dropout', 'dropout_rate']
    LSTM_GENE_ORDER = ['is_active', 'units', 'activation', 'recurrent_dropout', 'use_bn', 'use_dropout', 'dropout_rate']
    MLP_GENE_ORDER = ['is_active', 'use_bn', 'use_dense', 'units', 'activation', 'use_dropout', 'dropout_rate']
    NETWORK_PARAMS_GENE_ORDER = ['l1_reg', 'learning_rate']


    data_genes = ["WindowSize_Index", "OverlapRatio_Index", "LossFunction_Type", "LossFunction_Gamma_Index"]
    for gene in data_genes:
        feature_names.append(f"Data_{gene}"); feature_types.append("categorical")
    for i in range(num_classes):
        feature_names.append(f"Data_ClassWeight_{i}_Idx"); feature_types.append("categorical")


    if active_streams.get("cnn_1d", False):
        for i in range(ns["N_CONV_BLOCKS_1D"]):
            for gene in CONV_GENE_ORDER:
                feature_names.append(f"Conv1D_Block_{i}_{gene}"); feature_types.append(get_gene_type(gene))
        for gene in POST_CONV_GENE_ORDER:
            feature_names.append(f"Conv1D_Post_{gene}"); feature_types.append(get_gene_type(gene))


    if active_streams.get("cnn_2d", False):
        for i in range(ns["N_CONV_BLOCKS_2D"]):
            for gene in CONV_GENE_ORDER:
                feature_names.append(f"Conv2D_Block_{i}_{gene}"); feature_types.append(get_gene_type(gene))
        for gene in POST_CONV_GENE_ORDER:
            feature_names.append(f"Conv2D_Post_{gene}"); feature_types.append(get_gene_type(gene))


    if active_streams.get("lstm", False):
        for i in range(ns["N_LSTM_BLOCKS"]):
            for gene in LSTM_GENE_ORDER:
                feature_names.append(f"LSTM_Block_{i}_{gene}"); feature_types.append(get_gene_type(gene))


    for i in range(ns["N_MLP_BLOCKS"]):
        for gene in MLP_GENE_ORDER:
            feature_names.append(f"MLP_Block_{i}_{gene}"); feature_types.append(get_gene_type(gene))
    for gene in NETWORK_PARAMS_GENE_ORDER:
        feature_names.append(f"Network_{gene}"); feature_types.append(get_gene_type(gene))


    feature_names.append("Training_BatchSize_Idx"); feature_types.append("categorical")


    assert len(feature_names) == len(feature_types), "Internal error: feature_names and feature_types lists have different lengths!"

    return feature_names, feature_types







#




#









#





#



#





#


#



#



#


#




#









def build_decoding_maps(config, feature_names, feature_types):
    """
    Constructs decoding dictionaries translating encoded gene indices into original parameter values.

    Input:
        config (dict): Run configuration dictionary.
        feature_names (List[str]): Ordered list of feature names.
        feature_types (List[str]): Corresponding feature variable types ('float', 'int', 'categorical').

    Processing:
        1. Initializes mapping containers for types, numerical bounds, and categorical label lists.
        2. Maps data preprocessing indices to human-readable option arrays (window size, overlap ratio, loss type, gamma, class weights).
        3. Identifies block-level architectural features (conv, lstm, mlp) and looks up their defined search bounds.
        4. Associates categorical block parameters with corresponding string labels (e.g. activation functions, padding modes, pool types).
        5. Associates training batch size index with configured batch size values.

    Output:
        dict: Composite decoding map dictionary containing:
            - "types": {feature_name: "real" | "int" | "categorical"}
            - "bounds": {feature_name: [min_val, max_val]}
            - "cat_maps": {feature_name: [option_0, option_1, ...]}

    Subsequent Stage:
        - In rule.py: Passed into format_condition() and find_robust_rules() to convert mathematical
          split inequalities into intuitive human-readable design recommendations.
    """
    maps = {"types": {}, "bounds": {}, "cat_maps": {}}
    ns = config["network_structure"]


    binary_map = ["False", "True"]
    pool_type_map = ["MaxPooling", "AveragePooling"]

    for name, ftype in zip(feature_names, feature_types):
        maps["types"][name] = "real" if ftype == "float" else ftype

        if name.startswith("Data_"):
            if "WindowSize" in name: maps["cat_maps"][name] = config["data_preprocessing"]["WINDOW_SIZE_SECONDS_OPTIONS"]
            elif "OverlapRatio" in name: maps["cat_maps"][name] = config["data_preprocessing"]["OVERLAP_RATIO_OPTIONS"]
            elif "LossFunction_Type" in name: maps["cat_maps"][name] = ["cross_entropy", "focal_loss"]
            elif "Gamma" in name: maps["cat_maps"][name] = config["loss_function"]["GAMMA_OPTIONS"]
            elif "ClassWeight" in name: maps["cat_maps"][name] = config["loss_function"]["CLASS_WEIGHT_MULTIPLIER_OPTIONS"]

        elif "_Block_" in name:
            gene_name = "_".join(name.split("_")[3:])
            if name.startswith("Conv"):
                bounds = ns["conv_block_bounds"][gene_name]
                maps["bounds"][name] = bounds
                if ftype == "categorical":
                    if gene_name == "activation": maps["cat_maps"][name] = config["mappings"]["ACTIVATION_MAP"]
                    elif gene_name == "padding": maps["cat_maps"][name] = list(config["mappings"]["PADDING_MAP"].values())
                    elif gene_name == "pool_type": maps["cat_maps"][name] = pool_type_map
                    else: maps["cat_maps"][name] = binary_map


            elif name.startswith("LSTM"):
                bounds = ns["lstm_block_bounds"][gene_name]
                maps["bounds"][name] = bounds
                if ftype == "categorical":
                    if gene_name == "activation":
                        maps["cat_maps"][name] = config["mappings"]["ACTIVATION_MAP"]
                    else:

                        maps["cat_maps"][name] = binary_map


            elif name.startswith("MLP"):
                bounds = ns["mlp_block_bounds"][gene_name]
                maps["bounds"][name] = bounds
                if ftype == "categorical":
                    if gene_name == "activation": maps["cat_maps"][name] = config["mappings"]["ACTIVATION_MAP"]
                    else: maps["cat_maps"][name] = binary_map

        elif name.startswith("Conv1D_Post_") or name.startswith("Conv2D_Post_"):
            gene_name = "_".join(name.split("_")[2:])
            bounds = ns["post_conv_bounds"][gene_name]
            maps["bounds"][name] = bounds
            if ftype == "categorical": maps["cat_maps"][name] = binary_map

        elif name.startswith("Network_"):
            gene_name = "_".join(name.split("_")[1:])
            maps["bounds"][name] = ns["network_params_bounds"][gene_name]

        elif name == "Training_BatchSize_Idx":
            maps["cat_maps"][name] = config["ga"]["BATCH_SIZES_OPTIONS"]

    return maps

def is_rule_valid(rule):
    """
    Validates logical consistency of an extracted rule to prevent contradictory condition clauses.

    Input:
        rule (dict): Rule dictionary containing 'rule' conditions mapping feature names to bound bounds {'lb': ..., 'ub': ...}.

    Processing:
        1. Scans rule conditions for layer-internal parameters (e.g. 'Conv1D_Block_0_filters').
        2. Checks whether the parent block's activation toggle ('..._is_active') is also constrained.
        3. If a parameter condition is specified for a block that the rule simultaneously deactivates
           (i.e. is_active upper bound <= 0.5), marks the rule as logically invalid.

    Output:
        bool: True if the rule conditions are internally consistent; False if logically contradictory.

    Subsequent Stage:
        - In rule.py: Used in find_robust_rules() and display_best_rules() to filter out degenerate rules.
    """
    conditions = rule["rule"]
    for feature in conditions:

        if "_Block_" in feature and not feature.endswith("_is_active"):

            parts = feature.split("_")
            is_active_feature = f"{parts[0]}_{parts[1]}_{parts[2]}_is_active"



            if conditions.get(is_active_feature, {}).get("ub", 1) <= 0.5:
                return False
    return True


def format_condition(feature, cond, decoding_maps):
    """
    Formats a single numerical decision-tree inequality into a human-readable statement.

    Input:
        feature (str): Feature column name (e.g. 'Data_WindowSize_Index', 'Conv1D_Block_0_filters').
        cond (dict): Inequality bounds dict with lower bound 'lb' and upper bound 'ub'.
        decoding_maps (dict): Decoding lookup maps produced by build_decoding_maps().

    Processing:
        1. Checks variable type ('categorical', 'int', or 'real').
        2. For categorical features: translates integer range [lb, ub] into corresponding discrete labels
           (e.g. "Data_WindowSize == 4.0" or "Activation in ['relu', 'elu']").
        3. For integer features: formats integer interval "min <= feature <= max".
        4. For real continuous features: formats decimal interval with 4 digits of precision "min <= feature <= max".

    Output:
        str: Human-readable condition clause string.

    Subsequent Stage:
        - In rule.py: Chained together with ' AND ' to construct full IF-THEN explanation rules.
    """
    ftype = decoding_maps["types"].get(feature, "real")
    lb, ub = cond["lb"], cond["ub"]


    if ftype == "categorical":
        options = decoding_maps["cat_maps"].get(feature)
        if not options:
            return f"{feature}: {lb:.2f} < val <= {ub:.2f}  (CAT-MAP-MISSING)"



        start_idx = -float("inf") if lb == -float("inf") else math.ceil(lb + 1e-9)
        end_idx = float("inf") if ub == float("inf") else math.floor(ub - 1e-9)


        selected = options[max(0, start_idx) : min(len(options), end_idx + 1)]

        if len(selected) == 1:
            return f"{feature} == {repr(selected[0])}"
        elif len(selected) == len(options) or not selected:
            return f"{feature} can be any value"
        else:
            return f"{feature} in {selected}"


    elif ftype == "int":

        start_val = -float("inf") if lb == -float("inf") else math.ceil(lb + 1e-9)


        end_val = float("inf") if ub == float("inf") else math.floor(ub - 1e-9)


        if start_val == end_val:
            return f"{feature} == {start_val}"
        else:
            min_b, max_b = decoding_maps["bounds"][feature]
            lower = start_val if lb > -float("inf") else min_b
            upper = end_val if ub < float("inf") else max_b
            return f"{int(lower)} <= {feature} <= {int(upper)}"


    else:
        min_b, max_b = decoding_maps["bounds"][feature]
        lower = lb if lb > -float("inf") else min_b
        upper = ub if ub < float("inf") else max_b
        return f"{lower:.4f} <= {feature} <= {upper:.4f}"


def display_best_rules(all_rules, class_label, decoding_maps, num_rules=10):
    """
    Filters, ranks, and prints the top surrogate rules predicting a target performance class.

    Input:
        all_rules (List[dict]): List of candidate rule dictionaries extracted from RUGClassifier.
        class_label (int): Target quartile class (e.g. 2 for Top 25%, 0 for Bottom 25%).
        decoding_maps (dict): Decoding maps produced by build_decoding_maps().
        num_rules (int, optional): Maximum number of top rules to display (default: 10).

    Processing:
        1. Filters rules matching target class label that pass is_rule_valid() validation.
        2. Sorts rules descending by weight and ascending by condition complexity count.
        3. Formats each rule's conditions using format_condition().
        4. Prints formatted IF-THEN rule structures with weights and condition counts to standard output.

    Output:
        None: Prints formatted rules to stdout console.

    Subsequent Stage:
        - Provides immediate console visibility into discovered neural architecture design heuristics.
    """
    active_rules = [
        r for r in all_rules if r["label"] == class_label and is_rule_valid(r)
    ]
    best_rules = sorted(active_rules, key=lambda r: (-r["weight"], len(r["rule"])))

    print(
        f"--- Top {min(num_rules, len(best_rules))} Rules for Class: {class_label} ---"
    )
    for i, rule in enumerate(best_rules[:num_rules]):



        conditions = [
            format_condition(feature, cond, decoding_maps)
            for feature, cond in rule["rule"].items()
        ]


        print(
            f"\nRule #{i+1} (Weight: {rule['weight']:.3f}, Conditions: {len(rule['rule'])})"
        )
        if not conditions:
            print("  (No specific conditions, likely a default rule)")
        else:
            print("  IF")

            print("    " + "\n    AND ".join(conditions).replace("_Index", ""))

        print(f"  THEN PREDICT CLASS: {class_label}")
        print("-" * 40)






def find_robust_rules(
    X,
    y,
    feature_names,
    decoding_maps,
    target_class,
    n_splits=10,
    top_n_rules=10,
    min_weight=0.5,
    max_depth=8,
    max_rmp_calls=30,
):
    """
    Performs stratified k-fold cross-validation to extract robust, generalizable surrogate design rules.

    Input:
        X (np.ndarray): Flattened chromosome feature matrix of shape (num_individuals, num_genes).
        y (np.ndarray): Discretized performance quartile target labels of shape (num_individuals,)
                        where 2 = Top 25% (High Performance), 1 = Middle 50%, 0 = Bottom 25% (Low Performance).
        feature_names (List[str]): Feature column names matching columns in X.
        decoding_maps (dict): Decoding maps dictionary generated by build_decoding_maps().
        target_class (int): Quartile label to extract rules for (e.g. 2 for high performance, 0 for low performance).
        n_splits (int, optional): Number of stratified folds for cross-validation (default: 10).
        top_n_rules (int, optional): Number of top recurring rules to return (default: 10).
        min_weight (float, optional): Minimum RuleOpt rule weight threshold (default: 0.5).
        max_depth (int, optional): Maximum decision tree depth in RUGClassifier (default: 8).
        max_rmp_calls (int, optional): Maximum restricted master problem iterations in column generation (default: 30).

    Processing:
        1. Splits (X, y) into stratified training and validation folds.
        2. Fits a RuleOpt RUGClassifier (HiGHSSolver, Gini cost, balanced class weights) on each fold.
        3. Uses RuleOpt Explainer to extract mathematical rule inequalities and their associated weights.
        4. Filters rules for target_class passing is_rule_valid() and exceeding min_weight.
        5. Aggregates identical rules across folds using a canonical condition key.
        6. Ranks rules by cross-validation stability (fold frequency count) and average weight.
        7. Formats the top rules into human-readable text blocks using format_condition().

    Output:
        str: Formatted multi-line text report detailing the top recurring surrogate rules, their
        cross-validation stability count, and their average model weights.

    Subsequent Stage:
        - Printed in terminal output, rendered in GUI Explainability tab, and passed into LLM prompt
          synthesizer to formulate natural-language neural design principles.
    """

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rule_counts = defaultdict(int)
    rule_weights = defaultdict(list)


    print(
        f"Starting {n_splits}-fold cross-validation for rule extraction for Class {target_class}..."
    )

    for fold, (train_index, val_index) in enumerate(kf.split(X, y)):


        X_train, y_train = X[train_index], y[train_index]
        X_val, y_val = X[val_index], y[val_index]

        rug = RUGClassifier(
            solver=HiGHSSolver(),
            max_rmp_calls=max_rmp_calls,
            rule_cost=Gini(),
            random_state=fold,
            max_depth=max_depth,
            class_weight="balanced",
        )

        rug.fit(X_train, y_train)


        exp = Explainer(rug)
        rule_details = exp.retrieve_rule_details(
            feature_names=feature_names, info=False
        )


        for rule in rule_details.values():
            if rule["label"] == target_class and is_rule_valid(rule):
                if rule["weight"] >= min_weight:
                    conditions = rule["rule"]
                    canonical_key = str(sorted(conditions.items()))
                    rule_counts[canonical_key] += 1
                    rule_weights[canonical_key].append(rule["weight"])



    sorted_rules = sorted(
        rule_counts.items(),
        key=lambda item: (item[1], np.mean(rule_weights[item[0]])),
        reverse=True,
    )

    output_lines = []
    output_lines.append(
        f"--- Top {min(top_n_rules, len(sorted_rules))} Rules for Class {target_class} (min weight >= {min_weight}) ---\n"
    )

    if not rule_counts:
        output_lines.append(
            f"No rules found meeting the minimum weight threshold of {min_weight}."
        )
        return "\n".join(output_lines)



    eval_context = {"inf": float("inf")}

    for i, (rule_key_str, count) in enumerate(sorted_rules[:top_n_rules]):
        avg_weight = np.mean(rule_weights[rule_key_str])
        conditions_list = eval(rule_key_str, eval_context)
        rule_for_display = {"rule": dict(conditions_list)}



        output_lines.append(
            f"Rule #{i+1} (Found in {count}/{n_splits} folds, Avg Weight: {avg_weight:.3f})"
        )
        output_lines.append("  IF")

        conditions_str_list = [
            format_condition(feature, cond, decoding_maps)
            for feature, cond in rule_for_display["rule"].items()
        ]


        output_lines.append(
            "    " + "\n    AND ".join(conditions_str_list).replace("_Index", "")
        )
        output_lines.append("-" * 50)
    return "\n".join(output_lines)








#


#

#


#



#

#


#











#
#












#




import argparse

def main(run_id):
    """
    Main execution workflow for extracting explainable rule-based architectural design heuristics.

    Input:
        run_id (str): Run folder name under the 'results/' directory.

    Processing:
        1. Loads run configuration from results/<run_id>/config.json.
        2. Loads all archived generation populations via load_individual_generations().
        3. Flattens generational individuals into feature matrix X and fitness vector y via flatten_generations_data().
        4. Reconstructs chromosome feature names and data types via generate_features_and_types().
        5. Asserts chromosome feature length matches feature names count.
        6. Discretizes fitness values into performance quartiles (0 = bottom 25%, 1 = middle 50%, 2 = top 25%).
        7. Builds decoding maps using build_decoding_maps().
        8. Executes stratified k-fold rule extraction via find_robust_rules() for both high-performing
           and low-performing model cohorts.

    Output:
        None: Prints high-performance and low-performance rule reports to standard output.

    Subsequent Stage:
        - Rules provide transparent design heuristics for researchers and can be consumed by the
          GUI or LLM synthesis pipelines.
    """
    base_dir = "results"
    run_dir = os.path.join(base_dir, run_id)
    if not os.path.isdir(run_dir):
        print(f"Error: Run directory not found at '{run_dir}'")
        return

    config_path = os.path.join(run_dir, 'config.json')
    checkpoints_dir = os.path.join(run_dir, "archive_checkpoints")

    try:
        with open(config_path, "r") as f:
            config = json.load(f)
    except FileNotFoundError:
        print(f"Error: config.json not found in '{run_dir}'")
        return



    all_generations_list = load_individual_generations(checkpoints_dir, config['general']['DATANAME_PREFIX'])

    if not all_generations_list:
        print("No generation checkpoint data found. Aborting rule extraction.")
        return


    num_classes = get_num_classes_from_generations(all_generations_list)


    population, fitness = flatten_generations_data(all_generations_list)


    feature_names, feature_types = generate_features_and_types(config, num_classes)

    num_genes = population.shape[1]
    num_feature_names = len(feature_names)

    assert num_genes == num_feature_names, (
        f"CRITICAL ERROR: Mismatch between chromosome length and generated feature names.\n"
        f"Number of genes in flattened chromosome: {num_genes}\n"
        f"Number of feature names generated: {num_feature_names}\n"
        f"This usually means generate_features_and_types() in rule.py is out of sync with "
        f"create_full_random_chromosome() in genetic_optimizer.py."
    )
    print(f"Chromosome length ({num_genes}) and feature name count ({num_feature_names}) match. Proceeding with rule extraction.")


    X = population
    y_fitness = fitness.flatten()

    Q1 = np.percentile(y_fitness, 25)
    Q3 = np.percentile(y_fitness, 75)

    y_class = np.select(
        [y_fitness <= Q1, (y_fitness > Q1) & (y_fitness < Q3), y_fitness >= Q3],
        [0, 1, 2],
        default=1
    )

    decoding_maps = build_decoding_maps(config, feature_names, feature_types)

    print("--- Finding Rules for High-Performance Models (Top 25%) ---")
    high_perf_rules_text = find_robust_rules(
        X, y_class, feature_names, decoding_maps, target_class=2, n_splits=5
    )
    print(high_perf_rules_text)

    print("\n\n--- Finding Rules for Low-Performance Models (Bottom 25%) ---")
    low_perf_rules_text = find_robust_rules(
        X, y_class, feature_names, decoding_maps, target_class=0, n_splits=5
    )
    print(low_perf_rules_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract design rules from a completed xAutoGA run.")
    parser.add_argument("run_id", type=str, help="The ID of the run folder inside the 'results' directory.")
    args = parser.parse_args()
    main(args.run_id)




























