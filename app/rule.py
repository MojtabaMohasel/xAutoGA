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
from ruleopt.solver import ORToolsSolver
from sklearn.metrics import *
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_loader import load_individual_generations, flatten_generations_data, get_num_classes_from_generations


def get_gene_type(gene_name):
    """Returns the data type of a gene based on its name."""
    if gene_name in ["dropout_rate", "l1_reg", "learning_rate", 'recurrent_dropout']:
        return "float"
    elif gene_name in ["filters", "kernel_size", "strides", "units"]:
        return "int"
    else:
        return "categorical"







def generate_features_and_types(config, num_classes):
    """
    Generates lists of feature names and their types for the active streams
    in the chromosome, matching the intelligent chromosome generation.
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
    Parses the config and feature lists to create comprehensive decoding maps.
    This version correctly looks up bounds and options for every feature type.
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
    """Checks if a rule contains conditions for blocks that it also deactivates."""
    conditions = rule["rule"]
    for feature in conditions:

        if "_Block_" in feature and not feature.endswith("_is_active"):

            parts = feature.split("_")
            is_active_feature = f"{parts[0]}_{parts[1]}_{parts[2]}_is_active"



            if conditions.get(is_active_feature, {}).get("ub", 1) <= 0.5:
                return False
    return True


def format_condition(feature, cond, decoding_maps):
    """Formats a single rule condition into a human-readable string."""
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
    """Filters, sorts, and prints the top rules for a specific class in a readable format."""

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
    Performs k-fold cross-validation to find the most consistent and robust rules
    for a specified target class using the RUGClassifier.

    This function trains a new model on each fold, extracts the high-weight rules,
    aggregates them, and prints a sorted list of the most frequent and impactful rules.

    Args:
        X (np.ndarray): The feature data.
        y (np.ndarray): The target labels.
        feature_names (list): A list of names for each feature column in X.
        decoding_maps (dict): The dictionary used by `format_condition` to make rules readable.
        target_class (int): The class label for which to find predictive rules.
        n_splits (int, optional): The number of folds for cross-validation. Defaults to 10.
        top_n_rules (int, optional): The number of top rules to print in the final summary. Defaults to 10.
        min_weight (float, optional): The minimum weight a rule must have to be considered. Defaults to 0.5.
        max_depth (int, optional): The max_depth parameter for the RUGClassifier's trees. Defaults to 8.
        max_rmp_calls (int, optional): The max_rmp_calls parameter for the RUGClassifier. Defaults to 30.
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
            solver=ORToolsSolver(),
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
    Main function to run the rule extraction process for a given run_id.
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




























