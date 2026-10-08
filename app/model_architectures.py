import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, backend as K


@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class ConditionalPoolingLayer1D(layers.Layer):
    """
    Dimension-guarded 1D pooling layer for dynamic neural architecture search.

    Prevents dimension collapse errors during automated search. If the temporal
    dimension of the incoming tensor is smaller than the requested pool size,
    it raises a descriptive ValueError rather than failing with silent backend crashes.

    Attributes:
        pool_size (int): Size of the temporal pooling window.
        pool_type (str): Type of pooling operation ('max' or 'average').
        pooling_layer: Underlying Keras pooling layer instance.
    """

    def __init__(self, pool_size: int, pool_type: str = "max", **kwargs):
        """
        Initializes the dimension-guarded 1D pooling layer.

        1. Input:
           - pool_size (int): Temporal pooling window length.
           - pool_type (str): Pooling aggregation type ('max' or 'average').
           - **kwargs: Standard Keras Layer keyword arguments (e.g., name, dtype).

        2. Processing:
           - Invokes superclass Layer initializer.
           - Normalizes pool_type string to lowercase.
           - Instantiates MaxPooling1D or AveragePooling1D based on pool_type.
           - Raises ValueError if pool_type is neither 'max' nor 'average'.

        3. Output:
           - Initialized ConditionalPoolingLayer1D layer instance.

        4. Subsequent Stage:
           - Invoked dynamically in ModelBuilder._build_1d_branch during 1D-CNN stream construction.
        """
        super().__init__(**kwargs)
        self.pool_size = pool_size
        self.pool_type = pool_type.lower()
        if self.pool_type == "max":
            self.pooling_layer = layers.MaxPooling1D(pool_size=self.pool_size)
        elif self.pool_type == "average":
            self.pooling_layer = layers.AveragePooling1D(pool_size=self.pool_size)
        else:
            raise ValueError(f"Unsupported pool_type: {pool_type}. Choose 'max' or 'average'.")

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Applies 1D pooling if temporal dimension is sufficient.

        1. Input:
           - inputs (tf.Tensor): Input feature tensor of shape (batch_size, time_steps, channels).

        2. Processing:
           - Inspects the temporal dimension size (input_shape[1]) using K.int_shape.
           - Verifies that integer division input_shape[1] // pool_size is strictly greater than 0.
           - Executes self.pooling_layer(inputs) if dimension guard passes.
           - Raises ValueError if the temporal dimension would collapse to zero or negative.

        3. Output:
           - tf.Tensor: Downsampled temporal feature tensor of shape (batch_size, time_steps // pool_size, channels).

        4. Subsequent Stage:
           - Fed into subsequent Conv1D blocks, GlobalAveragePooling1D, or Flatten in the 1D-CNN stream.
        """
        input_shape = K.int_shape(inputs)
        if input_shape[1] is not None and input_shape[1] // self.pool_size > 0:
            return self.pooling_layer(inputs)
        else:
            raise ValueError("Negative dimension on 1D pooling.")

    def get_config(self):
        """
        Serializes layer configuration for Keras model saving.

        1. Input:
           - None (accesses self.pool_size and self.pool_type attributes).

        2. Processing:
           - Retrieves base layer configuration dictionary from super().get_config().
           - Appends 'pool_size' and 'pool_type' key-value pairs.

        3. Output:
           - dict: Python dictionary containing serializable layer configuration parameters.

        4. Subsequent Stage:
           - Consumed by Keras model serialization (tf.keras.models.save_model) when exporting .keras models.
        """
        config = super().get_config()
        config.update({
            "pool_size": self.pool_size,
            "pool_type": self.pool_type,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """
        Reconstructs layer instance from configuration dictionary.

        1. Input:
           - config (dict): Serializable configuration dictionary containing layer hyperparameters.

        2. Processing:
           - Unpacks keyword configuration dictionary into class constructor cls(**config).

        3. Output:
           - ConditionalPoolingLayer1D: Reconstructed layer instance.

        4. Subsequent Stage:
           - Consumed by Keras model deserialization (tf.keras.models.load_model) when restoring saved checkpoints.
        """
        return cls(**config)


@tf.keras.utils.register_keras_serializable(package="CustomLayers")
class ConditionalPoolingLayer2D(layers.Layer):
    """
    Dimension-guarded 2D pooling layer for spectrogram feature maps.

    Verifies that both height (frequency bins) and width (time steps) remain
    strictly positive after pooling, safeguarding against negative spatial dimensions.

    Attributes:
        pool_size (Tuple[int, int]): Size of the 2D pooling window (height, width).
        pool_type (str): Type of pooling operation ('max' or 'average').
        pooling_layer: Underlying Keras 2D pooling layer instance.
    """

    def __init__(self, pool_size=(2, 2), pool_type: str = "max", **kwargs):
        """
        Initializes the dimension-guarded 2D pooling layer.

        1. Input:
           - pool_size (tuple of 2 ints): Spatial pooling window (height, width), default (2, 2).
           - pool_type (str): Pooling aggregation type ('max' or 'average').
           - **kwargs: Standard Keras Layer keyword arguments.

        2. Processing:
           - Invokes superclass Layer initializer.
           - Normalizes pool_type string to lowercase.
           - Instantiates MaxPooling2D or AveragePooling2D based on pool_type.
           - Raises ValueError if pool_type is neither 'max' nor 'average'.

        3. Output:
           - Initialized ConditionalPoolingLayer2D layer instance.

        4. Subsequent Stage:
           - Invoked dynamically in ModelBuilder._build_2d_branch during 2D-CNN spectrogram stream construction.
        """
        super().__init__(**kwargs)
        self.pool_size = pool_size
        self.pool_type = pool_type.lower()
        if self.pool_type == "max":
            self.pooling_layer = layers.MaxPooling2D(pool_size=self.pool_size)
        elif self.pool_type == "average":
            self.pooling_layer = layers.AveragePooling2D(pool_size=self.pool_size)
        else:
            raise ValueError(f"Unsupported pool_type: {pool_type}. Choose 'max' or 'average'.")

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Applies 2D pooling if both spatial dimensions are sufficient.

        1. Input:
           - inputs (tf.Tensor): Input feature tensor of shape (batch_size, freq_bins, time_steps, channels).

        2. Processing:
           - Inspects spatial dimensions height (input_shape[1]) and width (input_shape[2]) using K.int_shape.
           - Verifies both dimensions satisfy dimension // pool_size > 0.
           - Executes self.pooling_layer(inputs) if spatial dimensions are sufficient.
           - Raises ValueError if either spatial dimension would collapse to zero or negative.

        3. Output:
           - tf.Tensor: Downsampled 2D spatial feature tensor.

        4. Subsequent Stage:
           - Fed into subsequent Conv2D blocks, GlobalAveragePooling2D, or Flatten in the 2D spectrogram stream.
        """
        input_shape = K.int_shape(inputs)
        can_pool_h = input_shape[1] is None or (input_shape[1] // self.pool_size[0] > 0)
        can_pool_w = input_shape[2] is None or (input_shape[2] // self.pool_size[1] > 0)

        if can_pool_h and can_pool_w:
            return self.pooling_layer(inputs)
        else:
            raise ValueError("Negative dimension on 2D pooling.")

    def get_config(self):
        """
        Serializes layer configuration for Keras model saving.

        1. Input:
           - None (accesses self.pool_size and self.pool_type attributes).

        2. Processing:
           - Retrieves base layer configuration dictionary from super().get_config().
           - Appends 'pool_size' and 'pool_type' key-value pairs.

        3. Output:
           - dict: Python dictionary containing serializable layer configuration parameters.

        4. Subsequent Stage:
           - Consumed by Keras model serialization (tf.keras.models.save_model) when exporting .keras models.
        """
        config = super().get_config()
        config.update({
            "pool_size": self.pool_size,
            "pool_type": self.pool_type,
        })
        return config

    @classmethod
    def from_config(cls, config):
        """
        Reconstructs layer instance from configuration dictionary.

        1. Input:
           - config (dict): Serializable configuration dictionary containing layer hyperparameters.

        2. Processing:
           - Unpacks keyword configuration dictionary into class constructor cls(**config).

        3. Output:
           - ConditionalPoolingLayer2D: Reconstructed layer instance.

        4. Subsequent Stage:
           - Consumed by Keras model deserialization (tf.keras.models.load_model) when restoring saved checkpoints.
        """
        return cls(**config)



class ModelBuilder:
    """
    Dynamic neural architecture generator for multi-modal time-series sensor data.

    Constructs multi-branch neural network architectures combining:
    - 1D-CNN stream: Direct raw temporal pattern extraction across sensor channels.
    - 2D-CNN stream: Spectral representation learning over 2D STFT spectrograms.
    - LSTM stream: Recurrent sequential modeling capturing long-term dependencies.
    - Fused MLP Head: Feature concatenation layer followed by dense classification layers.

    All stream configurations, layer depths, filters, kernel sizes, activations,
    regularization penalties, and loss parameters are dynamically parameterized
    by the genetic algorithm chromosome.
    """

    def __init__(self, input_shape_1d, input_shape_2d, num_classes, config, logger):
        """
        Initializes the dynamic ModelBuilder neural architecture generator.

        1. Input:
           - input_shape_1d (tuple): Shape of raw time-series tensor (window_samples, features).
           - input_shape_2d (tuple): Shape of STFT spectrogram tensor (freq_bins, time_steps, features).
           - num_classes (int): Number of target activity classification categories.
           - config (SimpleNamespace): Global configuration namespace with search boundaries and hyperparameter mappings.
           - logger (logging.Logger): Active logging instance for recording architecture generation events.

        2. Processing:
           - Caches input dimensions, class count, active stream flags, and logger.
           - Defines canonical gene order lists for Conv, Post-Conv, LSTM, MLP, and Network parameter blocks.
           - Generates reverse lookup index maps (conv_gene_map, lstm_gene_map, mlp_gene_map, etc.).
           - Parses activation function map and padding scheme dictionary from configuration mappings.
           - Extracts block depth bounds (n_conv_blocks_1d, n_conv_blocks_2d, n_lstm_blocks, n_mlp_blocks).

        3. Output:
           - Initialized ModelBuilder generator instance.

        4. Subsequent Stage:
           - Stored in GeneticAlgorithm and called in _decode_chromosome to instantiate candidate neural network models.
        """
        self.input_shape_1d = input_shape_1d
        self.input_shape_2d = input_shape_2d
        self.num_classes = num_classes
        self.config = config
        self.logger = logger
        self.active_streams = config.ga.ACTIVE_STREAMS

        self.CONV_GENE_ORDER = ['is_active', 'filters', 'kernel_size', 'activation', 'padding', 'strides', 'use_bn', 'use_pool', 'pool_type']
        self.POST_CONV_GENE_ORDER = ['global_pooling', 'use_dropout', 'dropout_rate']
        self.LSTM_GENE_ORDER = ['is_active', 'units', 'activation', 'recurrent_dropout', 'use_bn', 'use_dropout', 'dropout_rate']
        self.MLP_GENE_ORDER = ['is_active', 'use_bn', 'use_dense', 'units', 'activation', 'use_dropout', 'dropout_rate']
        self.NETWORK_PARAMS_GENE_ORDER = ['l1_reg', 'learning_rate']

        self.conv_gene_map = {name: i for i, name in enumerate(self.CONV_GENE_ORDER)}
        self.post_conv_gene_map = {name: i for i, name in enumerate(self.POST_CONV_GENE_ORDER)}
        self.lstm_gene_map = {name: i for i, name in enumerate(self.LSTM_GENE_ORDER)}
        self.mlp_gene_map = {name: i for i, name in enumerate(self.MLP_GENE_ORDER)}
        self.network_params_map = {name: i for i, name in enumerate(self.NETWORK_PARAMS_GENE_ORDER)}

        self.genes_per_conv_block = len(self.CONV_GENE_ORDER)
        self.genes_per_lstm_block = len(self.LSTM_GENE_ORDER)
        self.genes_per_mlp_block = len(self.MLP_GENE_ORDER)

        self.activation_map = dict(enumerate(self.config.mappings.ACTIVATION_MAP))
        self.padding_map = self.config.mappings.PADDING_MAP

        self.n_conv_blocks_1d = self.config.network_structure.N_CONV_BLOCKS_1D
        self.n_conv_blocks_2d = self.config.network_structure.N_CONV_BLOCKS_2D
        self.n_lstm_blocks = self.config.network_structure.N_LSTM_BLOCKS
        self.n_mlp_blocks = self.config.network_structure.N_MLP_BLOCKS

    def build_model(
        self, hp1d: list, hp2d: list, hp_lstm: list, hp_mlp: list,
        loss_gene: int, gamma: float, class_weights: np.ndarray
    ) -> tf.keras.Model:
        """
        Dynamically constructs, compiles, and verifies a Keras model from chromosome genes.

        1. Input:
           - hp1d (list): Gene parameters for 1D convolutional blocks and post-conv pooling/dropout.
           - hp2d (list): Gene parameters for 2D convolutional blocks and post-conv pooling/dropout.
           - hp_lstm (list): Gene parameters for recurrent LSTM blocks.
           - hp_mlp (list): Gene parameters for dense MLP head layers, L1 regularization, and learning rate.
           - loss_gene (int): Loss function selection gene (0 = CrossEntropy, 1 = Focal Loss).
           - gamma (float): Focusing parameter for Focal Loss.
           - class_weights (np.ndarray): Cost-sensitive class weight multipliers.

        2. Processing:
           - Validates that at least one feature stream is enabled in config.ga.ACTIVE_STREAMS.
           - Instantiates Input layers according to active streams (input_1d for 1D-CNN/LSTM, input_2d for 2D-CNN).
           - Builds active feature branches via _build_1d_branch, _build_lstm_branch, and _build_2d_branch.
           - Merges active feature streams using Concatenate (or passes through if single stream).
           - Constructs classification MLP head via _build_mlp_head.
           - Extracts learning_rate and l1_reg from chromosome tail, compiling the model via _compile_model.
           - Validates execution and tensor dimensions via dummy forward pass in _check_model_compiles.

        3. Output:
           - tf.keras.Model: Compiled and dry-run validated Keras Model.

        4. Subsequent Stage:
           - Passed to ModelTrainer.train_and_evaluate for training and fitness calculation, or to retrain_and_evaluate_best_model.
        """

        inputs = []
        feature_streams = []

        if not any(vars(self.active_streams).values()):
            raise ValueError("Model building error: At least one model stream must be active.")


        if self.active_streams.cnn_1d or self.active_streams.lstm:
            input_1d = layers.Input(shape=self.input_shape_1d, name="input_1d")
            inputs.append(input_1d)
            if self.active_streams.cnn_1d:
                cnn1d_features = self._build_1d_branch(input_1d, hp1d)
                feature_streams.append(cnn1d_features)
            if self.active_streams.lstm:
                lstm_features = self._build_lstm_branch(input_1d, hp_lstm)
                feature_streams.append(lstm_features)


        if self.active_streams.cnn_2d:
            input_2d = layers.Input(shape=self.input_shape_2d, name="input_2d")
            inputs.append(input_2d)
            cnn2d_features = self._build_2d_branch(input_2d, hp2d)
            feature_streams.append(cnn2d_features)


        if not feature_streams:
             raise ValueError("Model building error: No feature streams were built. Check active_streams config.")
        elif len(feature_streams) > 1:
            merged = layers.Concatenate(name="concatenated_features")(feature_streams)
        else:
            merged = feature_streams[0]

        output = self._build_mlp_head(merged, hp_mlp)
        model = models.Model(inputs=inputs, outputs=output, name="DynamicStreamIMUModel")


        num_network_params = len(self.NETWORK_PARAMS_GENE_ORDER)
        idx_network_params = len(hp_mlp) - num_network_params
        # learning_rate = hp_mlp[idx_network_params + self.network_params_map['learning_rate']]
        # l1_reg = hp_mlp[idx_network_params + self.network_params_map['l1_reg']]

        # Explicitly cast to float
        learning_rate = float(hp_mlp[idx_network_params + self.network_params_map['learning_rate']])
        l1_reg = float(hp_mlp[idx_network_params + self.network_params_map['l1_reg']])


        self._compile_model(model, loss_gene, gamma, class_weights, learning_rate, l1_reg)

        self._check_model_compiles(model)
        self.logger.info("Model built and compiled successfully.")
        return model



    def _compile_model(self, model, loss_gene, gamma_value, class_weights_values, learning_rate, l1_reg):
        """
        Configures optimizer, loss objective, and evaluation metrics for a model.

        1. Input:
           - model (tf.keras.Model): Uncompiled Keras computational graph.
           - loss_gene (int): Loss function selector (0 = CategoricalCrossentropy, 1 = CategoricalFocalCrossentropy).
           - gamma_value (float): Focusing parameter for focal cross-entropy.
           - class_weights_values (np.ndarray): Cost-sensitive alpha weight vector.
           - learning_rate (float): Adam optimizer step size.
           - l1_reg (float): Regularization factor for model weights.

        2. Processing:
           - Selects CategoricalCrossentropy if loss_gene == 0, else CategoricalFocalCrossentropy.
           - Instantiates Adam optimizer with specified learning_rate.
           - Compiles model tracking Categorical Accuracy and Macro-averaged F1 Score.

        3. Output:
           - None (in-place compilation of model instance).

        4. Subsequent Stage:
           - Prepares model state for model.fit() during candidate evaluation or final retraining.
        """
        if loss_gene == 0:
            loss_fn = keras.losses.CategoricalCrossentropy()
        else:
            loss_fn = keras.losses.CategoricalFocalCrossentropy(gamma=gamma_value, alpha=class_weights_values)

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss=loss_fn,
            metrics=["accuracy", tf.keras.metrics.F1Score(name="f1_score_macro", average="macro")]
        )

    def _check_model_compiles(self, model):
        """
        Executes a dry-run inference pass with synthetic tensors to verify dimensional integrity.

        1. Input:
           - model (tf.keras.Model): Compiled candidate neural network model.

        2. Processing:
           - Inspects model.input_shape (handling single input or multiple stream inputs).
           - Generates batch size 1 random uniform tensors matching the required input shapes.
           - Runs forward pass model.predict(dummy_inputs, verbose=0).
           - Logs debug success message or raises underlying exception upon dimensional collapse.

        3. Output:
           - None.

        4. Subsequent Stage:
           - Prevents training failures on invalid architectures during Genetic Algorithm population evaluation.
        """
        try:
            if isinstance(model.input_shape, list):
                dummy_inputs = [tf.random.uniform((1, *shape[1:]), dtype=tf.float32) for shape in model.input_shape]
            else:

                dummy_inputs = tf.random.uniform((1, *model.input_shape[1:]), dtype=tf.float32)
            _ = model.predict(dummy_inputs, verbose=0)
            self.logger.debug("Model shape check passed with dummy data.")
        except Exception as e:
            self.logger.debug(f"Model shape check FAILED! {e}", exc_info=True)
            raise


    def _build_1d_branch(self, inputs, chromosome_1d):
        """
        Constructs the 1D temporal convolutional feature extraction branch.

        1. Input:
           - inputs (tf.keras.Input): Temporal input tensor of shape (batch, window_samples, features).
           - chromosome_1d (list): Gene parameters encoding Conv1D blocks, pooling, and post-conv layers.

        2. Processing:
           - Applies initial BatchNormalization across raw sensor features.
           - Iterates across n_conv_blocks_1d, parsing is_active, filters, kernel_size, activation, padding, strides, use_bn, use_pool, and pool_type.
           - Dynamically inserts Conv1D, BatchNormalization, and ConditionalPoolingLayer1D for active blocks.
           - Applies post-convolutional GlobalAveragePooling1D or Flatten.
           - Applies optional Dropout regularization.

        3. Output:
           - tf.Tensor: Flattened or pooled 1D latent representation tensor.

        4. Subsequent Stage:
           - Appended to feature_streams list in build_model to be concatenated with other streams.
        """
        x = layers.BatchNormalization()(inputs)
        for block_idx in range(self.n_conv_blocks_1d):
            base_offset = block_idx * self.genes_per_conv_block
            if chromosome_1d[base_offset + self.conv_gene_map['is_active']]:
                try:

                    filters = int(chromosome_1d[base_offset + self.conv_gene_map['filters']])
                    kernel_size = int(chromosome_1d[base_offset + self.conv_gene_map['kernel_size']])
                    activation_idx = int(chromosome_1d[base_offset + self.conv_gene_map['activation']])
                    padding_idx = int(chromosome_1d[base_offset + self.conv_gene_map['padding']])
                    strides = int(chromosome_1d[base_offset + self.conv_gene_map['strides']])
                    use_bn = chromosome_1d[base_offset + self.conv_gene_map['use_bn']]
                    use_pool = chromosome_1d[base_offset + self.conv_gene_map['use_pool']]
                    pool_type_gene = chromosome_1d[base_offset + self.conv_gene_map['pool_type']]


                    activation = self.activation_map[activation_idx]

                    padding_keras = self.padding_map[padding_idx]
                    x = layers.Conv1D(filters=filters, kernel_size=kernel_size,
                                       activation=activation, padding=padding_keras,
                                       strides=strides)(x)
                    if use_bn:
                        x = layers.BatchNormalization()(x)
                    if use_pool:
                        pool_type = "max" if pool_type_gene == 0 else "average"
                        if K.int_shape(x)[1] is None or K.int_shape(x)[1] >= 2:
                            x = ConditionalPoolingLayer1D(pool_size=2, pool_type=pool_type)(x)
                        else:
                            self.logger.debug(f"Skipping 1D pooling in block {block_idx}")
                except Exception as e:
                    self.logger.debug(f"Error in 1D block {block_idx}: {e}")
                    raise

        idx_after_conv = self.n_conv_blocks_1d * self.genes_per_conv_block
        if chromosome_1d[idx_after_conv + self.post_conv_gene_map['global_pooling']]: x = layers.GlobalAveragePooling1D()(x)
        else: x = layers.Flatten()(x)
        if chromosome_1d[idx_after_conv + self.post_conv_gene_map['use_dropout']]:
            dropout_rate = chromosome_1d[idx_after_conv + self.post_conv_gene_map['dropout_rate']]
            x = layers.Dropout(dropout_rate)(x)
        if len(x.shape) > 2:
            x = layers.Flatten()(x)
        return x

    def _build_2d_branch(self, inputs, chromosome_2d):
        """
        Constructs the 2D spatial-spectral convolutional feature extraction branch for STFT spectrograms.

        1. Input:
           - inputs (tf.keras.Input): Spectrogram tensor of shape (batch, freq_bins, time_steps, features).
           - chromosome_2d (list): Gene parameters encoding Conv2D blocks, pooling, and post-conv layers.

        2. Processing:
           - Applies initial BatchNormalization across the time-frequency spectrogram maps.
           - Iterates across n_conv_blocks_2d, checking is_active gene.
           - For active blocks, constructs Conv2D (with configured filters, square kernel_size, activation, padding, strides).
           - Applies optional BatchNormalization and guarded ConditionalPoolingLayer2D (pool_size=(2,2)).
           - Applies post-convolutional GlobalAveragePooling2D or Flatten.
           - Applies optional Dropout regularization.

        3. Output:
           - tf.Tensor: Flattened or pooled 2D spatial latent representation tensor.

        4. Subsequent Stage:
           - Appended to feature_streams in build_model to be concatenated with other modality streams.
        """
        x = layers.BatchNormalization()(inputs)
        for block_idx in range(self.n_conv_blocks_2d):
            base_offset = block_idx * self.genes_per_conv_block
            if chromosome_2d[base_offset + self.conv_gene_map['is_active']]:
                try:

                    filters = int(chromosome_2d[base_offset + self.conv_gene_map['filters']])
                    kernel_size_val = int(chromosome_2d[base_offset + self.conv_gene_map['kernel_size']])
                    activation_idx = int(chromosome_2d[base_offset + self.conv_gene_map['activation']])
                    padding_idx = int(chromosome_2d[base_offset + self.conv_gene_map['padding']])
                    strides_val = int(chromosome_2d[base_offset + self.conv_gene_map['strides']])
                    use_bn = chromosome_2d[base_offset + self.conv_gene_map['use_bn']]
                    use_pool = chromosome_2d[base_offset + self.conv_gene_map['use_pool']]
                    pool_type_gene = chromosome_2d[base_offset + self.conv_gene_map['pool_type']]


                    activation = self.activation_map[(activation_idx)]

                    padding_keras = self.padding_map[padding_idx]

                    x = layers.Conv2D(filters=filters,
                                       kernel_size=(kernel_size_val, kernel_size_val),
                                       activation=activation,
                                       padding=padding_keras,
                                       strides=(strides_val, strides_val))(x)
                    if use_bn:
                        x = layers.BatchNormalization()(x)
                    if use_pool:
                        pool_type = "max" if pool_type_gene == 0 else "average"
                        shape = K.int_shape(x)
                        if (shape[1] or 0) >= 2 and (shape[2] or 0) >= 2:
                            x = ConditionalPoolingLayer2D(pool_size=(2,2), pool_type=pool_type)(x)
                        else:
                            self.logger.debug(f"Skipping 2D pooling in block {block_idx}")
                except Exception as e:
                    self.logger.debug(f"Error in 2D block {block_idx}: {e}")
                    raise

        idx_after_conv = self.n_conv_blocks_2d * self.genes_per_conv_block
        if chromosome_2d[idx_after_conv + self.post_conv_gene_map['global_pooling']]: x = layers.GlobalAveragePooling2D()(x)
        else: x = layers.Flatten()(x)
        if chromosome_2d[idx_after_conv + self.post_conv_gene_map['use_dropout']]:
            dropout_rate = chromosome_2d[idx_after_conv + self.post_conv_gene_map['dropout_rate']]
            x = layers.Dropout(dropout_rate)(x)
        if len(x.shape) > 2:
            x = layers.Flatten()(x)
        return x

    def _build_lstm_branch(self, inputs, chromosome_lstm):
        """
        Constructs the recurrent LSTM sequence modeling branch.

        1. Input:
           - inputs (tf.keras.Input): Temporal sensor input tensor of shape (batch, window_samples, features).
           - chromosome_lstm (list): Gene parameters encoding recurrent LSTM blocks.

        2. Processing:
           - Applies initial BatchNormalization across incoming temporal sensor features.
           - Scans backward to identify last_active_block_idx among n_lstm_blocks.
           - Sequentially configures active LSTM blocks with return_sequences=True for intermediate layers and return_sequences=False for the terminal active block.
           - Inserts LSTM layers with configured units, activation, recurrent_dropout, optional BatchNorm, and optional Dropout.
           - Flattens tensor if spatial/temporal rank > 2 remains.

        3. Output:
           - tf.Tensor: Latent sequential feature representation tensor.

        4. Subsequent Stage:
           - Appended to feature_streams in build_model to be concatenated with other modality streams.
        """
        x = layers.BatchNormalization()(inputs)
        last_active_block_idx = -1
        for block_idx in range(self.n_lstm_blocks - 1, -1, -1):
            base_offset = block_idx * self.genes_per_lstm_block
            if chromosome_lstm[base_offset + self.lstm_gene_map['is_active']]:
                last_active_block_idx = block_idx
                break
        for block_idx in range(self.n_lstm_blocks):
            base_offset = block_idx * self.genes_per_lstm_block
            if chromosome_lstm[base_offset + self.lstm_gene_map['is_active']]:
                try:
                    units = int(chromosome_lstm[base_offset + self.lstm_gene_map['units']])
                    activation_idx = int(chromosome_lstm[base_offset + self.lstm_gene_map['activation']])
                    activation = self.activation_map[(activation_idx)]
                    recurrent_dropout = chromosome_lstm[base_offset + self.lstm_gene_map['recurrent_dropout']]
                    use_bn = chromosome_lstm[base_offset + self.lstm_gene_map['use_bn']]
                    use_dropout = chromosome_lstm[base_offset + self.lstm_gene_map['use_dropout']]
                    dropout_rate = chromosome_lstm[base_offset + self.lstm_gene_map['dropout_rate']]
                    return_sequences = (block_idx < last_active_block_idx)
                    x = layers.LSTM(units=units, activation=activation,
                                    recurrent_dropout=recurrent_dropout,
                                    return_sequences=return_sequences)(x)
                    if use_bn:
                        x = layers.BatchNormalization()(x)
                    if use_dropout:
                        x = layers.Dropout(dropout_rate)(x)
                except Exception as e:
                    self.logger.debug(f"Error in LSTM block {block_idx}: {e}")
                    raise
        if len(x.shape) > 2:
            x = layers.Flatten()(x)
        return x

    def _build_mlp_head(self, inputs, chromosome):
        """
        Constructs the classification MLP head with dense layers, regularization, and softmax output.

        1. Input:
           - inputs (tf.Tensor): Concatenated or single latent feature representation tensor from active streams.
           - chromosome (list): Chromosome tail encoding dense MLP blocks, L1 regularization, and learning rate.

        2. Processing:
           - Locates starting index of MLP block genes in chromosome (idx_mlp_start).
           - Iterates across n_mlp_blocks, checking is_active gene.
           - For active blocks, instantiates optional BatchNorm, Dense layer (units, activation), and optional Dropout.
           - Extracts l1_reg parameter from chromosome network parameter slice.
           - Appends terminal Dense classification layer with num_classes units, softmax activation, and L1 kernel regularization.

        3. Output:
           - tf.Tensor: Final classification probability distributions of shape (batch, num_classes).

        4. Subsequent Stage:
           - Connected as the output node of DynamicStreamIMUModel in build_model.
        """
        x = inputs

        num_network_params = len(self.NETWORK_PARAMS_GENE_ORDER)
        idx_mlp_start = len(chromosome) - (self.n_mlp_blocks * self.genes_per_mlp_block) - num_network_params

        for block_idx in range(self.n_mlp_blocks):
            base_offset = idx_mlp_start + block_idx * self.genes_per_mlp_block
            if chromosome[base_offset + self.mlp_gene_map['is_active']]:
                try:
                    use_bn = chromosome[base_offset + self.mlp_gene_map['use_bn']]
                    use_dense = chromosome[base_offset + self.mlp_gene_map['use_dense']]
                    units = int(chromosome[base_offset + self.mlp_gene_map['units']])
                    activation_idx = int(chromosome[base_offset + self.mlp_gene_map['activation']])
                    use_dropout = chromosome[base_offset + self.mlp_gene_map['use_dropout']]
                    dropout_rate = chromosome[base_offset + self.mlp_gene_map['dropout_rate']]


                    if use_bn: x = layers.BatchNormalization()(x)
                    if use_dense:
                        activation = self.activation_map[(activation_idx)]
                        x = layers.Dense(units=units, activation=activation)(x)
                    if use_dropout: x = layers.Dropout(dropout_rate)(x)
                except Exception as e:
                    self.logger.debug(f"Error in MLP block {block_idx}: {e}")
                    raise

        idx_network_params = len(chromosome) - num_network_params
        l1_reg = float(chromosome[idx_network_params + self.network_params_map['l1_reg']])

        output = layers.Dense(self.num_classes, activation="softmax",
                              kernel_regularizer=keras.regularizers.l1(l1_reg))(x)
        return output


