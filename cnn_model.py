"""
CNN Model for 2048 AI
Simple sequential CNN architecture with customizable layers and parameters.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import List, Tuple, Optional
from config import MODEL_CONFIG, get_model_input_shape


class CNN2048:
    """
    Simple CNN model for 2048 game with 4 outputs (up, down, left, right).

    TODO: Experiment with different architectures (ResNet, DenseNet)
    TODO: Add batch normalization layers
    TODO: Try residual connections
    TODO: Implement attention mechanisms
    TODO: Add dropout for better generalization
    """

    def __init__(self, input_shape: Tuple[int, int, int] = None, config: dict = None):
        """
        Initialize the CNN model.

        Args:
            input_shape: Input shape (height, width, channels)
            config: Model configuration dictionary
        """
        self.config = config or MODEL_CONFIG.copy()
        self.input_shape = input_shape or get_model_input_shape()
        self.model = None
        self.is_compiled = False

        self._build_model()

    def _build_model(self):
        """Build the sequential CNN model."""
        model = keras.Sequential()

        # Input layer
        model.add(keras.layers.InputLayer(shape=self.input_shape))

        # Convolutional layers
        for layer_config in self.config['conv_layers']:
            model.add(keras.layers.Conv2D(
                filters=layer_config['filters'],
                kernel_size=layer_config['kernel_size'],
                activation=layer_config['activation'],
                padding='same'
            ))

            # TODO: Add batch normalization here
            # model.add(keras.layers.BatchNormalization())

        # Flatten layer
        model.add(keras.layers.Flatten())

        # Dense layers
        for units in self.config['dense_layers']:
            model.add(keras.layers.Dense(units, activation='relu'))

            # Add dropout for regularization
            if 'dropout_rate' in self.config and self.config['dropout_rate'] > 0:
                model.add(keras.layers.Dropout(self.config['dropout_rate']))

        # Output layer (4 actions: up, down, left, right)
        model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

        self.model = model
        self._compile_model()

        # --- Performance Optimization ---
        # Create a tf.function for the prediction path. This compiles the
        # model's forward pass into a static graph, dramatically speeding up
        # inference compared to the standard model.predict() call, especially
        # when called frequently for single predictions as in the game simulation.
        self._predict_function = tf.function(
            self.model,
            input_signature=[tf.TensorSpec(shape=(1, *self.input_shape), dtype=tf.float32)]
        )

    def _compile_model(self):
        """Compile the model with appropriate optimizer and loss."""
        # Note: For GA training, we won't use traditional compilation
        # This is here for potential future gradient-based fine-tuning
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        self.is_compiled = True

    def predict(self, state: np.ndarray) -> np.ndarray:
        """
        Predict action probabilities for a given state using a compiled tf.function.

        Args:
            state: Game state (n×n×c)

        Returns:
            Action probabilities (4,) - [up, down, left, right]
        """
        # Ensure state has the correct shape (add batch dimension if needed)
        if len(state.shape) != 4: # (batch, height, width, channels)
            state = state.reshape(1, *self.input_shape)

        # Convert to tensor and use the optimized tf.function
        state_tensor = tf.convert_to_tensor(state, dtype=tf.float32)
        predictions = self._predict_function(state_tensor)

        # Return the numpy array for the first (and only) prediction in the batch
        return predictions.numpy()[0]

    @tf.function(reduce_retracing=True)
    def choose_action(self, state_tensor: tf.Tensor, valid_moves_tensor: tf.Tensor) -> tf.Tensor:
        """
        Chooses an action based on model prediction and valid moves.
        This method is compiled into a TensorFlow graph for performance.

        Args:
            state_tensor: The game state as a TensorFlow tensor.
            valid_moves_tensor: A boolean tensor indicating valid moves.

        Returns:
            The chosen action as a TensorFlow tensor.
        """
        # Get raw model predictions
        action_probs = self.model(state_tensor)[0]  # Get the first prediction in the batch

        # Create a mask for valid moves
        valid_moves_mask = tf.cast(valid_moves_tensor, dtype=tf.float32)

        # Apply the mask to filter out invalid move probabilities
        masked_probs = action_probs * valid_moves_mask

        # Check if the sum of masked probabilities is zero
        if tf.reduce_sum(masked_probs) == 0:
            # If all valid moves have zero probability, assign uniform probability
            # This prevents division by zero and ensures a valid move is chosen
            num_valid_moves = tf.reduce_sum(tf.cast(valid_moves_tensor, dtype=tf.float32))
            uniform_prob = 1.0 / (num_valid_moves + 1e-9)
            # Create a tensor with uniform probabilities for valid moves
            final_probs = tf.ones_like(masked_probs) * valid_moves_mask * uniform_prob
        else:
            # Renormalize the probabilities of valid moves so they sum to 1
            final_probs = masked_probs / (tf.reduce_sum(masked_probs) + 1e-9)

        # Sample an action from the final probability distribution
        # tf.random.categorical expects logits, so we pass the probabilities directly
        # It returns a 2D tensor of shape [batch_size, num_samples], so we take [0, 0]
        chosen_action = tf.random.categorical(tf.math.log([final_probs + 1e-9]), 1)[0, 0]

        return chosen_action

    @tf.function(reduce_retracing=True)
    def choose_action_batch(self, state_tensors: tf.Tensor, valid_moves_tensors: tf.Tensor) -> tf.Tensor:
        """
        Chooses an action for a batch of states based on model prediction and valid moves.
        This method is compiled into a TensorFlow graph for performance.

        Args:
            state_tensors: A batch of game states as a TensorFlow tensor.
            valid_moves_tensors: A boolean tensor for the batch of valid moves.

        Returns:
            A tensor of chosen actions for the batch.
        """
        # Get raw model predictions for the entire batch
        action_probs_batch = self.model(state_tensors)

        # Create a mask for valid moves
        valid_moves_mask_batch = tf.cast(valid_moves_tensors, dtype=tf.float32)

        # Apply the mask to filter out invalid move probabilities
        masked_probs_batch = action_probs_batch * valid_moves_mask_batch

        # Renormalize the probabilities of valid moves so they sum to 1 for each item in the batch
        # Add a small epsilon to avoid division by zero
        sum_masked_probs = tf.reduce_sum(masked_probs_batch, axis=1, keepdims=True)
        final_probs_batch = masked_probs_batch / (sum_masked_probs + 1e-9)
        
        # For rows where the sum was zero (no valid moves had any probability), we should handle it.
        # A simple way is to fall back to uniform probability over valid moves.
        is_sum_zero = tf.reduce_sum(masked_probs_batch, axis=1) == 0
        num_valid_moves = tf.reduce_sum(tf.cast(valid_moves_tensors, dtype=tf.float32), axis=1)
        uniform_prob = 1.0 / (num_valid_moves + 1e-9)
        uniform_probs_batch = tf.ones_like(masked_probs_batch) * valid_moves_mask_batch * tf.expand_dims(uniform_prob, axis=1)
        
        final_probs_batch = tf.where(tf.expand_dims(is_sum_zero, axis=1), uniform_probs_batch, final_probs_batch)

        # Sample an action for each item in the batch from the final probability distribution
        chosen_actions = tf.random.categorical(tf.math.log(final_probs_batch + 1e-9), 1)[:, 0]

        return chosen_actions

    def get_weights(self) -> List[np.ndarray]:
        """
        Get model weights for GA operations.

        Returns:
            List of weight arrays from trainable layers only
        """
        trainable_weights = []
        for layer in self.model.layers:
            if hasattr(layer, 'get_weights') and layer.get_weights():
                trainable_weights.append(layer.get_weights())
        return trainable_weights

    def set_weights(self, weights: List[np.ndarray]):
        """
        Set model weights from GA operations.

        Args:
            weights: List of weight arrays from trainable layers only
        """
        weight_idx = 0
        for layer in self.model.layers:
            if hasattr(layer, 'set_weights') and layer.get_weights():
                if weight_idx < len(weights):
                    layer.set_weights(weights[weight_idx])
                    weight_idx += 1

    def mutate_weights(self, mutation_rate: float, mutation_strength: float):
        """
        Mutate model weights for genetic algorithm.

        Args:
            mutation_rate: Probability of mutating each weight
            mutation_strength: Strength of mutations
        """
        weights = self.get_weights()

        for layer_weights in weights:
            for weight_array in layer_weights:
                # Create mutation mask
                mutation_mask = np.random.random(weight_array.shape) < mutation_rate

                # Apply mutations
                mutations = np.random.normal(0, mutation_strength, weight_array.shape)
                weight_array[mutation_mask] += mutations[mutation_mask]

        self.set_weights(weights)

    def crossover_weights(self, other_model: 'CNN2048', crossover_rate: float = 0.5):
        """
        Perform crossover with another model.

        Args:
            other_model: Another CNN2048 model
            crossover_rate: Probability of taking weights from other model
        """
        weights1 = self.get_weights()
        weights2 = other_model.get_weights()

        new_weights = []
        for layer1, layer2 in zip(weights1, weights2):
            new_layer = []
            for w1, w2 in zip(layer1, layer2):
                # Create crossover mask
                crossover_mask = np.random.random(w1.shape) < crossover_rate

                # Combine weights
                new_w = w1.copy()
                new_w[crossover_mask] = w2[crossover_mask]
                new_layer.append(new_w)
            new_weights.append(new_layer)

        self.set_weights(new_weights)

    def get_model_info(self) -> dict:
        """Get model architecture information."""
        return {
            'input_shape': self.input_shape,
            'total_params': self.model.count_params(),
            'layers': len(self.model.layers),
            'conv_layers': len(self.config['conv_layers']),
            'dense_layers': len(self.config['dense_layers'])
        }

    def save_model(self, filepath: str):
        """Save model to file."""
        self.model.save(filepath)

    def load_model(self, filepath: str):
        """Load model from file."""
        self.model = keras.models.load_model(filepath)
        self.input_shape = self.model.input_shape[1:]  # Remove batch dimension

    def clone(self) -> 'CNN2048':
        """
        Create a copy of this model with same architecture.

        Returns:
            New CNN2048 instance with copied weights
        """
        new_model = CNN2048(self.input_shape, self.config)
        new_model.set_weights(self.get_weights())
        return new_model

    def evaluate_state(self, state: np.ndarray, valid_actions: List[int] = None) -> int:
        """
        Evaluate state and return best action.

        Args:
            state: Game state
            valid_actions: List of valid actions (if None, all actions considered)

        Returns:
            Best action index
        """
        predictions = self.predict(state)

        if valid_actions is not None:
            # Filter predictions to only valid actions
            valid_predictions = [predictions[i] for i in valid_actions]
            best_valid_idx = np.argmax(valid_predictions)
            return valid_actions[best_valid_idx]
        else:
            return np.argmax(predictions)


def create_model_variants() -> dict:
    """
    Create different model architecture variants for experimentation.

    TODO: Add more architecture variants
    TODO: Implement automatic architecture search
    """
    variants = {}

    # Original simple model
    variants['simple'] = {
        'conv_layers': [
            {'filters': 32, 'kernel_size': (2, 2), 'activation': 'relu'},
            {'filters': 64, 'kernel_size': (2, 2), 'activation': 'relu'},
        ],
        'dense_layers': [128, 64],
        'dropout_rate': 0.2
    }

    # Deeper model
    variants['deep'] = {
        'conv_layers': [
            {'filters': 32, 'kernel_size': (3, 3), 'activation': 'relu'},
            {'filters': 64, 'kernel_size': (3, 3), 'activation': 'relu'},
            {'filters': 128, 'kernel_size': (2, 2), 'activation': 'relu'},
        ],
        'dense_layers': [256, 128, 64],
        'dropout_rate': 0.3
    }

    # Wider model
    variants['wide'] = {
        'conv_layers': [
            {'filters': 64, 'kernel_size': (2, 2), 'activation': 'relu'},
            {'filters': 128, 'kernel_size': (2, 2), 'activation': 'relu'},
        ],
        'dense_layers': [256, 128],
        'dropout_rate': 0.1
    }

    return variants


def test_model():
    """Test function to verify model functionality."""
    from config import get_model_input_shape

    input_shape = get_model_input_shape()
    model = CNN2048(input_shape)

    print("Model created successfully!")
    print(f"Input shape: {input_shape}")
    print(f"Model info: {model.get_model_info()}")

    # Test prediction
    dummy_state = np.random.random(input_shape)
    predictions = model.predict(dummy_state)
    print(f"Predictions: {predictions}")
    print(f"Action probabilities sum: {np.sum(predictions):.4f}")

    # Test mutation
    original_weights = model.get_weights()
    model.mutate_weights(0.1, 0.1)
    mutated_weights = model.get_weights()

    # Check if weights changed
    weights_changed = False
    for orig, mut in zip(original_weights, mutated_weights):
        for o, m in zip(orig, mut):
            if not np.array_equal(o, m):
                weights_changed = True
                break

    print(f"Weights mutated: {weights_changed}")

    # Test cloning
    cloned_model = model.clone()
    print(f"Model cloned successfully: {cloned_model.get_model_info()}")


if __name__ == "__main__":
    test_model()
