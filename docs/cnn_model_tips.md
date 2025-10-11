# CNN Model Implementation Tips

## Overview
The `cnn_model.py` file contains the neural network architecture for the 2048 AI. This guide provides detailed explanations and implementation hints for all TODO items.

## TODO: Experiment with different architectures (ResNet, DenseNet)

### What it means:
Try more advanced CNN architectures beyond simple sequential models to improve AI performance.

### Why it's important:
- Advanced architectures often perform better on complex tasks
- Skip connections help with gradient flow and deeper networks
- Different architectures suit different types of problems

### How to implement:

#### Method 1: Residual Network (ResNet) Architecture
```python
import tensorflow as tf
from tensorflow import keras

class ResidualBlock(keras.layers.Layer):
    """Residual block with skip connections."""

    def __init__(self, filters, kernel_size=(3, 3), stride=1, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.stride = stride

        # Main path
        self.conv1 = keras.layers.Conv2D(
            filters, kernel_size, strides=stride,
            padding='same', activation='relu'
        )
        self.conv2 = keras.layers.Conv2D(
            filters, kernel_size, strides=1,
            padding='same'
        )
        self.bn1 = keras.layers.BatchNormalization()
        self.bn2 = keras.layers.BatchNormalization()

        # Skip connection
        if stride != 1:
            self.skip_conv = keras.layers.Conv2D(
                filters, (1, 1), strides=stride, padding='same'
            )
        else:
            self.skip_conv = None

    def call(self, inputs, training=None):
        # Main path
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = tf.nn.relu(x)

        x = self.conv2(x)
        x = self.bn2(x, training=training)

        # Skip connection
        if self.skip_conv is not None:
            skip = self.skip_conv(inputs)
        else:
            skip = inputs

        # Add skip connection
        x = keras.layers.Add()([x, skip])
        x = tf.nn.relu(x)

        return x

class ResNet2048(CNN2048):
    """ResNet-based CNN for 2048 game."""

    def _build_resnet_model(self):
        """Build ResNet-style model."""
        model = keras.Sequential()

        # Input layer
        model.add(keras.layers.InputLayer(input_shape=self.input_shape))

        # Initial convolution
        model.add(keras.layers.Conv2D(
            64, (7, 7), strides=2, padding='same', activation='relu'
        ))
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.MaxPooling2D((3, 3), strides=2, padding='same'))

        # Residual blocks
        # Block 1
        for _ in range(2):
            model.add(ResidualBlock(64, stride=1))

        # Block 2
        model.add(ResidualBlock(128, stride=2))
        for _ in range(1):
            model.add(ResidualBlock(128, stride=1))

        # Block 3
        model.add(ResidualBlock(256, stride=2))
        for _ in range(1):
            model.add(ResidualBlock(256, stride=1))

        # Global average pooling instead of flatten
        model.add(keras.layers.GlobalAveragePooling2D())

        # Dense layers
        model.add(keras.layers.Dense(512, activation='relu'))
        model.add(keras.layers.Dropout(0.5))
        model.add(keras.layers.Dense(256, activation='relu'))
        model.add(keras.layers.Dropout(0.3))

        # Output layer
        model.add(keras.layers.Dense(4, activation='softmax'))

        return model
```

#### Method 2: DenseNet Architecture
```python
class DenseBlock(keras.layers.Layer):
    """Dense block with feature reuse."""

    def __init__(self, num_layers, growth_rate, **kwargs):
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.growth_rate = growth_rate

        self.layers = []
        for i in range(num_layers):
            self.layers.append([
                keras.layers.BatchNormalization(),
                keras.layers.ReLU(),
                keras.layers.Conv2D(
                    4 * growth_rate, (1, 1), padding='same'
                ),
                keras.layers.BatchNormalization(),
                keras.layers.ReLU(),
                keras.layers.Conv2D(
                    growth_rate, (3, 3), padding='same'
                )
            ])

    def call(self, inputs, training=None):
        x = inputs
        for layers in self.layers:
            # Concatenate with previous features
            if x != inputs:
                x = keras.layers.Concatenate()([x, inputs])

            # Apply layers
            for layer in layers:
                if isinstance(layer, (keras.layers.BatchNormalization,)):
                    x = layer(x, training=training)
                else:
                    x = layer(x)

        return x

class TransitionLayer(keras.layers.Layer):
    """Transition layer between dense blocks."""

    def __init__(self, compression_factor=0.5, **kwargs):
        super().__init__(**kwargs)
        self.compression_factor = compression_factor

        self.bn = keras.layers.BatchNormalization()
        self.relu = keras.layers.ReLU()
        self.conv = keras.layers.Conv2D(
            int(inputs.shape[-1] * compression_factor), (1, 1), padding='same'
        )
        self.pool = keras.layers.AveragePooling2D((2, 2), strides=2)

    def call(self, inputs, training=None):
        x = self.bn(inputs, training=training)
        x = self.relu(x)
        x = self.conv(x)
        x = self.pool(x)
        return x

class DenseNet2048(CNN2048):
    """DenseNet-based CNN for 2048 game."""

    def _build_densenet_model(self):
        """Build DenseNet-style model."""
        inputs = keras.layers.Input(shape=self.input_shape)

        # Initial convolution
        x = keras.layers.Conv2D(64, (7, 7), strides=2, padding='same')(inputs)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)
        x = keras.layers.MaxPooling2D((3, 3), strides=2, padding='same')(x)

        # Dense blocks
        growth_rate = 32
        num_blocks = 3
        layers_per_block = [6, 12, 24]  # DenseNet-121 style

        for i in range(num_blocks):
            # Dense block
            x = DenseBlock(layers_per_block[i], growth_rate)(x)

            # Transition layer (except last block)
            if i < num_blocks - 1:
                x = TransitionLayer()(x)

        # Global average pooling
        x = keras.layers.GlobalAveragePooling2D()(x)

        # Dense layers
        x = keras.layers.Dense(512, activation='relu')(x)
        x = keras.layers.Dropout(0.5)(x)
        x = keras.layers.Dense(256, activation='relu')(x)
        x = keras.layers.Dropout(0.3)(x)

        # Output
        outputs = keras.layers.Dense(4, activation='softmax')(x)

        return keras.Model(inputs, outputs)
```

#### Method 3: Architecture Factory Pattern
```python
class ArchitectureFactory:
    """Factory for creating different CNN architectures."""

    @staticmethod
    def create_model(architecture_type: str, input_shape: tuple, config: dict):
        """Create model based on architecture type."""
        if architecture_type == 'simple':
            return ArchitectureFactory._create_simple_model(input_shape, config)
        elif architecture_type == 'resnet':
            return ArchitectureFactory._create_resnet_model(input_shape, config)
        elif architecture_type == 'densenet':
            return ArchitectureFactory._create_densenet_model(input_shape, config)
        elif architecture_type == 'efficientnet':
            return ArchitectureFactory._create_efficientnet_model(input_shape, config)
        else:
            raise ValueError(f"Unknown architecture: {architecture_type}")

    @staticmethod
    def _create_efficientnet_model(input_shape: tuple, config: dict):
        """Create EfficientNet-inspired model."""
        # Simplified EfficientNet block
        def mbconv_block(x, filters, stride=1, expansion_factor=6):
            # Expansion
            expanded_filters = filters * expansion_factor
            x = keras.layers.Conv2D(expanded_filters, (1, 1))(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.ReLU()(x)

            # Depthwise convolution
            x = keras.layers.DepthwiseConv2D((3, 3), strides=stride, padding='same')(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.ReLU()(x)

            # Squeeze and excitation
            se = keras.layers.GlobalAveragePooling2D()(x)
            se = keras.layers.Dense(filters // 4, activation='relu')(se)
            se = keras.layers.Dense(expanded_filters, activation='sigmoid')(se)
            x = keras.layers.Multiply()([x, se])

            # Output projection
            x = keras.layers.Conv2D(filters, (1, 1))(x)
            x = keras.layers.BatchNormalization()(x)

            return x

        inputs = keras.layers.Input(shape=input_shape)

        # Stem
        x = keras.layers.Conv2D(32, (3, 3), strides=2, padding='same')(inputs)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)

        # MBConv blocks
        x = mbconv_block(x, 16, stride=1)
        x = mbconv_block(x, 24, stride=2)
        x = mbconv_block(x, 24, stride=1)
        x = mbconv_block(x, 40, stride=2)
        x = mbconv_block(x, 40, stride=1)

        # Head
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dense(128, activation='relu')(x)
        x = keras.layers.Dropout(0.2)(x)
        outputs = keras.layers.Dense(4, activation='softmax')(x)

        return keras.Model(inputs, outputs)

# Usage in CNN2048 class
class CNN2048WithArchitectures(CNN2048):
    def __init__(self, input_shape=None, config=None, architecture='simple'):
        self.architecture_type = architecture
        super().__init__(input_shape, config)

    def _build_model(self):
        """Build model using architecture factory."""
        self.model = ArchitectureFactory.create_model(
            self.architecture_type,
            self.input_shape,
            self.config
        )
        self._compile_model()
```

## TODO: Add batch normalization layers

### What it means:
Add batch normalization layers to improve training stability and convergence speed.

### Why it's important:
- Reduces internal covariate shift
- Allows higher learning rates
- Reduces dependency on initialization
- Acts as regularization

### How to implement:

#### Method 1: Add batch norm to existing architecture
```python
def _build_model_with_batch_norm(self):
    """Build model with batch normalization."""
    model = keras.Sequential()

    # Input layer
    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    # Convolutional layers with batch norm
    for i, layer_config in enumerate(self.config['conv_layers']):
        # Convolution
        model.add(keras.layers.Conv2D(
            filters=layer_config['filters'],
            kernel_size=layer_config['kernel_size'],
            padding='same',
            use_bias=False  # Batch norm includes bias
        ))

        # Batch normalization
        model.add(keras.layers.BatchNormalization())

        # Activation
        model.add(keras.layers.Activation(layer_config['activation']))

        # Optional dropout after each conv block
        if 'dropout_rate' in self.config and self.config['dropout_rate'] > 0:
            model.add(keras.layers.Dropout(self.config['dropout_rate'] * 0.5))

    # Flatten
    model.add(keras.layers.Flatten())

    # Dense layers with batch norm
    for units in self.config['dense_layers']:
        model.add(keras.layers.Dense(units, use_bias=False))
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Activation('relu'))

        # Dropout
        if 'dropout_rate' in self.config and self.config['dropout_rate'] > 0:
            model.add(keras.layers.Dropout(self.config['dropout_rate']))

    # Output layer (no batch norm for final layer)
    model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

    return model
```

#### Method 2: Batch norm with different configurations
```python
class BatchNormConfig:
    """Configuration for batch normalization."""

    def __init__(self, momentum=0.9, epsilon=1e-5, center=True, scale=True):
        self.momentum = momentum
        self.epsilon = epsilon
        self.center = center
        self.scale = scale

def create_batch_norm_layer(config: BatchNormConfig):
    """Create batch normalization layer with custom config."""
    return keras.layers.BatchNormalization(
        momentum=config.momentum,
        epsilon=config.epsilon,
        center=config.center,
        scale=config.scale
    )

def _build_model_with_custom_batch_norm(self):
    """Build model with custom batch norm configuration."""
    batch_norm_config = BatchNormConfig(
        momentum=0.99,  # Higher momentum for more stable training
        epsilon=1e-3,   # Larger epsilon for numerical stability
        center=True,    # Learnable bias
        scale=True      # Learnable scale
    )

    model = keras.Sequential()
    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    for layer_config in self.config['conv_layers']:
        model.add(keras.layers.Conv2D(
            filters=layer_config['filters'],
            kernel_size=layer_config['kernel_size'],
            padding='same',
            use_bias=False
        ))

        model.add(create_batch_norm_layer(batch_norm_config))
        model.add(keras.layers.Activation(layer_config['activation']))

    model.add(keras.layers.Flatten())

    for units in self.config['dense_layers']:
        model.add(keras.layers.Dense(units, use_bias=False))
        model.add(create_batch_norm_layer(batch_norm_config))
        model.add(keras.layers.Activation('relu'))

    model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

    return model
```

## TODO: Try residual connections

### What it means:
Add skip connections that allow gradients to flow directly through the network.

### Why it's important:
- Solves vanishing gradient problem
- Enables training of very deep networks
- Improves gradient flow during backpropagation
- Often improves performance

### How to implement:

#### Method 1: Simple residual blocks
```python
class SimpleResidualBlock(keras.layers.Layer):
    """Simple residual block for 2048 CNN."""

    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters

        self.conv1 = keras.layers.Conv2D(
            filters, (3, 3), padding='same', activation='relu'
        )
        self.conv2 = keras.layers.Conv2D(
            filters, (3, 3), padding='same'
        )
        self.batch_norm = keras.layers.BatchNormalization()

    def call(self, inputs, training=None):
        residual = inputs

        x = self.conv1(inputs)
        x = self.conv2(x)
        x = self.batch_norm(x, training=training)

        # Add residual connection
        x = keras.layers.Add()([x, residual])
        x = keras.layers.Activation('relu')(x)

        return x

def _build_model_with_residual_blocks(self):
    """Build model with residual connections."""
    model = keras.Sequential()

    # Input layer
    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    # Initial convolution
    model.add(keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'))

    # Residual blocks
    for _ in range(3):  # Number of residual blocks
        model.add(SimpleResidualBlock(64))

    # More convolutions
    model.add(keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'))

    for _ in range(2):
        model.add(SimpleResidualBlock(128))

    # Global pooling
    model.add(keras.layers.GlobalAveragePooling2D())

    # Dense layers
    model.add(keras.layers.Dense(256, activation='relu'))
    model.add(keras.layers.Dropout(0.5))
    model.add(keras.layers.Dense(4, activation='softmax'))

    return model
```

#### Method 2: Bottleneck residual blocks
```python
class BottleneckResidualBlock(keras.layers.Layer):
    """Bottleneck residual block for efficiency."""

    def __init__(self, filters, bottleneck_filters=None, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.bottleneck_filters = bottleneck_filters or filters // 4

        # 1x1 conv for dimension reduction
        self.conv1 = keras.layers.Conv2D(
            self.bottleneck_filters, (1, 1), padding='same'
        )

        # 3x3 conv for feature extraction
        self.conv2 = keras.layers.Conv2D(
            self.bottleneck_filters, (3, 3), padding='same'
        )

        # 1x1 conv for dimension expansion
        self.conv3 = keras.layers.Conv2D(
            self.filters, (1, 1), padding='same'
        )

        self.batch_norm1 = keras.layers.BatchNormalization()
        self.batch_norm2 = keras.layers.BatchNormalization()
        self.batch_norm3 = keras.layers.BatchNormalization()

    def call(self, inputs, training=None):
        residual = inputs

        # Bottleneck path
        x = self.conv1(inputs)
        x = self.batch_norm1(x, training=training)
        x = keras.layers.Activation('relu')(x)

        x = self.conv2(x)
        x = self.batch_norm2(x, training=training)
        x = keras.layers.Activation('relu')(x)

        x = self.conv3(x)
        x = self.batch_norm3(x, training=training)

        # Add residual connection
        x = keras.layers.Add()([x, residual])
        x = keras.layers.Activation('relu')(x)

        return x
```

## TODO: Implement attention mechanisms

### What it means:
Add attention mechanisms to help the model focus on important parts of the board.

### Why it's important:
- Helps model focus on relevant board regions
- Improves interpretability
- Can boost performance on complex patterns
- Mimics human attention patterns

### How to implement:

#### Method 1: Spatial attention
```python
class SpatialAttention(keras.layers.Layer):
    """Spatial attention mechanism for focusing on important regions."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.conv1 = keras.layers.Conv2D(1, (1, 1), activation='sigmoid')
        self.batch_norm = keras.layers.BatchNormalization()

    def call(self, inputs, training=None):
        # Create attention map
        attention_map = self.conv1(inputs)
        attention_map = self.batch_norm(attention_map, training=training)

        # Apply attention
        attended_features = keras.layers.Multiply()([inputs, attention_map])

        return attended_features

def _build_model_with_spatial_attention(self):
    """Build model with spatial attention."""
    model = keras.Sequential()

    # Input
    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    # Initial feature extraction
    model.add(keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'))

    # Spatial attention
    model.add(SpatialAttention())

    # More feature extraction
    model.add(keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'))

    # Another attention layer
    model.add(SpatialAttention())

    # Final layers
    model.add(keras.layers.GlobalAveragePooling2D())
    model.add(keras.layers.Dense(256, activation='relu'))
    model.add(keras.layers.Dense(4, activation='softmax'))

    return model
```

#### Method 2: Channel attention
```python
class ChannelAttention(keras.layers.Layer):
    """Channel attention mechanism for feature importance."""

    def __init__(self, reduction_ratio=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio

    def call(self, inputs, training=None):
        # Global average pooling
        avg_pool = keras.layers.GlobalAveragePooling2D()(inputs)

        # Global max pooling
        max_pool = keras.layers.GlobalMaxPooling2D()(inputs)

        # Shared MLP
        num_channels = inputs.shape[-1]
        hidden_units = max(num_channels // self.reduction_ratio, 4)

        # Average pool branch
        avg_branch = keras.layers.Dense(hidden_units, activation='relu')(avg_pool)
        avg_branch = keras.layers.Dense(num_channels, activation='sigmoid')(avg_branch)

        # Max pool branch
        max_branch = keras.layers.Dense(hidden_units, activation='relu')(max_pool)
        max_branch = keras.layers.Dense(num_channels, activation='sigmoid')(max_branch)

        # Combine branches
        attention_weights = keras.layers.Add()([avg_branch, max_branch])
        attention_weights = keras.layers.Activation('sigmoid')(attention_weights)

        # Apply attention
        attended_features = keras.layers.Multiply()([
            inputs,
            keras.layers.Reshape((1, 1, num_channels))(attention_weights)
        ])

        return attended_features
```

#### Method 3: Self-attention mechanism
```python
class SelfAttention(keras.layers.Layer):
    """Self-attention mechanism for board positions."""

    def __init__(self, d_model=64, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model

        self.query_conv = keras.layers.Conv2D(d_model, (1, 1))
        self.key_conv = keras.layers.Conv2D(d_model, (1, 1))
        self.value_conv = keras.layers.Conv2D(d_model, (1, 1))

        self.gamma = self.add_weight(
            name='gamma',
            shape=[],
            initializer='zeros',
            trainable=True
        )

    def call(self, inputs, training=None):
        batch_size, height, width, channels = inputs.shape

        # Generate Q, K, V
        query = self.query_conv(inputs)
        key = self.key_conv(inputs)
        value = self.value_conv(inputs)

        # Reshape for attention computation
        query = keras.layers.Reshape((height * width, self.d_model))(query)
        key = keras.layers.Reshape((height * width, self.d_model))(key)
        value = keras.layers.Reshape((height * width, self.d_model))(value)

        # Compute attention scores
        attention_scores = keras.layers.Dot(axes=2)([query, key])
        attention_scores = keras.layers.Activation('softmax')(attention_scores)

        # Apply attention to values
        attended_values = keras.layers.Dot(axes=1)([attention_scores, value])

        # Reshape back
        attended_values = keras.layers.Reshape((height, width, self.d_model))(attended_values)

        # Add residual connection
        output = self.gamma * attended_values + inputs

        return output
```

## TODO: Add dropout for better generalization

### What it means:
Add dropout layers to prevent overfitting and improve generalization.

### Why it's important:
- Prevents overfitting to training data
- Improves generalization to unseen game states
- Acts as regularization
- Helps model be more robust

### How to implement:

#### Method 1: Standard dropout implementation
```python
def _build_model_with_dropout(self):
    """Build model with strategic dropout placement."""
    model = keras.Sequential()

    # Input
    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    # Convolutional layers
    for i, layer_config in enumerate(self.config['conv_layers']):
        model.add(keras.layers.Conv2D(
            filters=layer_config['filters'],
            kernel_size=layer_config['kernel_size'],
            padding='same',
            activation=layer_config['activation']
        ))

        # Add dropout after every other conv layer
        if i % 2 == 1 and 'dropout_rate' in self.config:
            model.add(keras.layers.Dropout(self.config['dropout_rate'] * 0.3))

    # Flatten
    model.add(keras.layers.Flatten())

    # Dense layers with dropout
    for i, units in enumerate(self.config['dense_layers']):
        model.add(keras.layers.Dense(units, activation='relu'))

        # Higher dropout rate for larger layers
        dropout_rate = self.config.get('dropout_rate', 0.2)
        if units > 128:
            dropout_rate *= 1.5  # Higher dropout for larger layers

        model.add(keras.layers.Dropout(dropout_rate))

    # Output layer (no dropout)
    model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

    return model
```

#### Method 2: Adaptive dropout rates
```python
class AdaptiveDropout(keras.layers.Layer):
    """Adaptive dropout that adjusts rate based on layer size."""

    def __init__(self, base_rate=0.2, max_rate=0.8, **kwargs):
        super().__init__(**kwargs)
        self.base_rate = base_rate
        self.max_rate = max_rate

    def call(self, inputs, training=None):
        # Calculate adaptive rate based on input size
        input_size = tf.cast(tf.size(inputs), tf.float32)

        # Larger inputs get higher dropout rates
        adaptive_rate = self.base_rate + (input_size / 1000.0) * 0.1
        adaptive_rate = tf.clip_by_value(adaptive_rate, self.base_rate, self.max_rate)

        return keras.layers.Dropout(adaptive_rate)(inputs, training=training)

def _build_model_with_adaptive_dropout(self):
    """Build model with adaptive dropout."""
    model = keras.Sequential()

    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    # Conv layers
    for layer_config in self.config['conv_layers']:
        model.add(keras.layers.Conv2D(
            filters=layer_config['filters'],
            kernel_size=layer_config['kernel_size'],
            padding='same',
            activation=layer_config['activation']
        ))

        # Adaptive dropout
        model.add(AdaptiveDropout(base_rate=0.1, max_rate=0.3))

    model.add(keras.layers.Flatten())

    # Dense layers
    for units in self.config['dense_layers']:
        model.add(keras.layers.Dense(units, activation='relu'))
        model.add(AdaptiveDropout(base_rate=0.2, max_rate=0.6))

    model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

    return model
```

## TODO: Experiment with different activation functions

### What it means:
Try different activation functions beyond ReLU to see which works best.

### Why it's important:
- Different activations have different properties
- Some may work better for specific problems
- Can affect gradient flow and learning speed

### How to implement:

#### Method 1: Activation function comparison
```python
class ActivationComparison:
    """Compare different activation functions."""

    ACTIVATIONS = {
        'relu': keras.layers.ReLU(),
        'leaky_relu': keras.layers.LeakyReLU(alpha=0.1),
        'elu': keras.layers.ELU(alpha=1.0),
        'selu': keras.layers.Activation('selu'),
        'swish': keras.layers.Activation('swish'),
        'gelu': keras.layers.Activation('gelu'),
        'mish': keras.layers.Activation('mish'),
        'tanh': keras.layers.Activation('tanh'),
        'sigmoid': keras.layers.Activation('sigmoid'),
    }

    @staticmethod
    def create_model_with_activation(activation_name: str, input_shape: tuple):
        """Create model with specific activation function."""
        activation = ActivationComparison.ACTIVATIONS[activation_name]

        model = keras.Sequential([
            keras.layers.InputLayer(input_shape=input_shape),
            keras.layers.Conv2D(32, (3, 3), padding='same'),
            activation,
            keras.layers.Conv2D(64, (3, 3), padding='same'),
            activation,
            keras.layers.Flatten(),
            keras.layers.Dense(128),
            activation,
            keras.layers.Dense(4, activation='softmax')
        ])

        return model
```

#### Method 2: Custom activation functions
```python
def mish_activation(x):
    """Mish activation function."""
    return x * tf.tanh(tf.nn.softplus(x))

def swish_activation(x):
    """Swish activation function."""
    return x * tf.nn.sigmoid(x)

def gelu_activation(x):
    """GELU activation function."""
    return 0.5 * x * (1.0 + tf.tanh(tf.sqrt(2.0 / np.pi) * (x + 0.044715 * tf.pow(x, 3))))

class CustomActivation(keras.layers.Layer):
    """Custom activation layer."""

    def __init__(self, activation_type='mish', **kwargs):
        super().__init__(**kwargs)
        self.activation_type = activation_type

    def call(self, inputs):
        if self.activation_type == 'mish':
            return mish_activation(inputs)
        elif self.activation_type == 'swish':
            return swish_activation(inputs)
        elif self.activation_type == 'gelu':
            return gelu_activation(inputs)
        else:
            return tf.nn.relu(inputs)
```

## TODO: Add regularization techniques

### What it means:
Add various regularization techniques to prevent overfitting and improve generalization.

### Why it's important:
- Prevents overfitting to training data
- Improves model generalization
- Makes training more stable
- Reduces model complexity

### How to implement:

#### Method 1: L1 and L2 regularization
```python
def _build_model_with_regularization(self):
    """Build model with L1 and L2 regularization."""
    model = keras.Sequential()

    model.add(keras.layers.InputLayer(input_shape=self.input_shape))

    # Conv layers with L2 regularization
    for layer_config in self.config['conv_layers']:
        model.add(keras.layers.Conv2D(
            filters=layer_config['filters'],
            kernel_size=layer_config['kernel_size'],
            padding='same',
            activation=layer_config['activation'],
            kernel_regularizer=keras.regularizers.l2(0.01),  # L2 regularization
            bias_regularizer=keras.regularizers.l1(0.001)    # L1 regularization
        ))

    model.add(keras.layers.Flatten())

    # Dense layers with regularization
    for units in self.config['dense_layers']:
        model.add(keras.layers.Dense(
            units,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(0.01),
            activity_regularizer=keras.regularizers.l1(0.001)
        ))

        # Dropout
        model.add(keras.layers.Dropout(0.3))

    model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

    return model
```

#### Method 2: Data augmentation
```python
class DataAugmentation(keras.layers.Layer):
    """Data augmentation layer for training."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.rotation = keras.layers.RandomRotation(0.1)
        self.flip = keras.layers.RandomFlip("horizontal_and_vertical")
        self.noise = keras.layers.GaussianNoise(0.01)

    def call(self, inputs, training=None):
        if training:
            x = self.rotation(inputs, training=training)
            x = self.flip(x, training=training)
            x = self.noise(x, training=training)
            return x
        return inputs

def _build_model_with_augmentation(self):
    """Build model with data augmentation."""
    model = keras.Sequential()

    # Input and augmentation
    model.add(keras.layers.InputLayer(input_shape=self.input_shape))
    model.add(DataAugmentation())

    # Rest of the model
    for layer_config in self.config['conv_layers']:
        model.add(keras.layers.Conv2D(
            filters=layer_config['filters'],
            kernel_size=layer_config['kernel_size'],
            padding='same',
            activation=layer_config['activation']
        ))
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Dropout(0.2))

    model.add(keras.layers.Flatten())

    for units in self.config['dense_layers']:
        model.add(keras.layers.Dense(units, activation='relu'))
        model.add(keras.layers.Dropout(0.3))

    model.add(keras.layers.Dense(4, activation=self.config['output_activation']))

    return model
```

## Implementation Priority

1. **Start with batch normalization** - Easiest to implement, immediate benefits
2. **Add dropout layers** - Simple regularization
3. **Try different activation functions** - Easy to experiment with
4. **Implement residual connections** - Moderate complexity, good benefits
5. **Add attention mechanisms** - More complex but powerful
6. **Experiment with advanced architectures** - Most complex but potentially highest impact

## Testing Tips

- Test each modification individually
- Use small datasets first to verify implementations
- Monitor training curves for improvements
- Compare performance metrics across different architectures
- Use cross-validation for reliable comparisons

## Common Pitfalls

1. **Too much regularization**: Can hurt performance
2. **Complex architectures without proper initialization**: May not train well
3. **Attention mechanisms**: Can be computationally expensive
4. **Batch norm placement**: Wrong placement can hurt performance
5. **Dropout in wrong places**: Don't use dropout in final layers

