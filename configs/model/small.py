MODEL_CONFIG = {
    'input_shape': None,
    'conv_layers': [
        {'filters': 16, 'kernel_size': (2, 2), 'activation': 'relu'},
        {'filters': 32, 'kernel_size': (2, 2), 'activation': 'relu'},
    ],
    'dense_layers': [64, 32],
    'output_activation': 'softmax',
    'dropout_rate': 0.2,
}
