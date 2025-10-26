MODEL_CONFIG = {
    'input_shape': None,
    'conv_layers': [
        {'filters': 32, 'kernel_size': (2, 2), 'activation': 'relu'},
        {'filters': 64, 'kernel_size': (2, 2), 'activation': 'relu'},
    ],
    'dense_layers': [128, 64],
    'output_activation': 'softmax',
    'dropout_rate': 0.2,
}
