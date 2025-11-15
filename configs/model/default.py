MODEL_CONFIG = {
    'input_shape': None,
    'conv_layers' : [
        {'filters': 128, 'kernel_size': (3, 3), 'activation': 'relu'},
        {'filters': 128, 'kernel_size': (3, 3), 'activation': 'relu'},
    ],
    'dense_layers' : [256, 128],
    'dropout_rate' : 0.0,
    'output_activation' : 'softmax'
}
