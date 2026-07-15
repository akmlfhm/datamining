import os
import tensorflow as tf

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "efficientnetb0_dr.h5")
print('MODEL_PATH:', MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print('Model file not found.')
    exit(1)

m = tf.keras.models.load_model(MODEL_PATH)
print('Loaded model:', m)
print('\nTop-level layers:')
for i, layer in enumerate(m.layers):
    try:
        shape = getattr(layer, 'output_shape', None)
    except Exception as e:
        shape = f'err: {e}'
    print(i, layer.name, layer.__class__.__name__, shape)

print('\nRecursive walk:')

def walk(layer, prefix=''):
    print(prefix + layer.name, layer.__class__.__name__)
    if hasattr(layer, 'layers') and layer.layers:
        for l in layer.layers:
            walk(l, prefix + '  ')

walk(m)
