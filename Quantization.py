import tensorflow as tf

# Load your original model
model = tf.keras.models.load_model('your_model.h5')

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Apply quantization
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# (Optional: representative dataset for full integer quantization)
# converter.representative_dataset = ...

tflite_quant_model = converter.convert()

# Save the quantized model
with open("quantized_model.tflite", "wb") as f:
    f.write(tflite_quant_model)
