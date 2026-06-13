import tensorflow as tf
import os

# paths
model_path = 'model_scratch_kfold.h5' 


output_folder = r'C:\Users\Shreyas Modi\Desktop\labeler_extension'

output_filename = 'model.tflite'
output_path = os.path.join(output_folder, output_filename)

# load
print(f"Loading model from {model_path}...")
model = tf.keras.models.load_model(model_path)

# convert
print("Converting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# save
print(f"Saving to {output_path}...")
with open(output_path, 'wb') as f:
    f.write(tflite_model)

print("Done.")