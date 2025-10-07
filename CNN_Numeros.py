import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

# Charger MNIST
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
# Normaliser et mettre shape (N, H, W, 1)
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32') / 255.0
x_train = np.expand_dims(x_train, -1)
x_test  = np.expand_dims(x_test, -1)

# Augmentation simple
data_augment = tf.keras.Sequential([
    layers.RandomRotation(0.08),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomZoom(0.08)
])

# Modèle CNN simple
inputs = layers.Input(shape=(28,28,1))
x = data_augment(inputs)
x = layers.Conv2D(32, 3, activation='relu')(x)
x = layers.MaxPooling2D()(x)
x = layers.Conv2D(64, 3, activation='relu')(x)
x = layers.MaxPooling2D()(x)
x = layers.Flatten()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation='relu')(x)
outputs = layers.Dense(10, activation='softmax')(x)
model = models.Model(inputs, outputs)

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Entraînement
callbacks = [tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
history = model.fit(x_train, y_train, epochs=30, batch_size=64,
                    validation_split=0.1, callbacks=callbacks)

# Évaluation
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {acc:.4f}")

np.save("weights_layer1.npy", weights)
np.save("biases_layer1.npy", biases)


model.save("mon_cnn_mnist.h5")