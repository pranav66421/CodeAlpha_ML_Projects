import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

print("1. Loading EMNIST Balanced Data...")
# Load data
dataset, info = tfds.load('emnist/balanced', split='train', as_supervised=True, with_info=True, batch_size=-1)
test_dataset = tfds.load('emnist/balanced', split='test', as_supervised=True, batch_size=-1)

train_images, train_labels = tfds.as_numpy(dataset)
test_images, test_labels = tfds.as_numpy(test_dataset)

print("2. Fixing Rotation and Orientation...")
# EMNIST is rotated 90 degrees and flipped by default. We fix it here.
train_images = np.transpose(train_images, (0, 2, 1, 3))
test_images = np.transpose(test_images, (0, 2, 1, 3))

# Normalize
train_images = train_images.astype('float32') / 255.0
test_images = test_images.astype('float32') / 255.0

# One-Hot Encoding
num_classes = 47
train_labels = tf.keras.utils.to_categorical(train_labels, num_classes)
test_labels = tf.keras.utils.to_categorical(test_labels, num_classes)

print("3. Building Robust Model...")
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.BatchNormalization(), # Helps with stability
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4), # high dropout to prevent memorization
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Data Augmentation: Teaches the AI to handle tilted/shifted writing
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1
)

print("4. Training (This will take a few minutes)...")
model.fit(datagen.flow(train_images, train_labels, batch_size=128),
          epochs=15, 
          validation_data=(test_images, test_labels))

model.save('final_model.h5')
print("✅ Model Saved as 'final_model.h5'")