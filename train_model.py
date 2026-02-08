from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
import matplotlib.pyplot as plt
import os

# ---------------- SETTINGS ---------------- #
IMAGE_SIZE = [224, 224]
BATCH_SIZE = 10
EPOCHS = 30

train_path = 'Dataset/train'
test_path = 'Dataset/test'

# ---------------- LOAD VGG16 ---------------- #
vgg = VGG16(
    input_shape=IMAGE_SIZE + [3],
    weights='imagenet',
    include_top=False
)

# Freeze VGG16 layers
for layer in vgg.layers:
    layer.trainable = False

# ---------------- ADD CUSTOM LAYERS ---------------- #
x = Flatten()(vgg.output)

# Count number of classes automatically
num_classes = len(os.listdir(train_path))

prediction = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=vgg.input, outputs=prediction)

# ---------------- COMPILE MODEL ---------------- #
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.summary()

# ---------------- DATA AUGMENTATION ---------------- #
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

training_set = train_datagen.flow_from_directory(
    train_path,
    target_size=(224, 224),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

test_set = test_datagen.flow_from_directory(
    test_path,
    target_size=(224, 224),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# ---------------- TRAIN MODEL ---------------- #
history = model.fit(
    training_set,
    validation_data=test_set,
    epochs=EPOCHS,
    steps_per_epoch=len(training_set),
    validation_steps=len(test_set)
)

# ---------------- SAVE MODEL ---------------- #
model.save('Vgg-16-nail-disease.h5')

print("✅ Model saved as Vgg-16-nail-disease.h5")
