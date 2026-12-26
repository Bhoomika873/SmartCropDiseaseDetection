import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ============================================================
# 🌱 SMART CROP DISEASE DETECTION
# MODEL TRAINING
# ============================================================

# ============================================================
# 📂 DATASET PATHS
# ============================================================

TRAIN_DIR = r"C:\Users\USER\Downloads\archive\PlantVillage\train"
VAL_DIR = r"C:\Users\USER\Downloads\archive\PlantVillage\val"

# ============================================================
# 💾 MODEL PATHS
# ============================================================

MODEL_DIR = "model"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "crop_disease_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    MODEL_DIR,
    "class_names.json"
)

# Create model folder if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# ⚙️ SETTINGS
# ============================================================

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 10

SEED = 42

# ============================================================
# 🚀 START
# ============================================================

print()
print("🌱 Smart Crop Disease Detection")
print("================================")

print("TensorFlow version:", tf.__version__)

# ============================================================
# 🔍 CHECK DATASET PATHS
# ============================================================

print()
print("🔍 Checking dataset paths...")

if not os.path.exists(TRAIN_DIR):
    print("❌ Training folder not found!")
    print(TRAIN_DIR)
    exit()

if not os.path.exists(VAL_DIR):
    print("❌ Validation folder not found!")
    print(VAL_DIR)
    exit()

print("✅ Training folder found!")
print("✅ Validation folder found!")

# ============================================================
# 📂 LOAD TRAINING DATASET
# ============================================================

print()
print("📂 Loading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)

# ============================================================
# 📂 LOAD VALIDATION DATASET
# ============================================================

print()
print("📂 Loading validation dataset...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ============================================================
# 🌿 GET CLASS NAMES
# ============================================================

class_names = train_ds.class_names

num_classes = len(class_names)

print()
print("🌿 Number of disease classes:", num_classes)

print()
print("📋 Disease Classes")
print("------------------")

for i, name in enumerate(class_names):
    print(f"{i}: {name}")

# ============================================================
# 💾 SAVE CLASS NAMES
# ============================================================

with open(CLASS_NAMES_PATH, "w") as file:
    json.dump(class_names, file, indent=4)

print()
print("✅ Class names saved:")
print(CLASS_NAMES_PATH)

# ============================================================
# ⚡ IMPROVE DATA LOADING SPEED
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

val_ds = val_ds.prefetch(
    buffer_size=AUTOTUNE
)

# ============================================================
# 🔄 DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1)
])

# ============================================================
# 🧠 LOAD MOBILENETV2
# ============================================================

print()
print("🧠 Loading MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

print("✅ MobileNetV2 loaded!")

# ============================================================
# 🏗️ BUILD MODEL
# ============================================================

inputs = layers.Input(
    shape=(224, 224, 3)
)

# Data augmentation
x = data_augmentation(inputs)

# MobileNetV2 preprocessing
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

# Feature extraction
x = base_model(
    x,
    training=False
)

# Convert feature maps into one vector
x = layers.GlobalAveragePooling2D()(x)

# Prevent overfitting
x = layers.Dropout(0.3)(x)

# Final disease classification layer
outputs = layers.Dense(
    num_classes,
    activation="softmax"
)(x)

# Create final model
model = models.Model(
    inputs,
    outputs
)

# ============================================================
# ⚙️ COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ============================================================
# 📋 MODEL SUMMARY
# ============================================================

print()
print("📋 Model Summary")
print("================")

model.summary()

# ============================================================
# 💾 CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True
    )
]

# ============================================================
# 🚀 TRAIN MODEL
# ============================================================

print()
print("🚀 Starting model training...")
print("================================")
print()
print("⏳ Please wait...")
print("Training may take some time depending on your laptop.")
print()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ============================================================
# 📊 EVALUATE MODEL
# ============================================================

print()
print("📊 Evaluating model...")
print("======================")

loss, accuracy = model.evaluate(
    val_ds
)

# ============================================================
# 🎉 FINAL RESULTS
# ============================================================

print()
print("================================")
print("🎉 TRAINING COMPLETED!")
print("================================")

print()
print(
    f"🌱 Validation Accuracy: {accuracy * 100:.2f}%"
)

print(
    f"📉 Validation Loss: {loss:.4f}"
)

print()
print("💾 Model saved at:")
print(MODEL_PATH)

print()
print("🌿 Class names saved at:")
print(CLASS_NAMES_PATH)

print()
print("================================")
print("🧠 YOUR AI MODEL IS READY!")
print("================================")