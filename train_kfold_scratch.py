import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import KFold
import pandas as pd
import numpy as np
import os
import glob

# config
DATASET_PATH = r"D:\data_project_insta"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15           # scratch models need more epochs to learn
K_FOLDS = 5

# gather files
print("Scanning files...")
yes_files = glob.glob(os.path.join(DATASET_PATH, "yes", "*.*"))
no_files = glob.glob(os.path.join(DATASET_PATH, "no", "*.*"))

df = pd.DataFrame({
    'filename': yes_files + no_files,
    'label': ['1'] * len(yes_files) + ['0'] * len(no_files)
})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"Found {len(df)} images. Starting scratch k-fold...")

def get_dataset(dataframe):
    # augmentation to help generalize
    generator = tf.keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        horizontal_flip=True
    )
    return generator.flow_from_dataframe(
        dataframe,
        x_col='filename',
        y_col='label',
        target_size=IMG_SIZE,
        class_mode='binary',
        batch_size=BATCH_SIZE,
        shuffle=True
    )

kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
accuracies = []

for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
    print(f"\nFold {fold+1}/{K_FOLDS}")
    
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    
    train_gen = get_dataset(train_df)
    val_gen = get_dataset(val_df)

    model = models.Sequential([
        layers.Input(shape=IMG_SIZE + (3,)),
        
        # block 1
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # block 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # block 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),  # reduce overfitting
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, verbose=1)
    
    scores = model.evaluate(val_gen, verbose=0)
    print(f"Fold {fold+1} accuracy: {scores[1]*100:.2f}%")
    accuracies.append(scores[1])

print("\n" + "-"*40)
print(f"Mean accuracy (scratch): {np.mean(accuracies)*100:.2f}%")
print("-"*40)

model.save('model_scratch_kfold.h5')