train_kfold_scratch.py: custom CNN trained from scratch with 5-fold cross-validation, saves model_scratch_kfold.h5

train_kfold_transfer.py: same setup but uses MobileNetV2 (pretrained on ImageNet) as the base, saves model_transfer_kfold.h5

clean_all.py: scans the dataset folder and deletes corrupt, too small, or wrong aspect ratio images before training

convert_model.py: converts the .h5 keras model to .tflite (ended up using tensorflowjs_converter for the final web version)
