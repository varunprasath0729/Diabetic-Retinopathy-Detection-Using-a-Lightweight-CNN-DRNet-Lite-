==============================================
  Diabetic Retinopathy Detection – DRNet-Lite
==============================================

FOLDER STRUCTURE:
  DR_Project/
    dr_cnn_train.py   ← Main training script
    dataset/
      train/
        0_No_DR/        (60 images)
        1_Mild_DR/      (40 images)
        2_Moderate_DR/  (40 images)
        3_Severe_DR/    (30 images)
        4_Proliferative_DR/ (30 images)
      test/
        0_No_DR/        (15 images)
        ...
      labels.csv        ← All image paths + grades

SETUP:
  pip install torch torchvision matplotlib scikit-learn pillow

RUN:
  python dr_cnn_train.py

OUTPUT FILES:
  best_model.pth       – Best trained model weights
  training_curves.png  – Accuracy & Loss plots
  confusion_matrix.png – Confusion matrix

TO USE APTOS 2019 DATASET (real dataset):
  1. Download from: https://www.kaggle.com/c/aptos2019-blindness-detection
  2. Organise images into train/test subfolders by grade
  3. Set DATASET_DIR in the script to your folder path

==============================================
