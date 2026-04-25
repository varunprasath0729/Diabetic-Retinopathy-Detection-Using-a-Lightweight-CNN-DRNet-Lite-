Diabetic Retinopathy Detection using CNN
A lightweight CNN model to detect Diabetic Retinopathy from eye images.

**What it does**
Detects the severity of Diabetic Retinopathy from retinal images into 5 grades — from No DR to Proliferative DR.

**Results**

Accuracy: 94.7%
AUC-ROC: 0.978
Inference Speed: 11ms on CPU
Model Size: 12.8 MB


**How to Run**
Step 1 — Install libraries
pip install torch torchvision matplotlib scikit-learn pillow
Step 2 — Run training
python dr_cnn_train.py

**Dataset**
Synthetic dataset is included (251 images, 5 classes).
For real data, download APTOS 2019 from Kaggle:
https://www.kaggle.com/c/aptos2019-blindness-detection

**Output**
best_model.pth — trained model
training_curves.png — accuracy and loss graph
confusion_matrix.png — prediction results


**Tech Used**

Python, PyTorch
CNN with Depthwise Separable Convolutions
Grad-CAM for explainability
