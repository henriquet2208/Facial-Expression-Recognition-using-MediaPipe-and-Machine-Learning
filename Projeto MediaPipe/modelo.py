import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# Step 1: Load and preprocess the datasets
data = pd.read_csv('face_landmarks.csv')

# Split the dataset into training and validation sets
#train_data = data.sample(frac=0.666, random_state=0)
#val_data = data.drop(train_data.index)
train_data = data
val_data = data

# Combine features and labels into a single DataFrame
train_features = train_data.iloc[:, :-1]  # Extract features (all columns except the last one)
val_features = val_data.iloc[:, :-1]  # Extract features (all columns except the last one)

# Perform feature scaling on the entire dataset
scaler = StandardScaler()
train_features_scaled = scaler.fit_transform(train_features)
val_features_scaled = scaler.transform(val_features)

# Encode the labels to numerical values
label_encoder = LabelEncoder()
train_labels_encoded = label_encoder.fit_transform(train_data.iloc[:, -1])
val_labels_encoded = label_encoder.transform(val_data.iloc[:, -1])

# Step 2: Choose the learning models
print('Training models...')
logistic_regression =  LogisticRegression(max_iter=500)
random_forest = RandomForestClassifier()
svm = SVC()
mlp = MLPClassifier((10, 10, 10, 10))

# Step 3: Train and Evaluate Models
print('Evaluating models...')

print('Training logistic regression...')
logistic_regression.fit(train_features_scaled, train_data.iloc[:, -1])
print('Evaluating logistic regression...')
logistic_regression_accuracy = logistic_regression.score(val_features_scaled, val_data.iloc[:, -1])

print('Training random forest...')
random_forest.fit(train_features_scaled, train_data.iloc[:, -1])
print('Evaluating random forest...')
random_forest_accuracy = random_forest.score(val_features_scaled, val_data.iloc[:, -1])

print('Training SVM...')
svm.fit(train_features_scaled, train_data.iloc[:, -1])
print('Evaluating SVM...')
svm_accuracy = svm.score(val_features_scaled, val_data.iloc[:, -1])

print('Training MLP...\n')
mlp_accuracy_epochs = []
mlp_loss_epochs = []
max_epochs = 100

for epoch in range(max_epochs):
    mlp.partial_fit(train_features_scaled, train_data.iloc[:, -1], classes=np.unique(train_data.iloc[:, -1]))
    accuracy = mlp.score(val_features_scaled, val_data.iloc[:, -1])
    loss = mlp.loss_
    mlp_accuracy_epochs.append(accuracy)
    mlp_loss_epochs.append(loss)
    if epoch % 10 == 0:
        print(f'Epoch {epoch+1}/{max_epochs} - Accuracy: {accuracy}')

print('\nEvaluating MLP...')
mlp_accuracy = mlp.score(val_features_scaled, val_data.iloc[:, -1])
mlp_loss = mlp_loss_epochs

# Step 4: Compare Model Performance
print('\n\nComparing model performance...\n')
print("Logistic Regression Accuracy:", logistic_regression_accuracy.round(4))
print("Random Forest Accuracy:", random_forest_accuracy.round(4))
print("SVM Accuracy:", svm_accuracy.round(4))
print("MLP Accuracy:", mlp_accuracy.round(4))
print('\n')

# Step 5: Plot the necessary graphs
figures = []

## Plot the accuracies of all the models
plt.figure(figsize=(10, 5))
plt.bar(['Logistic Regression', 'Random Forest', 'SVM', 'MLP'],
        [logistic_regression_accuracy, random_forest_accuracy, svm_accuracy, mlp_accuracy])
plt.title('Learning Model Accuracies')
plt.xlabel('Model')
plt.ylabel('Accuracy')
plt.ylim([0.5, 1])

### Add accuracy values as text
models = ['Logistic Regression', 'Random Forest', 'SVM', 'MLP']
accuracies = [logistic_regression_accuracy, random_forest_accuracy, svm_accuracy, mlp_accuracy]

for i in range(len(models)):
    plt.text(i, (accuracies[i]-0.5)/2+0.5, f"{accuracies[i]:.4f}", ha='center', va='top')
    
figures.append(plt) 

## Plot ROC curves for the models
logres_probs = logistic_regression.predict_proba(val_features_scaled)
logres_preds = logres_probs[:, 1]
logres_fpr, logres_tpr, _ = roc_curve(val_labels_encoded, logres_preds)
logres_roc_auc = auc(logres_fpr, logres_tpr)

random_forest_probs = random_forest.predict_proba(val_features_scaled)
random_forest_preds = random_forest_probs[:, 1]
random_forest_fpr, random_forest_tpr, _ = roc_curve(val_labels_encoded, random_forest_preds)
random_forest_roc_auc = auc(random_forest_fpr, random_forest_tpr)

svm_probs = svm.decision_function(val_features_scaled)
svm_preds = svm_probs
svm_fpr, svm_tpr, _ = roc_curve(val_labels_encoded, svm_preds)
svm_roc_auc = auc(svm_fpr, svm_tpr)

mlp_probs = mlp.predict_proba(val_features_scaled)
mlp_preds = mlp_probs[:, 1]
mlp_fpr, mlp_tpr, _ = roc_curve(val_labels_encoded, mlp_preds)
mlp_roc_auc = auc(mlp_fpr, mlp_tpr)

plt.figure(figsize=(10, 5))
plt.plot(logres_fpr, logres_tpr, label='Logistic Regression (AUC = {:.4f})'.format(logres_roc_auc))
plt.plot(random_forest_fpr, random_forest_tpr, label='Random Forest (AUC = {:.4f})'.format(random_forest_roc_auc))
plt.plot(svm_fpr, svm_tpr, label='SVM (AUC = {:.4f})'.format(svm_roc_auc))
plt.plot(mlp_fpr, mlp_tpr, label='MLP (AUC = {:.4f})'.format(mlp_roc_auc))
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc='lower right')
figures.append(plt)


## Plot the MLP accuracy curve
plt.figure(figsize=(10, 5))
plt.plot(np.arange(1, len(mlp_accuracy_epochs) + 1), mlp_accuracy_epochs)
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('MLP Accuracy Curve')
figures.append(plt)

## Plot the MLP loss curve
plt.figure(figsize=(10, 5))
plt.plot(np.arange(1, len(mlp_loss) + 1), mlp_loss)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('MLP Loss Curve')
figures.append(plt)

## Plot the MLP confusion matrix
cm = confusion_matrix(val_data.iloc[:, -1], mlp.predict(val_features_scaled))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, ax=None, xticks_rotation='horizontal')
plt.title('MLP Confusion Matrix')
figures.append(plt)

## Plot the Logistic Regression confusion matrix
cm = confusion_matrix(val_data.iloc[:, -1], logistic_regression.predict(val_features_scaled))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, ax=None, xticks_rotation='horizontal')
plt.title('Logistic Regression Confusion Matrix')
figures.append(plt)

## Plot the Random Forest confusion matrix
cm = confusion_matrix(val_data.iloc[:, -1], random_forest.predict(val_features_scaled))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, ax=None, xticks_rotation='horizontal')
plt.title('Random Forest Confusion Matrix')
figures.append(plt)

## Plot the SVM confusion matrix
cm = confusion_matrix(val_data.iloc[:, -1], svm.predict(val_features_scaled))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(cmap=plt.cm.Blues, ax=None, xticks_rotation='horizontal')
plt.title('SVM Confusion Matrix')
figures.append(plt)


## Show all the plots
for figure in figures:
    #figure.savefig(figure.title.get_text() + '.png')
    figure.show(block = False)

plt.show()

