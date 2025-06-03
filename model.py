import numpy as np
from matplotlib import pyplot
import tensorflow as tf
import keras 
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras import datasets, layers, models
from keras.models import Sequential
from keras.layers import Dense, BatchNormalization, Conv2D, MaxPool2D , Flatten, Activation
from generate_data import *
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

################################
# This module defines i) the deep model, ii) the plotting and iii) testing/evaluation functions.
################################

# Define the model
def produce_model(iterator_train, iterator_val, epochs = 20, do = 0.2, n1 = 64, n2 = 128, res = 30, learning_rate=0.006 ):
    # Initiate the sequential model
    model = Sequential()
    model.add(keras.Input(shape=(res,res,1)) )
    # Convolutional layer 1
    model.add(Conv2D(filters= n1, kernel_size= (3,3), strides= (1,1), padding='same', activation= 'relu'))
    model.add(Conv2D(filters= n1, kernel_size= (3,3), strides= (1,1), padding='same', activation= 'relu'))
    model.add(MaxPool2D(pool_size= (2,2), strides=(2,2)))
    # Convolutional layer 2
    model.add(Conv2D(filters= n2, kernel_size= (3,3), strides= (1,1), padding='same', activation= 'relu'))
    model.add(Conv2D(filters= n2, kernel_size= (3,3), strides= (1,1), padding='same', activation= 'relu'))
    model.add(MaxPool2D(pool_size= (2,2), strides=(2,2)))
    # Flatten output to prepare for dense layers input
    model.add(Flatten())
    # Dense layer
    model.add(Dense(64,activation="relu"))
    model.add(Dropout(do))
    model.add(Dense(128,activation="relu"))
    model.add(Dropout(do))
    # Batch normalisation + Output layer
    model.add(BatchNormalization())
    model.add(Dense(units= 2, activation='softmax'))
    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate= 0.006),
        loss = 'sparse_categorical_crossentropy',
        metrics = ['accuracy']
                 )
    # Fit the model and test against validation data
    history = model.fit(iterator_train, validation_data = iterator_val, epochs=epochs)
    
    return model, history 

    
# Returns the evaluation of the data set given a trained model and a data iterator.
def produce_evaluation(iterator_set, model):
# load the desired dataset as usual, 'load_XXXX'
# choose which iterator/data-generator to use (train, test, etc.)
# select which trained ML model to use for evaluation 
    iterator = iterator_set 
    batchX, batchy = iterator.next()
    print(batchX.shape, batchX.mean(), batchX.std())
    _, acc_test = model.evaluate(iterator)
    print('Test Accuracy =' , acc_test)
    
    # Reset the iterator to get all the data for detailed metrics
    iterator.reset()
    
    # Collect all batches
    y_true = []
    y_pred = []
    
    # Process each batch
    for i in range(len(iterator)):
        X_batch, y_batch = iterator.next()
        y_batch_pred = model.predict(X_batch)
        y_batch_pred_classes = np.argmax(y_batch_pred, axis=1)
        
        y_true.extend(y_batch)
        y_pred.extend(y_batch_pred_classes)
    
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Extract metrics from confusion matrix
    if cm.shape == (2, 2):  # Binary classification
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate metrics
        precision = precision_score(y_true, y_pred, average='binary')
        recall = recall_score(y_true, y_pred, average='binary')
        f1 = f1_score(y_true, y_pred, average='binary')
        
        # False positive rate and false negative rate
        fpr = fp / (fp + tn)  # False positive rate
        fnr = fn / (fn + tp)  # False negative rate
        
        # Print additional metrics
        print("\nDetailed Classification Metrics:")
        print("--------------------------------")
        print(f"Confusion Matrix:\n{cm}")
        print(f"True Positives: {tp}")
        print(f"True Negatives: {tn}")
        print(f"False Positives: {fp}")
        print(f"False Negatives: {fn}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"False Positive Rate: {fpr:.4f}")
        print(f"False Negative Rate: {fnr:.4f}")
        
        # Calculate class-specific accuracies
        class_0_acc = tn / (tn + fp) if (tn + fp) > 0 else 0
        class_1_acc = tp / (tp + fn) if (tp + fn) > 0 else 0
        print(f"Class 0 (Ordered) Accuracy: {class_0_acc:.4f}")
        print(f"Class 1 (Chaotic) Accuracy: {class_1_acc:.4f}")
        
        # Calculate balanced accuracy
        balanced_acc = (class_0_acc + class_1_acc) / 2
        print(f"Balanced Accuracy: {balanced_acc:.4f}")
        
    else:  # Multiclass case
        # Calculate multiclass metrics
        precision = precision_score(y_true, y_pred, average='macro')
        recall = recall_score(y_true, y_pred, average='macro')
        f1 = f1_score(y_true, y_pred, average='macro')
        
        print("\nDetailed Classification Metrics (Multi-class):")
        print("---------------------------------------------")
        print(f"Confusion Matrix:\n{cm}")
        print(f"Precision (Macro): {precision:.4f}")
        print(f"Recall (Macro): {recall:.4f}")
        print(f"F1 Score (Macro): {f1:.4f}")
        
        # Class-specific metrics
        for i in range(cm.shape[0]):
            class_total = np.sum(cm[i, :])
            class_correct = cm[i, i]
            class_acc = class_correct / class_total if class_total > 0 else 0
            print(f"Class {i} Accuracy: {class_acc:.4f}")
    
    # Return original accuracy for compatibility with existing code
    return acc_test


# Runs a loop of training and evaluation to produce the mean and std. It can also save best models.
# If new_iterators = True, then at each iteration new data iterators can be defined so that a new data # augmentation is performed.
def loop_train_eval(i, data_train, data_val, iterator_train, iterator_val, iterator_test, epochs = 40, new_iterators = True):
    # By default, we use data_train, data_val as defined in the Jupyter notebook
    # Define new iterators for training/validation at each iteration if new_iterators = True
    # Testing iterator is kept fixed and defined in the Jupyter notebook. 
    if new_iterators == True:
        iterator_train =  produce_iterator(data_train, batch_size=64, print_stats=True,
                  shuffle=True, rotation_range=60, 
                  width_shift_range=0.001, height_shift_range=0.001, 
                  shear_range=0.35, fill_mode='nearest')
        iterator_val =  produce_iterator(data_val, batch_size=64, print_stats=True,
                  shuffle=True, rotation_range=60, 
                  width_shift_range=0.001, height_shift_range=0.001, 
                  shear_range=0.35,fill_mode='nearest')        
    # run the fitting function to produce the train model
    model_i, history_i = produce_model(iterator_train, iterator_val, epochs = epochs)
    # evaluate the mode3
    acc_i = produce_evaluation(iterator_test, model_i)
    if acc_i >= 0.9: # save the keras model if accuracy is greater than 90 %
        model_i.save('best_model_acc'+ str(np.round(acc_i*100)) +'.keras')        
    return acc_i  # returns the accuracy for the test model


# Plots the training/validation accuracy and loss function as a function of the epochs.
def plot_history(history):    
    import matplotlib.pyplot as plt      
    plt.plot(history.history['accuracy']) # plot training accuracy
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.plot(history.history['loss'])  # plot loss 
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['Accuracy', 'Loss'], loc='upper left')
    plt.plot(history.history['val_accuracy']) # plot validation accuracy 
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['Train_accuracy', 'Loss', 'Val_accuracy_1'], loc='upper left')
    plt.show()


# Function to visualize the confusion matrix
def plot_confusion_matrix(cm, class_names=['Ordered', 'Chaotic']):
    """
    Plots a confusion matrix with labels for each class.
    
    Args:
        cm: Confusion matrix as a numpy array
        class_names: Names of the classes (default: ['Ordered', 'Chaotic'])
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()
