import sys 
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from models.model import Model 
from sklearn.model_selection import train_test_split
from utils.helpers import * 
from config import *

os.makedirs("./results", exist_ok=True)

def run(url,seeds):
    torch.manual_seed(seeds)
    model = Model(in_features=IN_FEATURES, h1=H1, h2=H2, out_features=OUT_FEATURES)
    my_df = read_data(url)
    print(my_df.head(20))
    my_df.head(20).to_csv(path_or_buf="./DataSetFirstRows.csv",index=False)

    # Preprocessing data
    my_df = preprocessing_data(my_df)
    
    # Train Test split! Set X, y
    X, y = split_data(my_df, TARGET_COL)
    # Set train and test sets 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=seeds)
    #Standardization
    X_train, X_test, scaler = normalize_features(X_train, X_test)
    # Convert X features to float tensors
    X_train = torch.FloatTensor(X_train)
    X_test = torch.FloatTensor(X_test)
    # Convert y labels to tensors long
    y_train = torch.LongTensor(y_train)
    y_test = torch.LongTensor(y_test)
    
    # Set the criterion of model to measure the error, how far off the prediction are from the data
    criterion = nn.CrossEntropyLoss()
    
    # Choose Adam Optimizer, lr = learning rate (if error doesn't go down after a bunch of iterations (epochs), lower our learning rate)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Train our model - firstly 100 epochs!
    # Epochs = one run thru all the training data in our network
    print(f"\nTraining {EPOCHS} epochs")
    losses1 = [] 
    losses1 = optimizer_data(EPOCHS, losses1, model, optimizer, criterion, X_train, y_train,
                             early_stopping=EARLY_STOPPING, patience=EARLY_STOPPING_PATIENCE,
                             min_delta=EARLY_STOPPING_MIN_DELTA)

    # Graph it out!
    graph_epochs(EPOCHS, losses1, label="FIRST_RUNNING")

    # Secondly - 200 epochs
    print(f"\nTraining {EPOCHS2} epochs 2nd run")
    losses2 = [] 
    losses2 = optimizer_data(EPOCHS2, losses2, model, optimizer, criterion, X_train, y_train,
                             early_stopping=EARLY_STOPPING, patience=EARLY_STOPPING_PATIENCE,
                             min_delta=EARLY_STOPPING_MIN_DELTA)

    # Graph it out!
    graph_epochs(EPOCHS2, losses2, label="SECOND_RUNNING")

    # Saving the model for evaluation
    save_model(model)

    # Evaluate Model on Test Data Set (validate model on test set) 
    print(f"\nModel evaluation on test data set")
    accuracy = evaluate_model(model, criterion, X_test, y_test)

    # Evaluate model on unseen data 
    print(f"\nPredictions made on new data observations")
    predict_new(model, scaler, EFFICIENT_CAR, INEFFICIENT_CAR)

    return accuracy

def main(url, seed):
    run(url, seed)
    print(f"\nCompararing different running and their accuracy")
    compare_seeds(seeds=[41, 99, 123], url=url, run_fn=run)

if __name__ == "__main__" :
    main(URL, RANDOM_SEED)