import torch
import pandas as pd
import matplotlib 
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, ConfusionMatrixDisplay)
from config import CLASS_NAMES, LOG_EVERY, MODEL_SAVE_PATH

def read_data(url):
    pd_df = pd.read_csv(url)
    return pd_df

def preprocessing_data(df):
    # Dropping the name column, irrelevant for nn model prediction
    df = df.drop(columns=['name'])
    df = df.dropna()

    # Label Encoding for 'origin' (categorical variable with 3 different values)
    # usa=0, europe=1, japan=2 
    df['origin'] = df['origin'].replace({'usa': 0, 'europe': 1, 'japan': 2}).astype(int)
 
    # Create the target: eficient(1) if mpg >= median or ineficient(0) else
    mediana_mpg = df['mpg'].median()
    df['efficiency'] = (df['mpg'] >= mediana_mpg).astype(int)
    df = df.drop(columns=['mpg'])  # drop mpg, target is now 'efficiency'
 
    # Preparing the text that will be displayed
    info_text  = f"Median MPG threshold: {mediana_mpg}\n"
    info_text += f"Class distribution:\n{df['efficiency'].value_counts()}\n"
    info_text += f"Features: {[c for c in df.columns if c != 'efficiency']}\n"
    info_text += f"Total samples after cleaning: {len(df)}\n"
    
    print(info_text)
    
    # saving in file
    with open("./results/1_data_distribution.txt", "w", encoding="utf-8") as f:
        f.write(info_text)
    
    return df

def normalize_features(X_train, X_test):
    # NEW = using standard scaler for better performance, normalizing all features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

def split_data(df, out_column):
    X_set = df.drop(str(out_column), axis=1)
    y_set = df[out_column]
    # Convert these to numpy arrays
    X_set = X_set.values
    y_set = y_set.values
    return X_set, y_set

def optimizer_data(epochs, losses, model, optimizer, criterion, X_train, y_train, 
                   early_stopping=True, patience=20, min_delta=0.001):
    # Initializing loss epoch data set
    with open(f"./results/2_loss_historical_training_{epochs}.txt", "w", encoding="utf-8") as f:
        f.write("LOSS HISTORICAL TRAINING PER EPOCH\n")
    
    best_loss = float('inf')
    # NEW = early_stopping training
    patience_crt = 0
    for i in range(epochs):
        model.train()
        # Go forward and get a prediction
        y_pred = model.forward(X_train) # Get predicted results

        # Measure the loss/error, gonna be high at first
        loss = criterion(y_pred, y_train) # predicted values vs the y_train

        # Keep Track of our losses
        losses.append(loss.detach().numpy())
        if i % LOG_EVERY == 0:
            epoch_text = f'Epoch: {i:>4} and loss: {loss:.4f}\n'
            print(epoch_text, end='')
            
            with open(f"./results/2_loss_historical_training_{epochs}.txt", "a", encoding="utf-8") as f:
                f.write(epoch_text)
        
        # Do some back propagation: take the error rate of forward propagation and feed it back
        # thru the network to fine tune the weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # The early stopping part
        if early_stopping:
            if loss.item() < best_loss - min_delta:
                best_loss = loss.item()
                patience_crt = 0
            else:
                patience_crt += 1
                if patience_crt >= patience:
                    print(f'\n[Early stopping] Stopped at epoch {i} — loss stabil at {best_loss:.4f}')
                    with open(f"./results/2_loss_historical_training_{epochs}.txt", "a", encoding="utf-8") as f:
                        f.write(f'\nEarly stopping on epoch {i}, best loss: {best_loss:.4f}\n')
                    break
    return losses

def graph_epochs(epochs, losses, val_losses=None, label="train"):
    plt.figure(figsize=(8, 4))
    plt.plot(range(len(losses)), losses, label="Train loss", color="#4C72B0")
    if val_losses is not None:
        plt.plot(range(len(val_losses)), val_losses, label="Val loss",
                 color="#DD8452", linestyle='--')
        plt.legend()
    plt.ylabel("Loss / Error")
    plt.xlabel("Epoch")
    plt.title(f"Loss during training ({label}, {epochs} epochs)")
    plt.tight_layout()
    plt.savefig(f'./results/loss_graph_{label}_{epochs}epochs.png', dpi=150)
    plt.close()
    print(f"Graph saved: results/loss_graph_{label}_{epochs}epochs.png")

def evaluate_model(model, criterion, X_test, y_test):
    # disabling Dropout in the model
    model.eval()
    eval_text = ""

    # Individual predictions
    y_true_list = []
    y_pred_list = []
    # for ROC
    y_prob_list = []
 
    correct = 0
    with torch.no_grad():
        for i, data in enumerate(X_test):
            y_val = model.forward(data)
            probs = torch.softmax(y_val, dim=0)
            pred_idx = y_val.argmax().item()
            true_idx = y_test[i].item()
 
            y_true_list.append(true_idx)
            y_pred_list.append(pred_idx)
            # prob class 1 Efficient
            y_prob_list.append(probs[1].item())
 
            real_label = CLASS_NAMES[true_idx]
            pred_label = CLASS_NAMES[pred_idx]
            eval_text += f'{i+1:>3}.)  Predicted: {pred_label:<22}  Real: {real_label}\n'
 
            if pred_idx == true_idx:
                correct += 1
 
    accuracy = correct / len(y_test) * 100
    eval_text += f'\nAccuracy: {correct}/{len(y_test)} = {accuracy:.1f}%\n'
 
    # NEW Classification report (Precision/Recall/F1) 
    report = classification_report(y_true_list, y_pred_list,
                                   target_names=list(CLASS_NAMES.values()))
    eval_text += f'\nClassification Report:\n{report}\n'
 
    print(eval_text)
    with open("./results/3_evaluate_model.txt", "w", encoding="utf-8") as f:
        f.write(eval_text)
 
    # NEW Confusion Matrix
    _save_confusion_matrix(y_true_list, y_pred_list)
 
    # NEW ROC Curve
    _save_roc_curve(y_true_list, y_prob_list)
 
    return accuracy

# Confusion Matrix helper
def _save_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=list(CLASS_NAMES.values()))
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title("Confusion Matrix — Vehicle Energy Efficiency")
    plt.tight_layout()
    plt.savefig('./results/confusion_matrix.png', dpi=150)
    plt.close()
    print("Confusion matrix saved: results/confusion_matrix.png")
 
 
# ROC Curve helper
def _save_roc_curve(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
 
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color='#4C72B0', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — Vehicle Energy Efficiency')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('./results/roc_curve.png', dpi=150)
    plt.close()
    print(f"ROC Curve saved: results/roc_curve.png  (AUC = {roc_auc:.2f})")

def save_model(model, path=MODEL_SAVE_PATH):
    torch.save(model.state_dict(), path)
    print(f"Model saved: {path}")
 
def load_model(model, path=MODEL_SAVE_PATH):
    model.load_state_dict(torch.load(path))
    model.eval()
    print(f"Model loaded from: {path}")
    return model

def predict_new(model, scaler, eff_car_raw, ineff_car_raw):
    model.eval()

    # Normalizing the new data set with same scalar for training
    eff_scaled   = scaler.transform([eff_car_raw])
    ineff_scaled = scaler.transform([ineff_car_raw])
 
    eff_tensor   = torch.FloatTensor(eff_scaled)
    ineff_tensor = torch.FloatTensor(ineff_scaled)
 
    pred_text = ""
    with torch.no_grad():
        res1 = model(eff_tensor)
        res2 = model(ineff_tensor)
        prob1 = torch.softmax(res1, dim=1)[0][1].item() * 100
        prob2 = torch.softmax(res2, dim=1)[0][1].item() * 100
 
        pred_text += f'Efficient car   (Toyota)  => {CLASS_NAMES[res1.argmax().item()]}  (confidence: {prob1:.1f}%)\n'
        pred_text += f'Inefficient car (Pontiac) => {CLASS_NAMES[res2.argmax().item()]}  (confidence: {100-prob2:.1f}% inefficient)\n'
 
    print(pred_text)
    with open("./results/4_new_predictions.txt", "w", encoding="utf-8") as f:
        f.write(pred_text)

def compare_seeds(seeds, url, run_fn):
    """Running the model with more seeds and analysing the final results"""
    results = []
    for seed in seeds:
        print(f"\n{'='*40}\nRunning with seed={seed}\n{'='*40}")
        acc = run_fn(url, seed)
        results.append({'seed': seed, 'accuracy': acc})
 
    df_results = pd.DataFrame(results)
    print("\n Comparison of the results")
    print(df_results.to_string(index=False))
    print(f"Accuracy mean: {df_results['accuracy'].mean():.1f}%")
    print(f"Std dev: {df_results['accuracy'].std():.1f}%")
 
    df_results.to_csv('./results/5_seed_comparison.csv', index=False)
 
    # The graph representation
    plt.figure(figsize=(6, 3))
    plt.bar(df_results['seed'].astype(str), df_results['accuracy'],
            color='#4C72B0', width=0.4)
    plt.axhline(df_results['accuracy'].mean(), color='#DD8452',
                linestyle='--', label=f"Mean: {df_results['accuracy'].mean():.1f}%")
    plt.xlabel('Seed')
    plt.ylabel('Accuracy (%)')
    plt.title('Accuracy per seed')
    plt.legend()
    plt.tight_layout()
    plt.savefig('./results/5_seed_comparison.png', dpi=150)
    plt.close()
    print("The seeds graph saved: results/5_seed_comparison.png")
 
    return df_results
 