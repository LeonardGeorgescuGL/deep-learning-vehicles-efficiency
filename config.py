# all hyperparameters inside the model and project settings

# Dataset
URL         = "https://raw.githubusercontent.com/YBI-Foundation/Dataset/main/MPG.csv"
TARGET_COL  = "efficiency"
TEST_SIZE   = 0.2
RANDOM_SEED = 41
 
# Model Architecture
IN_FEATURES  = 7
H1 = 16
H2 = 12
OUT_FEATURES = 2
 
# Training set
LEARNING_RATE  = 0.01
EPOCHS         = 100
EPOCHS2        = 200
LOG_EVERY      = 10      
 
# Early stopping
EARLY_STOPPING        = True
EARLY_STOPPING_PATIENCE = 20 
EARLY_STOPPING_MIN_DELTA = 0.001
 
# Dropout 
DROPOUT_RATE = 0.3        # 0.0 = disabled
 
# Model saved
MODEL_SAVE_PATH = "./results/model.pth"
 
# Target classes
CLASS_NAMES = {0: "Energy Inefficient", 1: "Energy Efficient"}
 
# Prediction data
# [cylinders, displacement, horsepower, weight, acceleration, model_year, origin]
EFFICIENT_CAR   = [4.0, 113.0,  95.0, 2372.0, 15.0, 70.0, 2.0]   # Toyota
INEFFICIENT_CAR = [8.0, 455.0, 225.0, 4425.0, 10.0, 70.0, 0.0]   # Pontiac