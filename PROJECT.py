"""
EnsCVDD-Net-PPG: Non-invasive CVD detection from PPG waveforms and vitals (SBP, DBP, HR).
Pipeline: feature extraction -> ANOVA + Chi-Square fusion -> 5-fold StratifiedKFold -> 1D CNN-GRU.
Dataset: 56 samples evaluated across 5-fold cross-validation; Raw CSV files are omitted from this repository (see README.md).
Architecture & results visuals: See README.md (System_architecture.png, Classification report.png).
"""
import os
import glob
import warnings
import numpy as np
import pandas as pd
import tensorflow as tf
import random

warnings.filterwarnings("ignore")

# ===============================
# REPRODUCIBILITY
# ===============================
seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)

# ===============================
# IMPORTS
# ===============================

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif, chi2
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, Dropout, Concatenate
from tensorflow.keras.layers import Conv1D, AveragePooling1D, GRU
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from tensorflow.keras import backend as K

# ==========================================================
# LOAD DATA
# ==========================================================

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
all_files = glob.glob(os.path.join(base_dir, "*.csv"))

df_list = []

for file in sorted(all_files):

    subject_name = os.path.basename(file).split(".")[0]

    df = pd.read_csv(file, header=None)

    df_list.append(df)

    print(f"✅ {subject_name.upper()} IS LOADED")

print("\n✅ ALL SUBJECT DATASETS ARE LOADED")

data = pd.concat(df_list, ignore_index=True)

print("Total Subjects Loaded:", len(df_list))
print("Combined Shape:", data.shape)
# ==========================================================
# PREPROCESSING
# ==========================================================

data = data.rename(columns={5:'sbp',6:'dbp',7:'hr'})
data[['sbp','dbp','hr']] = data[['sbp','dbp','hr']].apply(pd.to_numeric, errors='coerce')
data = data.dropna(subset=['sbp','dbp','hr'])

diag_col = 3
treat_col = 4

data = data.dropna(subset=[diag_col,treat_col])
data[diag_col] = data[diag_col].astype(str).str.lower().str.strip()
data[treat_col] = data[treat_col].astype(str).str.lower().str.strip()

data['target'] = np.where(
    (data[diag_col]=='y') | (data[treat_col]=='y'),1,0
)

y = data['target'].values

print("Total Samples:",len(y))
print("CVD:",np.sum(y==1),"Non-CVD:",np.sum(y==0))

print("\n✅ PREPROCESSING IS COMPLETED")
# ==========================================================
# FEATURE EXTRACTION
# ==========================================================

ppg_df = data.iloc[:,10:].apply(pd.to_numeric,errors='coerce').fillna(0)
ppg_array = ppg_df.values

# Statistical
mean_feat = np.mean(ppg_array,axis=1)
std_feat = np.std(ppg_array,axis=1)
max_feat = np.max(ppg_array,axis=1)
min_feat = np.min(ppg_array,axis=1)
median_feat = np.median(ppg_array,axis=1)

skew_feat = pd.DataFrame(ppg_array).skew(axis=1).values
kurt_feat = pd.DataFrame(ppg_array).kurtosis(axis=1).values

stat_features = np.vstack((
mean_feat,std_feat,max_feat,min_feat,
median_feat,skew_feat,kurt_feat
)).T

# FFT
fft_features = np.abs(np.fft.rfft(ppg_array))
fft_features = fft_features[:,:60]

# Derivatives
diff1 = np.diff(ppg_array,axis=1)
diff1 = np.pad(diff1,((0,0),(0,1)))

diff2 = np.diff(diff1,axis=1)
diff2 = np.pad(diff2,((0,0),(0,1)))

# Energy
energy = np.sum(ppg_array**2,axis=1).reshape(-1,1)

# Combine
ppg_features = np.hstack((
ppg_array,
fft_features,
diff1,
diff2,
stat_features,
energy
))

print("Extracted Features:",ppg_features.shape)

bp_features = data[['sbp','dbp','hr']].values

# ==========================================================
# STRATIFIED K-FOLD
# ==========================================================

skf = StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)

acc_list=[]
auc_list=[]
combined_cm=np.zeros((2,2),dtype=int)

all_y_true=[]
all_y_pred=[]

fold=1

for train_idx,test_idx in skf.split(ppg_features,y):

    print("\n========= FOLD",fold,"=========")

    K.clear_session()

    X_train_full = ppg_features[train_idx]
    X_test = ppg_features[test_idx]

    bp_train_full = bp_features[train_idx]
    bp_test = bp_features[test_idx]

    y_train_full = y[train_idx]
    y_test = y[test_idx]

    # ==========================================
    # FEATURE SELECTION
    # ==========================================

    anova = SelectKBest(f_classif,k=120)
    X_train_a = anova.fit_transform(X_train_full,y_train_full)
    X_test_a = anova.transform(X_test)
    print("✅ ANOVA COMPLETED")

    minmax = MinMaxScaler()

    X_train_chi = minmax.fit_transform(X_train_full)
    X_test_chi = minmax.transform(X_test)

    chi = SelectKBest(chi2,k=120)
    
    X_train_c = chi.fit_transform(X_train_chi,y_train_full)
    X_test_c = chi.transform(X_test_chi)
    print("✅ CHI-SQUARE COMPLETED")

    X_train_full = (X_train_a + X_train_c)/2
    X_test = (X_test_a + X_test_c)/2
    # ==========================================
    # TRAIN VALIDATION SPLIT
    # ==========================================

    X_train,X_val,bp_train,bp_val,y_train,y_val = train_test_split(
    X_train_full,
    bp_train_full,
    y_train_full,
    test_size=0.2,
    stratify=y_train_full,
    random_state=seed)

    # ==========================================
    # SCALING
    # ==========================================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    X_train = np.expand_dims(X_train,axis=2)
    X_val = np.expand_dims(X_val,axis=2)
    X_test = np.expand_dims(X_test,axis=2)

    scaler_bp = StandardScaler()

    bp_train = scaler_bp.fit_transform(bp_train)
    bp_val = scaler_bp.transform(bp_val)
    bp_test = scaler_bp.transform(bp_test)

    # ==========================================
    # CLASS WEIGHTS
    # ==========================================

    weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train)

    class_weights=dict(enumerate(weights))
    
    # ==========================================
    #System_architecture.png in README.md
    #LeNet + GRU MODEL
    # ==========================================

    ppg_input = Input(shape=(120,1))

    x = Conv1D(16,5,activation='relu',padding='same',
               kernel_regularizer=l2(0.001))(ppg_input)
    x = AveragePooling1D(2)(x)

    x = Conv1D(32,5,activation='relu',padding='same',
               kernel_regularizer=l2(0.001))(x)
    x = AveragePooling1D(2)(x)

    x = GRU(32,dropout=0.3,recurrent_dropout=0.3)(x)

    bp_input = Input(shape=(3,))
    y_bp = Dense(16,activation='relu')(bp_input)

    combined = Concatenate()([x,y_bp])

    combined = Dense(32,activation='relu')(combined)
    combined = Dropout(0.4)(combined)

    output = Dense(1,activation='sigmoid')(combined)

    model = Model(inputs=[ppg_input,bp_input],outputs=output)

    model.compile(
    optimizer=Adam(0.0003),
    loss='binary_crossentropy',
    metrics=['accuracy',tf.keras.metrics.AUC(name='auc')])
   
    early = EarlyStopping(
    monitor='val_loss',
    patience=25,
    restore_best_weights=True)
    
    if fold == 1:
        print("\n========== MODEL ARCHITECTURE ==========\n")
        model.summary()

    # ==========================================
    # TRAIN
    # ==========================================

    model.fit(
    [X_train,bp_train],
    y_train,
    validation_data=([X_val,bp_val],y_val),
    epochs=150,
    batch_size=8,
    class_weight=class_weights,
    callbacks=[early],
    verbose=0)

    # ==========================================
    # TEST
    # ==========================================

    y_prob = model.predict([X_test,bp_test],verbose=0)
    y_pred = (y_prob>0.5).astype(int)

    acc = accuracy_score(y_test,y_pred)
    auc = roc_auc_score(y_test,y_prob)

    print("Accuracy:",round(acc,3))
    print("AUC:",round(auc,3))

    acc_list.append(acc)
    auc_list.append(auc)

    combined_cm += confusion_matrix(y_test,y_pred)

    all_y_true.extend(y_test)
    all_y_pred.extend(y_pred.flatten())

    fold+=1

# ==========================================================
# Classification report.png in README.md.
# FINAL RESULT
# ==========================================================

print("\n========= FINAL RESULT =========")

print("Mean Accuracy:",round(np.mean(acc_list),3))
print("Mean AUC:",round(np.mean(auc_list),3))

print("\nConfusion Matrix\n",combined_cm)

print("\nClassification Report\n",
classification_report(all_y_true,all_y_pred))
