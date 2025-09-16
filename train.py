import os
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import joblib  # for saving classical ML models

# -------- GPU / CPU device --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -------- Parameters --------
SAMPLE_SIZE = 10000  # Use full dataset by default; can set small number for quick testing
BATCH_SIZE = 1024
EPOCHS = 5  # Adjust depending on GPU/CPU
LR = 0.001

# -------- Load dataset --------
df = pd.read_csv("../data/train_dataset.csv").sample(frac=1, random_state=42).reset_index(drop=True)
print(f"📂 Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns")

# Optionally sample for quick testing
if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
    df = df.sample(SAMPLE_SIZE, random_state=42)
    print(f"⚠️ Using {SAMPLE_SIZE} rows for training")

# -------- Preprocessing --------
target = "PURCHASED"
X = df.drop(columns=[target])
y = df[target]

# Encode categorical columns
for col in X.select_dtypes(include=["object"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])

# Convert to float32 for torch
X = X.astype(np.float32)
y = y.astype(np.int64)

# -------- Split data --------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"📊 Train size: {len(X_train)}, Test size: {len(X_test)}")

# -------- Compute class weights --------
from sklearn.utils.class_weight import compute_class_weight
classes = np.unique(y_train)
class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weights_dict = {cls: weight for cls, weight in zip(classes, class_weights)}
print("⚖️ Class weights:", class_weights_dict)

# -------- Classical ML models with class weights --------
print("🚀 Training classical ML models...")
clf1 = RandomForestClassifier(n_estimators=50, max_depth=10, class_weight='balanced', random_state=42)
clf2 = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, random_state=42)  # No class_weight param
clf3 = XGBClassifier(n_estimators=50, use_label_encoder=False, eval_metric='logloss', scale_pos_weight=class_weights_dict[0]/class_weights_dict[1], random_state=42)
clf4 = SVC(probability=True, kernel='rbf', class_weight='balanced', random_state=42)
clf5 = LogisticRegression(max_iter=200, class_weight='balanced')

base_models = [
    ('rf', clf1),
    ('gb', clf2),
    ('xgb', clf3),
    ('svc', clf4),
    ('lr', clf5)
]

# Train classical models individually and save
os.makedirs("models", exist_ok=True)
for name, model in base_models:
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    joblib.dump(model, f"models/{name}.pkl")
    print(f"✅ Saved {name}.pkl")

# -------- Deep Learning model (PyTorch MLP) --------
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.layers(x)

print("🚀 Training deep learning model (MLP)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler for later use in Streamlit app
joblib.dump(scaler, "models/scaler.pkl")
print("✅ Saved scaler.pkl")

# Use WeightedRandomSampler to handle class imbalance in PyTorch
sample_weights = np.array([class_weights_dict[label] for label in y_train])
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_dataset = TensorDataset(torch.from_numpy(X_train_scaled), torch.from_numpy(y_train.values))
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)

mlp_model = MLP(X_train.shape[1]).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(mlp_model.parameters(), lr=LR)

for epoch in range(EPOCHS):
    mlp_model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = mlp_model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")

# Save MLP model
torch.save(mlp_model.state_dict(), "models/mlp_model.pth")
print("✅ Saved mlp_model.pth")

# -------- Combine classical + deep learning in stacking --------
print("🚀 Training stacking ensemble...")
mlp_model.eval()
with torch.no_grad():
    mlp_train_preds = mlp_model(torch.from_numpy(X_train_scaled).to(device)).cpu().numpy()
    mlp_test_preds = mlp_model(torch.from_numpy(X_test_scaled).to(device)).cpu().numpy()

X_train_stack = np.hstack([X_train, mlp_train_preds])
X_test_stack = np.hstack([X_test, mlp_test_preds])

stack_model = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(class_weight='balanced'),
    n_jobs=-1
)
stack_model.fit(X_train_stack, y_train)
joblib.dump(stack_model, "models/stacking_model.pkl")
print("✅ Saved stacking_model.pkl")

# -------- Evaluation --------
y_pred = stack_model.predict(X_test_stack)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Final Accuracy: {acc:.4f}")
print(classification_report(y_test, y_pred))
