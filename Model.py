import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import glob
import os
import time

# MODEL
class ChessNet(nn.Module):
    def __init__(self):
        super(ChessNet, self).__init__()
        self.fc1 = nn.Linear(768, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        self.fc5 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.3)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.relu(self.bn2(self.fc2(x))))
        x = self.dropout(self.relu(self.bn3(self.fc3(x))))
        x = self.dropout(self.relu(self.bn4(self.fc4(x))))
        x = self.tanh(self.fc5(x))
        return x

# CONFIG
dir = r"D:\chessdataset2\processed_chunks"
batch_size = 4096
lr = 0.0002
epochs = 100
patience = 7
weight_decay = 1e-6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DATA
ch_files = sorted(glob.glob(os.path.join(dir, "chunk_*.npz")))
val_size = int(len(ch_files) * 0.08)
val_set = ch_files[:val_size]
train_set = ch_files[val_size:]

# MODEL SETUP
model = ChessNet().to(device)


criterion = nn.SmoothL1Loss()
optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

best_val_loss = float("inf")
epochs_no_improve = 0
best_model_path = r"E:\ML LAB MID\models and optimizers\best_chess_model.pth"

print("Started training...")

# TRAINING LOOP
for epoch in range(epochs):
    model.train()
    epoch_time = time.time()
    total_loss = 0.0
    sample_count = 0

    for i, file in enumerate(train_set):
        try:
            data = np.load(file)
            x = torch.tensor(data["x"], dtype=torch.float32)
            y = torch.tensor(data["y"], dtype=torch.float32).unsqueeze(1)
            data.close()

            indices = torch.randperm(len(x))
            x = x[indices]
            y = y[indices]
        except Exception:
            print("Warning: corrupt block, skipping.")
            continue

        for j in range(0, len(x), batch_size):
            xb = x[j:j + batch_size].to(device, non_blocking=True)
            yb = y[j:j + batch_size].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * len(xb)
            sample_count += len(xb)

        del x, y
        torch.cuda.empty_cache()
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(train_set)} chunks")

    train_loss = total_loss / sample_count

    # VALIDATION
    model.eval()
    val_loss = 0.0
    val_samples = 0
    with torch.no_grad():
        for file in val_set:
            try:
                d = np.load(file)
                x_val = torch.tensor(d["x"], dtype=torch.float32)
                y_val = torch.tensor(d["y"], dtype=torch.float32).unsqueeze(1)
                d.close()
            except:
                print("Warning: corrupt block, skipping.")
                continue

            for j in range(0, len(x_val), batch_size):
                xb = x_val[j:j + batch_size].to(device)
                yb = y_val[j:j + batch_size].to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                val_loss += loss.item() * len(xb)
                val_samples += len(xb)

        del x_val, y_val
        torch.cuda.empty_cache()

    avg_val_loss = val_loss / val_samples
    duration = time.time() - epoch_time

    scheduler.step(avg_val_loss)
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f} - Val Loss: {avg_val_loss:.6f} - Time: {duration/60:.2f} min")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), best_model_path)
        torch.save(optimizer.state_dict(), r"E:\ML LAB MID\models and optimizers\best_chess_optimizer.pth")
        epochs_no_improve = 0
        print("Validation improved, model saved.")
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print("Early stopping triggered.")
            break

torch.save(model.state_dict(), r"E:\ML LAB MID\models and optimizers\final_chess_model.pth")
torch.save(optimizer.state_dict(), r"E:\ML LAB MID\models and\final_chess_optimizer.pth")
print("Final model saved.")

# TEST
t_data = np.load(ch_files[0])
x_test = torch.tensor(t_data["x"][:10], dtype=torch.float32).to(device)
pred = model(x_test).detach().cpu().numpy()
print(pred.flatten())
