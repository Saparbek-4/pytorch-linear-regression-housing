import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from dataset import RegressionDataset
from model import LinearRegressionModel


def train_model(epochs=300, lr=0.01, save_dir="saved_models/"):

    # Load dataset
    data = fetch_california_housing()
    X = data.data
    y = data.target

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Save scaler
    joblib.dump(scaler, f"{save_dir}/scaler.pkl")

    # Dataset + Loader
    train_ds = RegressionDataset(X_train, y_train)
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Model
    model = LinearRegressionModel(in_features=X_train.shape[1]).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # Train loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch_x, batch_y in train_dl:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 20 == 0:
            print(f"Epoch {epoch} | Loss: {total_loss / len(train_dl):.4f}")

    # Save model
    torch.save(model.state_dict(), f"{save_dir}/model.pth")

    print("Training complete!")
    print("Model and scaler saved!")


if __name__ == "__main__":
    train_model()
