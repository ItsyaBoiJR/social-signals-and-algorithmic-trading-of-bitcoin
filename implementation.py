import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler

class SentimentTradingModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SentimentTradingModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return self.sigmoid(out)

def generate_dummy_data(seq_len, num_features, num_samples):
    np.random.seed(42)
    social_signals = np.random.rand(num_samples, seq_len, num_features)
    price_changes = np.random.randint(0, 2, size=(num_samples, 1))  # Binary classification: 0 (price drop), 1 (price rise)
    return social_signals, price_changes

def preprocess_data(data, labels):
    scaler = MinMaxScaler()
    num_samples, seq_len, num_features = data.shape
    data = data.reshape(-1, num_features)
    data = scaler.fit_transform(data)
    data = data.reshape(num_samples, seq_len, num_features)
    return torch.tensor(data, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)

def train_model(model, criterion, optimizer, train_data, train_labels, epochs=50, batch_size=32):
    dataset = torch.utils.data.TensorDataset(train_data, train_labels)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for batch_data, batch_labels in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(dataloader):.4f}")

def evaluate_model(model, test_data, test_labels):
    model.eval()
    with torch.no_grad():
        predictions = model(test_data)
        predictions = (predictions > 0.5).float()
        accuracy = (predictions == test_labels).float().mean().item()
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

if __name__ == '__main__':
    # Dummy data generation
    seq_len = 10  # Number of time steps
    num_features = 6  # Number of social signals
    num_samples = 1000  # Number of samples

    social_signals, price_changes = generate_dummy_data(seq_len, num_features, num_samples)
    train_size = int(0.8 * num_samples)
    train_data, test_data = social_signals[:train_size], social_signals[train_size:]
    train_labels, test_labels = price_changes[:train_size], price_changes[train_size:]

    train_data, train_labels = preprocess_data(train_data, train_labels)
    test_data, test_labels = preprocess_data(test_data, test_labels)

    # Model parameters
    input_dim = num_features
    hidden_dim = 32
    output_dim = 1
    learning_rate = 0.001
    epochs = 20
    batch_size = 32

    # Model, loss, optimizer
    model = SentimentTradingModel(input_dim, hidden_dim, output_dim)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training
    train_model(model, criterion, optimizer, train_data, train_labels, epochs, batch_size)

    # Evaluation
    evaluate_model(model, test_data, test_labels)