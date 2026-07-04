import torch

from torch.utils.data import DataLoader

from data.load_data import load_dataset
from data.preprocess import normalize_keys
from data.preprocess import normalize_positions

from training.dataset import LearnedIndexDataset

from models.learned_index import LearnedIndex
from utils.dataset_info import print_dataset_info

def train():
    DATASET_PATH = "data/books_200M_uint32"
    
    MODEL_PATH = "saved_models/learned_index_model.pth"
    
    dataset_size, keys, positions = load_dataset(
        DATASET_PATH
    )

    print_dataset_info(
    dataset_name="books_200M_uint32",
    dataset_size=dataset_size,
    keys=keys,
    positions=positions
)
    
    keys, key_min, key_max = normalize_keys(keys)
    
    positions, position_max = normalize_positions(
        positions
    )
    
    dataset = LearnedIndexDataset(
        keys,
        positions
    )
    
    train_loader = DataLoader(
    
        dataset,
    
        batch_size=4096,
    
        shuffle=False
    )
    
    model = LearnedIndex()
    
    criterion = torch.nn.MSELoss()
    
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )
    
    epochs = 20
    
    epochs = 20

    for epoch in range(epochs):

        total_loss = 0.0

        for batch_index, (batch_keys, batch_positions) in enumerate(train_loader):
            # Forward Pass
            predictions = model(batch_keys)
            # Calculate Loss
            loss = criterion(predictions, batch_positions)
            # Clear previous gradients
            optimizer.zero_grad()
            # Backpropagation
            loss.backward()

            # Update weights
            optimizer.step()

            total_loss += loss.item()

            # Print progress every 1000 batches
            if batch_index % 1000 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Batch {batch_index}/{len(train_loader)} | "
                    f"Loss: {loss.item():.8f}"
                )
        average_loss = total_loss / len(train_loader)

        print(
            f"\nEpoch {epoch + 1} Complete | "
            f"Average Loss: {average_loss:.8f}\n"
        )
    torch.save(
        model.state_dict(),
        MODEL_PATH
    )

print("Model saved successfully.")
    
if __name__ == "__main__":
    train()