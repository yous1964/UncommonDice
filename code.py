import os
import sys
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

print(">>> [1/7] Importing libraries completed.")

# --- Configuration ---
CSV_PATH = 'D:\\Doutorado\\MachineLearning\\Artigo\\annotations.csv'
IMAGE_DIR = 'D:\\Doutorado\\MachineLearning\\Artigo\\images'
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
TEST_SPLIT = 0.2
NUM_WORKERS = 0 # Set to 0 to prevent Windows silent deadlocks

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f">>> [2/7] Hardware check: Using device '{device}'")

# --- Dataset Definition ---
class DiceDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform
        self.classes = sorted(self.dataframe['label'].unique())
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
    def __len__(self):
        return len(self.dataframe)
    
    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.dataframe.iloc[idx]['filename'])
        image = Image.open(img_name).convert('RGB')
        label_str = self.dataframe.iloc[idx]['label']
        label = self.class_to_idx[label_str]
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

# --- Transforms ---
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

def plot_training_history(train_losses, val_losses, train_acc, val_acc):
    epochs_range = range(1, len(train_losses) + 1)
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label='Training Loss')
    plt.plot(epochs_range, val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300)
    plt.close()

def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Train/Test Split Evaluation')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.close()

def safe_extract_video_number(filename):
    filename_str = str(filename)
    parts = filename_str.split('_')
    if len(parts) >= 2:
        return parts[1]
    else:
        return "unknown_video"

def main():
    print(">>> [3/7] Verifying file paths...")
    # ... [Keep your path verification] ...
        
    '''print(f">>> [4/7] Loading CSV and performing Group-Based Split...")
    # Load the CSV. Assuming it has no header based on our previous fix.
    df = pd.read_csv(CSV_PATH, names=['filename', 'label'], header=None)
    df.columns = df.columns.str.strip()

    # 1. Drop any empty/blank rows at the bottom of the CSV
    df = df.dropna(subset=['filename'])
    
    # 2. Filter out the header row if it accidentally got loaded as a data row
    df = df[df['filename'] != 'filename']
    
    # 1. Extract the Video Number from the filename to create a 'group' column
    # Filename structure: {Die_size}_{video_number}_frame_{frame_number}
    # Splitting by '_' means the second element (index 1) is the video number.

    df['video_group'] = df['filename'].apply(lambda x: str(x).split('_')[1])
    
    # 2. Initialize GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SPLIT, random_state=42)
    
    # 3. Perform the split
    train_idx, val_idx = next(gss.split(df, y=df['label'], groups=df['video_group']))
    
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    
    # --- Presentation Metrics ---
    # Print out which videos went where to prove the isolation to your peers
    train_videos = sorted(train_df['video_group'].unique())
    val_videos = sorted(val_df['video_group'].unique())
    
    print(f"    -> Found {len(df)} total annotations.")
    print(f"    -> Training Set: {len(train_df)} images (Sourced from Videos: {train_videos})")
    print(f"    -> Validation Set: {len(val_df)} images (Sourced from Videos: {val_videos})")
    
    # Ensure no videos leaked across the split
    overlap = set(train_videos).intersection(set(val_videos))
    if overlap:
        print(f"CRITICAL ERROR: Data leakage detected! Video(s) {overlap} are in both sets.")
    else:
        print("    -> SUCCESS: Zero data leakage. Sets are strictly isolated by video.")'''
    

    print(f">>> [4/7] Loading CSV and performing Stratified Video-Level Split...")
    df = pd.read_csv(CSV_PATH, names=['filename', 'label'], header=None)
    df.columns = df.columns.str.strip()
    
    # Clean data to prevent crashes
    df = df.dropna(subset=['filename'])
    df = df[df['filename'] != 'filename']
    
    # Extract the Video Group for splitting
    df['video_group'] = df['filename'].apply(safe_extract_video_number)
    
    # 1. Create a smaller dataframe of just the unique videos
    video_df = df[['video_group', 'label']].drop_duplicates().reset_index(drop=True)
    
    # 2. Perform a standard stratified split ON THE VIDEOS
    try:
        train_videos, val_videos = train_test_split(
            video_df['video_group'], 
            test_size=TEST_SPLIT, 
            random_state=42, 
            stratify=video_df['label'] 
        )
    except ValueError as e:
        print("\nCRITICAL ERROR: Not enough videos to stratify!")
        print("You must have at least TWO distinct videos for every die size (one for training, one for validation).")
        sys.exit(1)

    # 3. Filter the main image dataframe based on the video sets
    train_df = df[df['video_group'].isin(train_videos)].reset_index(drop=True)
    val_df = df[df['video_group'].isin(val_videos)].reset_index(drop=True)
    
    print(f"    -> Found {len(df)} total annotations.")
    print(f"    -> Training Set: {len(train_df)} images (Videos: {sorted(train_videos.tolist())})")
    print(f"    -> Validation Set: {len(val_df)} images (Videos: {sorted(val_videos.tolist())})")






    print(">>> [5/7] Initializing Datasets and DataLoaders...")
    train_dataset = DiceDataset(train_df, IMAGE_DIR, transform=data_transforms['train'])
    val_dataset = DiceDataset(val_df, IMAGE_DIR, transform=data_transforms['val'])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    
    class_names = train_dataset.classes
    num_classes = len(class_names)
    print(f"    -> Detected {num_classes} classes: {class_names}")

    print(">>> [6/7] Downloading/Loading ResNet18 Model (This may take a minute if downloading for the first time)...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)
    print("    -> Model loaded successfully.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(">>> [7/7] Starting Training Loop...")
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{EPOCHS} ---")
        
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        # tqdm progress bar for training batches
        train_bar = tqdm(train_loader, desc="Training Batches", leave=False)
        for inputs, labels in train_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc.cpu().numpy())
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        all_preds = []
        all_labels = []
        
        # tqdm progress bar for validation batches
        val_bar = tqdm(val_loader, desc="Validation Batches", leave=False)
        with torch.no_grad():
            for inputs, labels in val_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        epoch_val_loss = val_loss / len(val_dataset)
        epoch_val_acc = val_corrects.double() / len(val_dataset)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc.cpu().numpy())
        
        print(f"Result -> Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} || Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}")

    print("\n>>> Training Complete! Saving model and generating presentation visuals...")
    torch.save(model.state_dict(), 'die_classifier_model.pth')
    
    plot_training_history(history['train_loss'], history['val_loss'], history['train_acc'], history['val_acc'])
    plot_confusion_matrix(all_labels, all_preds, class_names)
    
    print("\n>>> Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print("\n>>> All tasks finished successfully. Images saved to your directory.")

if __name__ == '__main__':
    main()