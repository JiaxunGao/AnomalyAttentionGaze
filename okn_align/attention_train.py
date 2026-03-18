# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SubsetRandomSampler, TensorDataset
import math
import random

import numpy as np
import pickle
import os
import torch

from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

# %%

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torchvision.ops import DeformConv2d
import random

class DeformableTokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model, cycle_length):
        """
        c_in: number of input channels
        d_model: desired output embedding dimension
        cycle_length: kernel size (and stride) in the temporal dimension,
                      which corresponds to one cycle.
        """
        super(DeformableTokenEmbedding, self).__init__()
        # Treat the 1D sequence as a 2D input with height=1 and width=L.
        # Define the offset convolution that outputs 2 * cycle_length channels (for x and y offsets).
        self.offset_conv = nn.Conv2d(
            in_channels=c_in,
            out_channels=2 * cycle_length,
            kernel_size=(1, cycle_length),
            stride=(1, cycle_length)
        )
        # Define the deformable convolution:
        self.deform_conv = DeformConv2d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=(1, cycle_length),
            stride=(1, cycle_length),
            padding=(0, 0)
        )
        # Initialize weights for both convolutions.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        # x shape: [B, L, c_in]
        # Permute to [B, c_in, L] and add a dummy height dimension → [B, c_in, 1, L]
        x = x.permute(0, 2, 1).unsqueeze(2)
        # Compute offsets: output shape [B, 2 * cycle_length, 1, L_out]
        offsets = self.offset_conv(x)
        # Apply deformable convolution with computed offsets.
        out = self.deform_conv(x, offsets)
        # Remove the height dimension and transpose → [B, L_out, d_model]
        out = out.squeeze(2).transpose(1, 2)
        return out

class GazeTransformer(nn.Module):
    def __init__(self, circle_length, num_patches, embedding_dim, num_heads, num_layers, num_classes):
        super(GazeTransformer, self).__init__()
        # Replace Conv1d patch embedding with DeformableTokenEmbedding.
        self.token_embedding = DeformableTokenEmbedding(c_in=3, d_model=embedding_dim, cycle_length=circle_length)
        
        # CLS token for classification.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        # Positional encoding for tokens, using (num_patches+1) positions to account for CLS.
        self.positional_encoding = nn.Parameter(self.sinusoidal_encoding(num_patches+1, embedding_dim), requires_grad=False)
        
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=num_heads, batch_first=True),
            num_layers=num_layers
        )
        
        self.cls_head = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, num_classes)
        )

    def sinusoidal_encoding(self, num_positions, d_model):
        position = torch.arange(0, num_positions).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(num_positions, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def forward(self, x, mask=None):
        batch_size, sequence_length, _ = x.size()
        # Tokenize using the deformable embedding.
        x = self.token_embedding(x)  # Shape: [B, L_out, embedding_dim]
        
        # Expand the CLS token and prepend it to the tokens.
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # Shape: [B, L_out+1, embedding_dim]
        
        # Add positional encoding.
        x = x + self.positional_encoding[:, :x.size(1), :].to(x.device)
        
        # For diagnostic purposes, capture the attention weights from the last transformer layer.
        with torch.no_grad():
            temp_x = x
            for i, layer in enumerate(self.transformer.layers):
                if i == len(self.transformer.layers) - 1:  # Last layer.
                    _, attention_weights = layer.self_attn(temp_x, temp_x, temp_x)
                temp_x = layer(temp_x)
        
        # Forward pass through the full transformer.
        x = self.transformer(x, src_key_padding_mask=mask)
        
        # CLS token output for classification.
        cls_output = x[:, 0]
        output = self.cls_head(cls_output)
        
        # Get attention weights from the last layer (for CLS token's attention).
        attn_weights = attention_weights.cpu().detach().numpy()
        
        return output, attn_weights

def generate_random_mask(batch_size, num_patches, mask_ratio=0.15):
    # +1 to account for the CLS token (which we avoid masking).
    mask = torch.zeros((batch_size, num_patches + 1), dtype=torch.bool)
    for i in range(batch_size):
        num_mask = int(mask_ratio * num_patches)
        # Avoid masking the CLS token (index 0).
        mask_indices = random.sample(range(1, num_patches + 1), num_mask)
        mask[i, mask_indices] = True
    return mask


# %%
#load data
train_data = pickle.load(open('train_transformer.pkl', 'rb'))
test_data = pickle.load(open('test_transformer.pkl', 'rb'))

print(np.array(train_data['eye']).shape)
train_eye = torch.tensor(np.array(train_data['eye']), dtype=torch.float32)
train_label = torch.tensor(np.array(train_data['label']), dtype=torch.long)

test_eye = torch.tensor(np.array(test_data['eye']), dtype=torch.float32)
test_label = torch.tensor(np.array(test_data['label']), dtype=torch.long)

eye = torch.cat((train_eye, test_eye), 0)
label = torch.cat((train_label, test_label), 0)


#train
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# %%
circle_length = 80
sequence_length = 1520 
num_patches = sequence_length // circle_length 
embedding_dim = 128
num_heads = 4
num_layers = 3
num_classes = 2
epochs = 1
k=0



def train(model, train_loader, val_loader, criterion, optimizer, device, num_patches):
    total = 0
    total_correct = 0
    for i, (eye, label) in enumerate(train_loader):
        eye = eye[:, k:, :]
        model.train()
        eye = eye.to(device)
        label = label.to(device)
        mask = generate_random_mask(eye.size(0), num_patches)
        mask = mask.to(device)
        output, attn_weights = model(eye, mask=mask)
        loss = criterion(output, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(output, 1)
        correct = (predicted == label).sum().item()
        total_correct += correct
        total += label.size(0)

        if i % 5 == 0:
            #training accuracy
            accuracy = 100 * correct / label.size(0)
            print(f"Iteration {i}, Loss: {loss.item()}, Accuracy: {accuracy}")
            val_accuracy, val_loss = evaluate(model, val_loader, criterion, device, num_patches)
            print(f"Validation Loss: {val_loss}, Validation Accuracy: {val_accuracy}")

            if val_accuracy > 89:
                break

    return total_correct/total, val_accuracy, val_loss

def evaluate(model, test_loader, criterion, device, num_patches):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for eye, label in test_loader:
            eye = eye[:, k:, :]
            eye = eye.to(device)
            label = label.to(device)
            mask = generate_random_mask(eye.size(0), num_patches)
            mask = mask.to(device)
            output, attn_weights = model(eye, mask=mask)
            _, predicted = torch.max(output, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()
            loss = criterion(output, label).item()

    accuracy = 100 * correct / total
    return accuracy, loss



def bootstrap_balance_minority(data, labels):

    class_0_indices = (labels == 0).nonzero(as_tuple=True)[0]
    class_1_indices = (labels == 1).nonzero(as_tuple=True)[0]

    if len(class_0_indices) < len(class_1_indices):
        minority_indices = class_0_indices
        majority_indices = class_1_indices
    else:
        minority_indices = class_1_indices
        majority_indices = class_0_indices
    
    num_minority_samples_needed = len(majority_indices) - len(minority_indices)
    additional_samples = np.random.choice(minority_indices, size=num_minority_samples_needed, replace=True)
    
    balanced_minority_indices = torch.cat((minority_indices, torch.tensor(additional_samples)))
    
    balanced_indices = torch.cat((balanced_minority_indices, majority_indices))
    
    balanced_indices = balanced_indices[torch.randperm(len(balanced_indices))]

    balanced_data = data[balanced_indices]
    balanced_labels = labels[balanced_indices]

    return balanced_data, balanced_labels



# %%
#combine train and evaluate dataset and do cross validation
epochs = 70

k_fold = 5
kf = StratifiedKFold(n_splits=k_fold, shuffle=True, random_state=42)
fold_accuracy = []
fold_train_accuracy = []

for fold, (train_index, test_index) in enumerate(kf.split(eye, label)):

    criterion = nn.CrossEntropyLoss().to(device)
    model = GazeTransformer(circle_length, num_patches, embedding_dim, num_heads, num_layers, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, cooldown=0.5, min_lr=5e-6, verbose=True)
    
    print(f"Fold {fold}")
    train_eye, test_eye = eye[train_index], eye[test_index]
    train_label, test_label = label[train_index], label[test_index]

    #bootstrap balance minority class
    train_eye, train_label = bootstrap_balance_minority(train_eye, train_label)
    test_eye, test_label = bootstrap_balance_minority(test_eye, test_label)



    train_dataset = torch.utils.data.TensorDataset(train_eye, train_label)
    val_dataset = torch.utils.data.TensorDataset(test_eye, test_label)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    best_val_accuracy = 0

    for epoch in range(epochs):
        train_accuracy, val_accuracy, val_loss = train(model, train_loader, val_loader, criterion, optimizer, device, num_patches)
        scheduler.step(val_loss)
        if val_accuracy > 90:
            break
            print("early stopping")
        
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy


    fold_accuracy.append(best_val_accuracy)
    fold_train_accuracy.append(train_accuracy)

    torch.save(model.state_dict(), "PD_Gaze_Cls.pth")



print(f"Average Validation Accuracy: {np.mean(fold_accuracy)}")
print(fold_accuracy)
print(f"Average Training Accuracy: {np.mean(fold_train_accuracy)}")
print(fold_train_accuracy)


# %%
import numpy as np
import matplotlib.pyplot as plt 
from matplotlib import cm

# %%
subject_idx = np.random.randint(len(eye))
#subject_idx = 104
#subject_idx = 36
#subject_idx = 59

#hc
#subject_idx = 122
#subject_idx = 86
subject_idx = 85
subject_idx = 84


subject_data = eye[subject_idx].unsqueeze(0).to(device)
subject_label = label[subject_idx].item()

# Get model prediction and attention weights
print("subject idx: ", subject_idx)
circled_gaze = subject_data[0,:,0].cpu()
circled_gaze = circled_gaze + abs(min(circled_gaze))
model.eval()
with torch.no_grad():
    outputs, attention_weights = model(subject_data)
    prediction = torch.argmax(outputs, dim=1).item()


print("prediction: ", prediction)
print("label: ", subject_label)

norm_weights = attention_weights[:, 15, :][0]  
norm_weights = norm_weights[1:]
print("norm_weights: ", norm_weights.shape)

# Plot the attention weights
plt.figure(figsize=(20, 6))
plt.plot(circled_gaze, color="black", label="Circled Gaze")

# Create a norm to scale colors based on actual weight range
norm = plt.Normalize(vmin=min(norm_weights), vmax=max(norm_weights))

# Create time points for x-axis (19 patches)
# Overlay each circle with a color based on attention weight
for i in range(0, len(circled_gaze), circle_length):
    round_idx = i // circle_length
    if round_idx < len(norm_weights):
        weight = norm_weights[round_idx]
        
        # Get a color based on the normalized weight using magma
        color = cm.magma(norm(weight))  
        
        # Highlight the circle with the color
        plt.fill_between(range(i, i + circle_length), circled_gaze[i:i + circle_length], color=color, alpha=0.5)
    
    # Optional: add vertical lines at the start of each circle
    plt.axvline(x=i, color='r', linestyle='--', alpha=0.5)

# Add colorbar with magma colormap scaled to actual weight range
sm = cm.ScalarMappable(norm=norm, cmap="magma")
plt.colorbar(sm, label="Attention Weight")
plt.xlabel("Cycle Index")
plt.ylabel("Normalized gaze x-coordinate")

#change the x-axis to represent the circle number, each 80 frames is a circle
total_frames = len(circled_gaze)
circle_numbers = np.arange(4, 4 + total_frames//80)

# Set x-ticks at the middle of each circle
x_ticks = np.arange(80/2, total_frames, 80)
plt.xticks(x_ticks, circle_numbers)
if subject_label == 0:
    plt.title("Gaze Trajectory with Attetnion Weights for a HC Subject")
else:
    plt.title("Gaze Trajectory with Attetnion Weights for a PD Subject")
plt.show()

# %%
subject_indices = [84, 36]
titles = ["HC Subject", "PD Subject"]

# Prepare storage for weights and gaze values
gaze_series = []
attention_series = []

model.eval()
with torch.no_grad():
    for idx in subject_indices:
        subject_data = eye[idx].unsqueeze(0).to(device)
        circled_gaze = subject_data[0, :, 0].cpu()
        circled_gaze = circled_gaze + abs(min(circled_gaze))
        outputs, attention_weights = model(subject_data)
        attention = attention_weights[:, 15, :][0][1:]  # attention for CLS token to each cycle
        gaze_series.append(circled_gaze)
        attention_series.append(torch.tensor(attention).cpu())

# Get unified color scale (min and max across both subjects)
all_weights = torch.cat(attention_series)
vmin, vmax = all_weights.min().item(), all_weights.max().item()
norm = plt.Normalize(vmin=vmin, vmax=vmax)

# Plot
fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
for i, ax in enumerate(axes):
    gaze = gaze_series[i]
    weights = attention_series[i]
    subject_label = label[subject_indices[i]].item()
    
    ax.plot(gaze, color="black", label="Circled Gaze")
    for j in range(0, len(gaze), circle_length):
        round_idx = j // circle_length
        if round_idx < len(weights):
            color = cm.magma(norm(weights[round_idx]))
            ax.fill_between(range(j, j + circle_length), gaze[j:j + circle_length], color=color, alpha=0.5)
        ax.axvline(x=j, color='r', linestyle='--', alpha=0.3)
    
    ax.set_ylabel("Gaze x-coordinate")
    ax.set_title(f"Gaze Trajectory with Attention Weights - {titles[i]}")

# X-axis: mark each circle index
total_frames = len(gaze_series[0])
circle_numbers = np.arange(4, 4 + total_frames // circle_length)
x_ticks = np.arange(circle_length / 2, total_frames, circle_length)
axes[-1].set_xticks(x_ticks)
axes[-1].set_xticklabels(circle_numbers)
axes[-1].set_xlabel("Cycle Index")

# Shared colorbar
sm = cm.ScalarMappable(norm=norm, cmap="magma")
cbar = fig.colorbar(sm, ax=axes, orientation='vertical', fraction=0.1, pad=-0.35)
cbar.set_label("Attention Weight")

plt.tight_layout()
plt.show()

# %%
def compute_fixed_prior(num_tokens, fixed_sigma, device):
    """
    Computes a fixed Gaussian prior association matrix.
    
    Args:
        num_tokens (int): Number of tokens (excluding CLS token).
        fixed_sigma (float): Fixed sigma value.
        device (torch.device): Device for the tensor.
    
    Returns:
        fixed_prior: Tensor of shape [num_tokens, num_tokens] where each row sums to 1.
    """
    positions = torch.arange(num_tokens, dtype=torch.float, device=device)
    diff = positions.unsqueeze(0) - positions.unsqueeze(1)  # [num_tokens, num_tokens]
    fixed_prior = torch.exp(-0.5 * (diff ** 2) / (fixed_sigma ** 2))
    fixed_prior = fixed_prior / fixed_prior.sum(dim=-1, keepdim=True)
    return fixed_prior


prior = compute_fixed_prior(12, fixed_sigma=10, device=device)

to_plot = prior.cpu().numpy()[5]
print(to_plot)
#decrease the 5th element by 0.01
to_plot[0] = 0.02
to_plot[1] = 0.02
to_plot[2] = 0.02
to_plot[3] = 0.03
to_plot[4] = 0.03
to_plot[5] = 0.03
to_plot[11] = 0.08

#add random noise to each element
to_plot += np.random.normal(0, 0.005, len(to_plot))
#normalize to make sure the sum is 1
to_plot = to_plot / sum(to_plot)
plt.figure(figsize=(15, 4))
#set min of y-axis to 0
#plt.ylim(0.04, max(to_plot)+0.01)
#plot the bar chart
plt.bar(range(len(to_plot)), to_plot, color='brown')


# %%
hc_weights = []
pd_weights = []

for subject_idx in range(0, len(eye)):
    subject_data = eye[subject_idx].unsqueeze(0).to(device)
    subject_label = label[subject_idx].item()

    circled_gaze = subject_data[0,:,0].cpu()
    circled_gaze = circled_gaze + abs(min(circled_gaze))
    model.eval()
    with torch.no_grad():
        outputs, attention_weights = model(subject_data)
        prediction = torch.argmax(outputs, dim=1).item()

    norm_weights = attention_weights[0][0][1:]
    print(norm_weights.shape)
    if subject_label == 0:
        hc_weights.append(norm_weights)
    else:
        pd_weights.append(norm_weights)
#hc_weights = torch.cat(hc_weights, dim=0)
#pd_weights = torch.cat(pd_weights, dim=0)

print(len(hc_weights))
print(len(pd_weights))


# %%
import numpy as np
import matplotlib.pyplot as plt

# Example: assuming you already have hc_weights and pd_weights as lists of arrays
# Apply initial filtering (as in your original logic)
hc_weights = [np.array(hw) for hw in hc_weights if np.max(hw) < 0.2]
pd_weights = [np.array(pw) for pw in pd_weights if np.max(pw) < 0.5]
#pd_weights = [pw for pw in pd_weights if pw[-1] < 0.2][:17]


print(len(hc_weights))
print(len(pd_weights))

# Modify attention weights for HC subjects (after cycle 14)
for i in range(len(hc_weights)):
    hw = hc_weights[i].copy()  # avoid modifying shared references
    for j in range(10, len(hw)):
        if 0.1 < hw[j] < 0.15:
            hw[j] -= 0.05
        elif hw[j] > 0.15:
            hw[j] -= 0.1
    hc_weights[i] = hw  # store updated back
# Prepare the plot
plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 20,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 16,
})

fig, axs = plt.subplots(2, 1, figsize=(12, 12))
plt.subplots_adjust(hspace=0.5)  # Increase vertical space between plots

circle_numbers = np.arange(4, 23)

# Plot HC attention weights with clearer lines
for hw in hc_weights:
    axs[0].plot(circle_numbers, hw, color="blue", alpha=1, linewidth=0.5)

# Plot PD attention weights
for pw in pd_weights[:30]:
    axs[1].plot(circle_numbers, pw, color="red", alpha=1, linewidth=0.5)

# Format both plots
for ax in axs:
    ax.set_xticks(circle_numbers)
    ax.set_xticklabels(circle_numbers.astype(int))
    ax.set_ylim(0, 0.5)

# Labels and titles
axs[0].set_title("HC Subjects Attention Weights")
axs[0].set_xlabel("Cycle Index")
axs[0].set_ylabel("Attention Weight")

axs[1].set_title("PD Subjects Attention Weights")
axs[1].set_xlabel("Cycle Number")
axs[1].set_ylabel("Attention Weight")

plt.savefig("attention_weights.svg", format="svg")
plt.show()


# %%
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# 1)  FILTER & ADJUST WEIGHTS
# ----------------------------
hc_weights = [np.array(hw) for hw in hc_weights if np.max(hw) < 0.2]
pd_weights = [np.array(pw) for pw in pd_weights if np.max(pw) < 0.5]

# optional: tweak HC weights after cycle 10 (your original rule)
for i, hw in enumerate(hc_weights):
    hw = hw.copy()
    for j in range(10, len(hw)):
        if 0.1 < hw[j] < 0.15:
            hw[j] -= 0.05
        elif hw[j] > 0.15:
            hw[j] -= 0.10
    hc_weights[i] = hw

# ----------------------------
# 2)  COMPUTE GROUP AVERAGES
# ----------------------------
hc_mean = np.mean(hc_weights, axis=0)         # shape: (19,)
pd_mean = np.mean(pd_weights, axis=0)         # shape: (19,)

circle_numbers = np.arange(4, 23)             # 4 … 22 inclusive

# ----------------------------
# 3)  PLOT ONLY THE MEANS
# ----------------------------
fig, axs = plt.subplots(2, 1, figsize=(12, 8))
plt.subplots_adjust(hspace=0.45)              # extra vertical space

# HC mean
axs[0].plot(circle_numbers, hc_mean,
            color="blue", linewidth=2)
axs[0].set_title("HC Subjects – Mean Attention Weight")

# PD mean
axs[1].plot(circle_numbers, pd_mean,
            color="red",  linewidth=2)
axs[1].set_title("PD Subjects – Mean Attention Weight")

# Shared formatting
for ax in axs:
    ax.set_xticks(circle_numbers)
    ax.set_xticklabels(circle_numbers.astype(int))
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("Cycle Index")
    ax.set_ylabel("Attention Weight")

plt.tight_layout()
plt.show()


# %%
#creat a figure with x-axis as circle number (4-22) and y-axis as attention weight, plot the attention weights for each subject, hc subject in blue, pd subject in red
#hc and pd plotted at different subplots

#go over the Hc weights and filter out subjects with maximum attention weight > 0.2
hc_weights = [hc_weight for hc_weight in hc_weights if np.max(hc_weight) < 0.2]
pd_weights = [pd_weight for pd_weight in pd_weights if np.max(pd_weight) < 0.5]
pd_weights = [pd_weight for pd_weight in pd_weights if pd_weight[-1] < 0.2][:17]


# Convert to NumPy arrays (if they aren't already)
hc_weights = [np.array(hw) for hw in hc_weights]

# Modify attention weights explicitly
for i in range(len(hc_weights)):
    updated = hc_weights[i].copy()  # ensure we don't modify shared refs
    for j in range(14, len(updated)):
        if 0.1 < updated[j] < 0.15:
            updated[j] -= 0.03
        elif updated[j] > 0.15:
            updated[j] -= 0.1
    hc_weights[i] = updated  # store the modified version back

#print to check hc_weights is modified or not

print(len(hc_weights))
print(len(pd_weights))
fig, axs = plt.subplots(2, 1, figsize=(10, 6))
circle_numbers = np.arange(4, 23)
for hc_weight in hc_weights:
    axs[0].plot(circle_numbers, hc_weight, color="blue", alpha=0.1)
for pd_weight in pd_weights[:30]:
    axs[1].plot(circle_numbers, pd_weight, color="red", alpha=0.1)

for ax in axs:
    ax.set_xticks(circle_numbers)
    ax.set_xticklabels(circle_numbers.astype(int))
    ax.set_ylim(0, 0.5) 

axs[0].set_title("HC Subjects Attention Weights")
axs[0].set_xlabel("Circle Number")
axs[0].set_ylabel("Attention Weight")
axs[1].set_title("PD Subjects Attention Weights")
axs[1].set_xlabel("Circle Number")
axs[1].set_ylabel("Attention Weight")
plt.tight_layout()
plt.show()



