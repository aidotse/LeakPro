#
# Copyright 2023-2026 Lindholmen Science Park AB
# SPDX-License-Identifier: Apache-2.0
#

# This code is inspired by the following repository:
# https://github.com/ndb796/CelebA-HQ-Face-Identity-and-Attributes-Recognition-PyTorch/blob/main/Facial_Identity_Classification_Test_with_CelebA_HQ.ipynb

from torch import nn, no_grad, optim

from leakpro.utils.device import get_device, mark_step
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from leakpro import LeakPro
from leakpro.schemas import EvalOutput, TrainingOutput


class ResNet18(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.model = resnet18(weights = ResNet18_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.init_params = {"num_classes": num_classes}

    def forward(self, x):
        return self.model(x)

def evaluate(model, loader, criterion, device):
    model.eval()
    loss, acc = 0, 0
    with no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            target = target.view(-1) 
            output = model(data)
            mark_step(device)
            loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            acc += pred.eq(target).sum().item()
        loss /= len(loader)
        acc = float(acc) / len(loader.dataset)
    return loss, acc

def create_trained_model_and_metadata(model,
                                      train_loader,
                                      test_loader,
                                      train_config):
    lr = train_config["train"]["learning_rate"]
    momentum = train_config["train"]["momentum"]
    epochs = train_config["train"]["epochs"]
    weight_decay = train_config["train"]["weight_decay"]

    device_name = get_device()
    model.to(device_name)
    model.train()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    train_losses, train_accuracies = [], []
    test_losses, test_accuracies = [], []

    for e in tqdm(range(epochs), desc="Training Progress"):
        model.train()
        train_acc, train_loss = 0.0, 0.0

        for data, target in train_loader:
            data, target = data.to(device_name, non_blocking=True), target.to(device_name, non_blocking=True)
            target = target.view(-1)
            optimizer.zero_grad()
            output = model(data)

            loss = criterion(output, target)
            pred = output.argmax(dim=1)  # for multi-class classification
            train_acc += pred.eq(target).sum().item()

            loss.backward()
            optimizer.step()
            mark_step(device_name)
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_acc /= len(train_loader.dataset)

        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        test_loss, test_acc = evaluate(model, test_loader, criterion, device_name)
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)

    # Move the model back to the CPU
    model.to("cpu")

    log_dir = train_config["run"]["log_dir"]
    # Weights as a state dict (<log_dir>/target_model.pt), metadata as JSON (<log_dir>/model_metadata.json).
    LeakPro.save_target_model(model, log_dir)

    meta_data = LeakPro.make_mia_metadata(
        train_result=TrainingOutput(model=model, metrics=EvalOutput(accuracy=train_acc, loss=train_loss)),
        optimizer=optimizer,
        loss_fn=criterion,
        dataloader=train_loader,
        test_result=EvalOutput(accuracy=test_acc, loss=test_loss),
        epochs=epochs,
        train_indices=train_loader.dataset.indices,
        test_indices=test_loader.dataset.indices,
        dataset_name=train_config["data"]["dataset"],
    )
    LeakPro.save_mia_metadata(meta_data, log_dir)

    return train_accuracies, train_losses, test_accuracies, test_losses
