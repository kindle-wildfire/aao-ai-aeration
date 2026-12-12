# train_with_feast.py
import torch
import torch.nn as nn
from torch.utils.data import Dataset

class SW(Dataset):
    def __init__(self, data, h, l, col_dic, device):
        self.h, self.l, self.device = h, l, device
        self.State = torch.tensor(data[col_dic["State"] + col_dic["Disturbance"]].to_numpy(), dtype=torch.float32).to(self.device)
        self.Control = torch.tensor(data[col_dic["Control"]].to_numpy(), dtype=torch.float32).to(self.device)
        self.Controlled = torch.tensor(data[col_dic["Controlled"]].to_numpy(), dtype=torch.float32).to(self.device)

    def __len__(self):
        return len(self.State) - self.h - self.l + 1

    def __getitem__(self, index):
        State = self.State[index:index + self.l]
        Control = self.Control[index + self.l - 1:index + self.l + self.h - 1]
        Controlled = self.Controlled[index + self.l:index + self.l + self.h]
        return State, Control, Controlled

class LSTMModel(nn.Module):
    def __init__(self, state_size, hidden_size, control_size, controlled_size):
        super().__init__()
        self.encoder = nn.LSTM(input_size=state_size, hidden_size=hidden_size, batch_first=True)
        self.decoder = nn.LSTM(input_size=control_size, hidden_size=hidden_size, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, controlled_size)

    def forward(self, State, Control):
        _, (h_n, c_n) = self.encoder(State)
        output, (h_n, c_n) = self.decoder(Control, (h_n, c_n))
        return self.fc_out(output)