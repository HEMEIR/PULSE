import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from flcore.clients.clientpulse import clientPULSE
from flcore.servers.serverbase import Server
from threading import Thread


class TemporalTempController(nn.Module):
    """Temporal controller: predicts future proxy accuracy for adjusting routing temperature"""
    def __init__(self, d_model=512, nhead=4, num_layers=2, max_len=10):
        super().__init__()
        self.d_model = d_model
        self.pos_encoder = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # Projection layer: handles input dimension mismatch
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.ReLU()
        )
        # Prediction head: outputs a scalar (future accuracy)
        self.acc_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, 1)
        )

    def predict_acc(self, seq):
        """
        seq: [L, D] time series, L is window length
        Returns predicted next-step accuracy (scalar)
        """
        seq = seq.unsqueeze(0)                     # [1, L, D]
        input_dim = seq.size(-1)
        
        if input_dim < self.d_model:
            padding = torch.zeros(seq.size(0), seq.size(1), self.d_model - input_dim, device=seq.device)
            seq = torch.cat([seq, padding], dim=-1)
        elif input_dim > self.d_model:
            seq = seq[:, :, :self.d_model]
        
        pos_enc = self.pos_encoder[:, :seq.size(1), :]
        seq = seq + pos_enc
        seq = self.proj(seq)
        out = self.transformer(seq)                # [1, L, D]
        last = out[:, -1, :]                       # Take last time step feature
        pred = self.acc_predictor(last).squeeze(0) # scalar
        return pred


class PULSE(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_slow_clients()
        self.set_clients(clientPULSE)

        self.centers = []              # Still kept for temporal prediction

        # Time series buffers
        self.c_buffer = []
        self.acc_buffer = []
        self.max_seq_len = getattr(args, 'temporal_window', 5)
        self.buffer_len = self.max_seq_len + 1

        self.d_model = getattr(args, 'feature_dim', 512)
        self.temporal_controller = None
        self.optimizer_temporal = None
        self.beta = 1.0

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating PULSE server (data-free evaluation).")
        self.Budget = []
    
    def _detect_feature_dim(self):
        """Automatically detect feature dimension from client models"""
        for client in self.clients:
            if hasattr(client.model, 'fc'):
                self.d_model = client.model.fc.in_features
                print(f"Auto-detected feature dimension: {self.d_model}")
                break
            elif hasattr(client.model, 'classifier'):
                for module in client.model.classifier:
                    if isinstance(module, nn.Linear):
                        self.d_model = module.in_features
                        print(f"Auto-detected feature dimension: {self.d_model}")
                        break
                if self.d_model != 512:
                    break
            elif hasattr(client.model, 'head'):
                if hasattr(client.model.head, 'in_features'):
                    self.d_model = client.model.head.in_features
                    print(f"Auto-detected feature dimension: {self.d_model}")
                    break
        
        if self.temporal_controller is None:
            self.temporal_controller = TemporalTempController(
                d_model=self.d_model,
                nhead=min(4, self.d_model // 64),
                num_layers=2,
                max_len=self.max_seq_len
            ).to(self.device)
            self.optimizer_temporal = torch.optim.Adam(
                self.temporal_controller.parameters(), lr=getattr(self.args, 'temporal_lr', 1e-4)
            )

    def print_proxy_acc(self, round_num):
        """Print proxy accuracy information (called after aggregation)"""
        proxy_acc = self.proxy_acc_history[-1] if self.proxy_acc_history else 0.0
        print(f"PULSE Proxy Global Accuracy: {proxy_acc:.4f}")
        
        with open(f"{self.algorithm}-{self.dataset}.txt", "a") as f:
            f.write(f"PULSE Proxy Global Accuracy: {proxy_acc:.4f}\n")

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            
            if i == 0 and self.temporal_controller is None:
                self._detect_feature_dim()
            self.selected_clients = self.select_clients()
            
            download_size = self._get_model_size_bytes(self.global_model) * len(self.selected_clients)

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}------------\n")
                # Call parent's evaluate method to assess local and global accuracy
                super().evaluate(i)

            if i < self.global_rounds:
                self.send_models()

                client_start = time.time()
                for client in self.selected_clients:
                    client.train()
                client_time = time.time() - client_start

                server_start = time.time()
                self.receive_models()
                if self.dlg_eval and i % self.dlg_gap == 0:
                    self.call_dlg(i)

                self.aggregate_parameters()

                # Print proxy_acc after aggregation
                if i % self.eval_gap == 0:
                    self.print_proxy_acc(i)

                if len(self.c_buffer) >= self.buffer_len and len(self.acc_buffer) >= self.buffer_len:
                    self.update_beta()
                server_time = time.time() - server_start
                
                upload_size = self._get_model_size_bytes(self.global_model) * len(self.uploaded_models)
                
                self._update_stats(server_time, client_time, upload_size, download_size)

            self.Budget.append(time.time() - s_t)

            if self.auto_break and self.check_done(acc_lss=[self.proxy_acc_history], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        best_global = max(self.rs_test_acc) if self.rs_test_acc else 0
        best_local = max(self.rs_test_acc_local) if hasattr(self, 'rs_test_acc_local') else 0
        best_global_test = max(self.rs_test_acc_global) if hasattr(self, 'rs_test_acc_global') else 0
        best_proxy_acc = max(self.proxy_acc_history) if hasattr(self, 'proxy_acc_history') and self.proxy_acc_history else 0
        print(f"Best local model accuracy on local test sets: {best_local}")
        print(f"Best global model accuracy on global test set: {best_global}")
        print(f"Best proxy global accuracy: {best_proxy_acc}")
        print(f"Best global test accuracy: {best_global_test}")
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:]) / len(self.Budget[1:]))

        self._save_statistics()

        import os
        result_filename = f"{self.algorithm}-{self.dataset}-result.txt"
        result_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), result_filename)
        with open(result_path, 'w') as f:
            f.write(f"Best local model accuracy on local test sets: {best_local}\n")
            f.write(f"Best global model accuracy on global test set: {best_global}\n")
            f.write(f"Best proxy global accuracy: {best_proxy_acc}\n")
            f.write(f"Best global test accuracy: {best_global_test}\n")
        print(f"\nResults saved to {result_path}")


    def aggregate_parameters(self):
        assert len(self.selected_clients) > 0

        models = []          # Complete model state_dict
        centers = []         # Client representations
        samples = []         # Training sample counts
        raw_accs = []        # Pre-training accuracies

        for client in self.selected_clients:
            samples.append(client.train_samples)
            raw_accs.append(client.proxy_acc)
            models.append(client.model.state_dict())
            if client.representation is not None:
                centers.append(client.representation.to(self.device))

        total_samples = sum(samples)

        # ---- Compute dynamic weights (introducing beta) ----
        avg_raw_acc = sum(raw_accs) / len(raw_accs) if raw_accs else 0.0
        dynamic_weights = []
        for s, acc in zip(samples, raw_accs):
            w = s * (1 + self.beta * (acc - avg_raw_acc))
            dynamic_weights.append(max(0.01, w))
        total_dw = sum(dynamic_weights)
        norm_weights = [w / total_dw for w in dynamic_weights]

        # ---- 1. Weighted average of complete models ----
        avg_state = {}
        for key in models[0].keys():
            avg_state[key] = sum([models[i][key] * norm_weights[i]
                                  for i in range(len(models))])
        self.global_model.load_state_dict(avg_state)

        # ---- 2. Store client representations (for temporal prediction) ----
        if centers:
            self.centers = torch.stack(centers).detach()
            c_t = self.centers.mean(dim=0)
            if len(self.c_buffer) >= self.buffer_len:
                self.c_buffer.pop(0)
            self.c_buffer.append(c_t.clone().detach())
        else:
            self.centers = torch.empty(0, self.d_model).to(self.device)

        # ---- 3. Compute proxy accuracy ----
        local_accs_weighted = [raw_accs[i] * samples[i] for i in range(len(raw_accs))]
        proxy_acc = sum(local_accs_weighted) / total_samples if total_samples > 0 else 0.0
        if len(self.acc_buffer) >= self.buffer_len:
            self.acc_buffer.pop(0)
        self.acc_buffer.append(proxy_acc)

        if not hasattr(self, 'proxy_acc_history'):
            self.proxy_acc_history = []
        self.proxy_acc_history.append(proxy_acc)

    def update_beta(self):
        """Train temporal controller and derive beta from predicted accuracy"""
        # Prepare training samples: use recent max_seq_len representations to predict next accuracy
        seq_all = torch.stack(self.c_buffer[-self.buffer_len:]).to(self.device)       # [M+1, D]
        acc_all = torch.tensor(self.acc_buffer[-self.buffer_len:], device=self.device) # [M+1]

        input_seq = seq_all[:-1]          # [M, D]
        target_acc = acc_all[-1]          # scalar

        # ---- Train Temporal Controller ----
        self.temporal_controller.train()
        pred = self.temporal_controller.predict_acc(input_seq)
        loss = F.mse_loss(pred, target_acc)
        self.optimizer_temporal.zero_grad()
        loss.backward()
        self.optimizer_temporal.step()

        # ---- Inference: predict future accuracy using recent max_seq_len representations, adjust beta ----
        self.temporal_controller.eval()
        with torch.no_grad():
            recent_seq = torch.stack(self.c_buffer[-self.max_seq_len:]).to(self.device)
            pred_next_acc = self.temporal_controller.predict_acc(recent_seq)

        current_acc = self.acc_buffer[-1]
        # Adjust temperature based on prediction trend: expected accuracy decrease -> decrease beta (more focused); increase -> increase beta (more exploratory)
        delta = pred_next_acc - current_acc
        self.beta = 1.0 + delta * 5.0        # Coefficient 5.0 is a tunable hyperparameter
        self.beta = max(0.1, min(2.0, self.beta))

    