import copy
import torch
import numpy as np
import time
from torch.utils.data import DataLoader
from utils.data_utils import read_client_data
from flcore.clients.clientbase import Client


class clientPULSE(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.representation = None
        self.proxy_acc = 0.0
        self.args = args
        self._cached_feat_dim = None

    def _get_feature_dim(self):
        """Dynamically get feature vector dimension based on model base output"""
        if self._cached_feat_dim is not None:
            return self._cached_feat_dim
        try:
            dummy = torch.randn(1, 3, 32, 32).to(self.device)
            self.model.eval()
            with torch.no_grad():
                if hasattr(self.model, 'base'):
                    feat = self.model.base(dummy)
                elif hasattr(self.model, 'get_features'):
                    feat = self.model.get_features(dummy)
                else:
                    # Cannot determine feature dimension without base or get_features
                    raise AttributeError(
                        f"Client {self.id} Model {type(self.model).__name__} "
                        "must define 'base' attribute or 'get_features' method."
                    )
                if len(feat.shape) > 2:
                    feat = feat.view(feat.size(0), -1)
                self._cached_feat_dim = feat.shape[1]
        except Exception as e:
            print(f"Client {self.id} feature dimension detection failed: {e}")
            self._cached_feat_dim = getattr(self.args, 'feature_dim', 512)
        return self._cached_feat_dim

    def train(self):
        trainloader = self.load_train_data()

        # ---- Compute local proxy accuracy ----
        self.model.eval()
        try:
            test_acc, test_num, _ = self.test_metrics()
            self.proxy_acc = test_acc / test_num if test_num > 0 else 0.0
        except Exception:
            self.proxy_acc = 0.0

        # ---- Local training ----
        self.model.train()
        start_time = time.time()

        max_local_epochs = self.local_epochs
        if self.train_slow:
            max_local_epochs = np.random.randint(1, max_local_epochs // 2)

        for epoch in range(max_local_epochs):
            for i, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))
                output = self.model(x)
                loss = self.loss(output, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        # ---- Compute representation vector (requires model to provide feature extraction interface) ----
        self.model.eval()
        features = []
        with torch.no_grad():
            train_data = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
            eval_loader = DataLoader(train_data, self.batch_size, drop_last=False, shuffle=False)
            for x, y in eval_loader:
                if isinstance(x, list):
                    x = x[0]
                x = x.to(self.device)
                # Model must have base or get_features
                if hasattr(self.model, 'base'):
                    feat = self.model.base(x)
                elif hasattr(self.model, 'get_features'):
                    feat = self.model.get_features(x)
                else:
                    raise AttributeError(
                        f"Client {self.id} Model {type(self.model).__name__} "
                        "must define 'base' attribute (feature extractor) "
                        "or 'get_features' method. PULSE cannot use final logits "
                        "as representations for temporal prediction."
                    )
                # Ensure feature vector is 2D [batch, dim]
                if len(feat.shape) > 2:
                    feat = feat.view(feat.size(0), -1)
                features.append(feat.mean(dim=0))

        if len(features) > 1:
            rep = torch.stack(features).mean(dim=0)
        elif len(features) == 1:
            rep = features[0]
        else:
            feat_dim = self._get_feature_dim()
            rep = torch.zeros(feat_dim)

        self.representation = rep.detach().cpu()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time