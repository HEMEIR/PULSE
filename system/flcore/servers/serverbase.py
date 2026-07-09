import torch
import os
import sys
import numpy as np
import copy
import time
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from utils.data_utils import read_client_data
from utils.dlg import DLG


class Server(object):
    def __init__(self, args, times):
        # Set up the main attributes
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.local_epochs = args.local_epochs
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.few_shot = args.few_shot
        self.algorithm = args.algorithm
        self.time_select = args.time_select
        self.goal = args.goal
        self.time_threthold = args.time_threthold
        self.save_folder_name = args.save_folder_name
        self.top_cnt = args.top_cnt
        self.auto_break = args.auto_break

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_ids = []
        self.uploaded_models = []

        self.rs_test_acc = []
        self.rs_test_auc = []
        self.rs_train_loss = []

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate

        self.dlg_eval = args.dlg_eval
        self.dlg_gap = args.dlg_gap
        self.batch_num_per_client = args.batch_num_per_client

        self.num_new_clients = args.num_new_clients
        self.new_clients = []
        self.eval_new_clients = False
        self.fine_tuning_epoch_new = args.fine_tuning_epoch_new
        
        # Server running time (from receiving models to sending models)
        self.server_total_time = {'num_rounds': 0, 'total_cost': 0.0}
        self.server_start_time = 0.0
        
        # Statistics for all rounds
        self.server_time_stats = {'total': 0.0, 'count': 0}
        self.client_time_stats = {'total': 0.0, 'count': 0}
        self.upload_size_stats = {'total': 0.0, 'count': 0}
        self.download_size_stats = {'total': 0.0, 'count': 0}
        
        # Collect and save global test set during initialization
        self.global_test_set_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), f"global_test_set_{self.dataset}.pth")
        os.makedirs(os.path.dirname(self.global_test_set_path), exist_ok=True)
        self._collect_and_save_global_test_set()

    def _get_model_size_bytes(self, model):
        """Calculate the size of a model in bytes"""
        total_size = 0
        for param in model.parameters():
            total_size += param.numel() * param.element_size()
        return total_size
    
    def _update_stats(self, server_time, client_time, upload_size, download_size):
        """Update statistics for the current round"""
        self.server_time_stats['total'] += server_time
        self.server_time_stats['count'] += 1
        self.client_time_stats['total'] += client_time
        self.client_time_stats['count'] += 1
        self.upload_size_stats['total'] += upload_size
        self.upload_size_stats['count'] += 1
        self.download_size_stats['total'] += download_size
        self.download_size_stats['count'] += 1
    
    def _save_statistics(self):
        """Save statistics to txt file after all rounds"""
        server_avg = self.server_time_stats['total'] / self.server_time_stats['count'] if self.server_time_stats['count'] > 0 else 0
        client_avg = self.client_time_stats['total'] / self.client_time_stats['count'] if self.client_time_stats['count'] > 0 else 0
        upload_avg = self.upload_size_stats['total'] / self.upload_size_stats['count'] if self.upload_size_stats['count'] > 0 else 0
        download_avg = self.download_size_stats['total'] / self.download_size_stats['count'] if self.download_size_stats['count'] > 0 else 0
        
        # Convert bytes to MB for readability
        upload_avg_mb = upload_avg / (1024 * 1024)
        download_avg_mb = download_avg / (1024 * 1024)
        
        stats_content = f"===== {self.algorithm} - {self.dataset} Statistics =====\n"
        stats_content += f"Total rounds: {self.server_time_stats['count']}\n\n"
        stats_content += f"Server Time Statistics:\n"
        stats_content += f"  Average time per round: {server_avg:.4f} seconds\n"
        stats_content += f"  Total time: {self.server_time_stats['total']:.4f} seconds\n\n"
        stats_content += f"Client Time Statistics:\n"
        stats_content += f"  Average time per round: {client_avg:.4f} seconds\n"
        stats_content += f"  Total time: {self.client_time_stats['total']:.4f} seconds\n\n"
        stats_content += f"Upload Size Statistics:\n"
        stats_content += f"  Average size per round: {upload_avg_mb:.4f} MB\n"
        stats_content += f"  Total size: {self.upload_size_stats['total'] / (1024 * 1024):.4f} MB\n\n"
        stats_content += f"Download Size Statistics:\n"
        stats_content += f"  Average size per round: {download_avg_mb:.4f} MB\n"
        stats_content += f"  Total size: {self.download_size_stats['total'] / (1024 * 1024):.4f} MB\n"
        
        stats_path = f"{self.algorithm}-{self.dataset}_stats.txt"
        with open(stats_path, "w") as f:
            f.write(stats_content)
        
        print(f"\nStatistics saved to {stats_path}")
        print(stats_content)
    
    def _collect_and_save_global_test_set(self):
        """
        Collect all clients' test sets and save to a file during initialization
        """
        import os
        from torch.utils.data import ConcatDataset
        from utils.data_utils import read_client_data
        
        # Check if global test set already exists
        if os.path.exists(self.global_test_set_path):
            return
        
        global_test_data = []
        for i in range(self.num_clients):
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            global_test_data.append(test_data)
        
        # Merge all test sets
        global_test_dataset = ConcatDataset(global_test_data)
        
        # Save global test set
        torch.save(global_test_dataset, self.global_test_set_path)


    def set_clients(self, clientObj):
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=train_slow, 
                            send_slow=send_slow)
            self.clients.append(client)

    # random select slow clients
    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(
            self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(
            self.send_slow_rate)

    def select_clients(self):
        if self.random_join_ratio:
            self.current_num_join_clients = np.random.choice(range(self.num_join_clients, self.num_clients+1), 1, replace=False)[0]
        else:
            self.current_num_join_clients = self.num_join_clients
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))

        return selected_clients

    def send_models(self):
        assert (len(self.clients) > 0)

        for client in self.clients:
            start_time = time.time()
            
            client.set_parameters(self.global_model)

            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        assert (len(self.selected_clients) > 0)

        active_clients = random.sample(
            self.selected_clients, int((1-self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_ids = []
        self.uploaded_weights = []
        self.uploaded_models = []
        tot_samples = 0
        for client in active_clients:
            try:
                client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                        client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            except ZeroDivisionError:
                client_time_cost = 0
            if client_time_cost <= self.time_threthold:
                tot_samples += client.train_samples
                self.uploaded_ids.append(client.id)
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model)
        for i, w in enumerate(self.uploaded_weights):
            self.uploaded_weights[i] = w / tot_samples

    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()
            
        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def add_parameters(self, w, client_model):
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def save_global_model(self):
        model_path = os.path.join("models", self.dataset)
        if not os.path.exists(model_path):
            os.makedirs(model_path)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        torch.save(self.global_model, model_path)

    def load_model(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        assert (os.path.exists(model_path))
        self.global_model = torch.load(model_path)

    def model_exists(self):
        model_path = os.path.join("models", self.dataset)
        model_path = os.path.join(model_path, self.algorithm + "_server" + ".pt")
        return os.path.exists(model_path)
    

    def save_item(self, item, item_name):
        if not os.path.exists(self.save_folder_name):
            os.makedirs(self.save_folder_name)
        torch.save(item, os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def load_item(self, item_name):
        return torch.load(os.path.join(self.save_folder_name, "server_" + item_name + ".pt"))

    def test_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            self.fine_tuning_new_clients()
            return self.test_metrics_new_clients()
        
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.clients]

        return ids, num_samples, tot_correct, tot_auc

    def train_metrics(self):
        if self.eval_new_clients and self.num_new_clients > 0:
            return [0], [1], [0]
        
        num_samples = []
        losses = []
        for c in self.clients:
            cl, ns = c.train_metrics()
            num_samples.append(ns)
            losses.append(cl*1.0)

        ids = [c.id for c in self.clients]

        return ids, num_samples, losses

    def get_global_test_loader(self):
        """
        Get global test set loader
        Loads from the saved global test set file
        """
        import os
        from torch.utils.data import DataLoader
        
        # Check if global test set exists
        if not os.path.exists(self.global_test_set_path):
            self._collect_and_save_global_test_set()
        
        # Load global test set with weights_only=False to handle ConcatDataset
        global_test_dataset = torch.load(self.global_test_set_path, weights_only=False)
        
        # Create data loader
        global_test_loader = DataLoader(global_test_dataset, batch_size=self.batch_size, drop_last=False, shuffle=False)
        
        return global_test_loader
    
    def test_model_on_loader(self, model, loader):
        """
        Test model on specified loader
        """
        model.eval()
        test_acc = 0
        test_num = 0

        with torch.no_grad():
            for x, y in loader:
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                output = model(x)
                test_acc += (torch.sum(torch.argmax(output, dim=1) == y)).item()
                test_num += y.shape[0]

        return test_acc, test_num
    
    # evaluate selected clients
    def evaluate(self, round_num=None, acc=None, loss=None):
        """
        Evaluate local models and global model
        Evaluate from two aspects:
        1. Average accuracy of each local model tested on its local test set
        2. Accuracy of the global model tested on the global test set
        """
        # Print round header
        if round_num is not None:
            print(f"\n-------------Round number: {round_num}------------\n")
            # Save round header to file
            contents = f"-------------Round number: {round_num}------------\n"
            with open(f"{self.algorithm}-{self.dataset}.txt", "a") as f:
                f.write(contents)

        # Evaluate local models on local test sets
        local_models_local_avg_acc = self.evaluate_local_models(round_num)
        # Evaluate global model on global test set
        global_model_test_acc = self.evaluate_global_model(round_num)

        # Record accuracies
        if acc == None:
            self.rs_test_acc.append(global_model_test_acc)
            # Record average accuracy of local models on local test sets
            if not hasattr(self, 'rs_test_acc_local'):
                self.rs_test_acc_local = []
            self.rs_test_acc_local.append(local_models_local_avg_acc)
        else:
            acc.append(global_model_test_acc)

        # Add separator after evaluation
        if round_num is not None:
            with open(f"{self.algorithm}-{self.dataset}.txt", "a") as f:
                f.write('\n\n\n')
    
    def evaluate_local_models(self, round_num=None):
        """
        Evaluate average accuracy of local models on their local test sets
        """
        local_models_local_accs = []
        local_models_local_nums = []

        if hasattr(self, 'selected_clients') and self.selected_clients:
            for client in self.selected_clients:
                # Local model accuracy on local test set
                local_acc, local_num, _ = client.test_metrics()
                local_models_local_accs.append(local_acc)
                local_models_local_nums.append(local_num)

        # Calculate average accuracy
        local_models_local_avg_acc = sum(local_models_local_accs) / sum(local_models_local_nums) if local_models_local_nums else 0
        
        # Print results
        print(f"Local models average accuracy on local test sets: {local_models_local_avg_acc:.4f}")
        
        # Save results to file
        if round_num is not None:
            contents = f"Local models average accuracy on local test sets: {local_models_local_avg_acc:.4f}\n"
            with open(f"{self.algorithm}-{self.dataset}.txt", "a") as f:
                f.write(contents)
        
        return local_models_local_avg_acc
    
    def evaluate_global_model(self, round_num=None):
        """
        Evaluate global model accuracy on global test set
        """
        global_test_loader = self.get_global_test_loader()
        global_model_acc, global_model_num = self.test_model_on_loader(self.global_model, global_test_loader)
        global_model_test_acc = global_model_acc / global_model_num if global_model_num > 0 else 0
        
        # Print results
        print(f"Global model accuracy on global test set: {global_model_test_acc:.4f}")
        
        # Save results to file
        if round_num is not None:
            contents = f"Global model accuracy on global test set: {global_model_test_acc:.4f}\n"
            with open(f"{self.algorithm}-{self.dataset}.txt", "a") as f:
                f.write(contents)
        
        return global_model_test_acc
    
    def evaluate_local_models_global(self, round_num=None):
        """
        Evaluate average accuracy of local models on global test set
        """
        global_test_loader = self.get_global_test_loader()
        local_models_global_accs = []
        local_models_global_nums = []

        if hasattr(self, 'selected_clients') and self.selected_clients:
            for client in self.selected_clients:
                # Local model accuracy on global test set
                local_model_acc, local_model_num = self.test_model_on_loader(client.model, global_test_loader)
                local_models_global_accs.append(local_model_acc)
                local_models_global_nums.append(local_model_num)

        # Calculate average accuracy
        total_acc = sum(local_models_global_accs)
        total_num = sum(local_models_global_nums)
        local_models_global_avg_acc = total_acc / total_num if total_num > 0 else 0
        
        # Print results
        print(f"Local models average accuracy on global test set: {local_models_global_avg_acc:.4f}")
        
        # Save results to file
        if round_num is not None:
            contents = f"Local models average accuracy on global test set: {local_models_global_avg_acc:.4f}\n"
            with open(f"{self.algorithm}-{self.dataset}.txt", "a") as f:
                f.write(contents)
        
        return local_models_global_avg_acc

    def print_(self, test_acc, test_auc, train_loss):
        print("Average Test Accuracy: {:.4f}".format(test_acc))
        print("Average Test AUC: {:.4f}".format(test_auc))
        print("Average Train Loss: {:.4f}".format(train_loss))

    def check_done(self, acc_lss, top_cnt=None, div_value=None):
        for acc_ls in acc_lss:
            if top_cnt is not None and div_value is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_top and find_div:
                    pass
                else:
                    return False
            elif top_cnt is not None:
                find_top = len(acc_ls) - torch.topk(torch.tensor(acc_ls), 1).indices[0] > top_cnt
                if find_top:
                    pass
                else:
                    return False
            elif div_value is not None:
                find_div = len(acc_ls) > 1 and np.std(acc_ls[-top_cnt:]) < div_value
                if find_div:
                    pass
                else:
                    return False
            else:
                raise NotImplementedError
        return True

    def call_dlg(self, R):
        # items = []
        cnt = 0
        psnr_val = 0
        for cid, client_model in zip(self.uploaded_ids, self.uploaded_models):
            client_model.eval()
            origin_grad = []
            for gp, pp in zip(self.global_model.parameters(), client_model.parameters()):
                origin_grad.append(gp.data - pp.data)

            target_inputs = []
            trainloader = self.clients[cid].load_train_data()
            with torch.no_grad():
                for i, (x, y) in enumerate(trainloader):
                    if i >= self.batch_num_per_client:
                        break

                    if type(x) == type([]):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)
                    output = client_model(x)
                    target_inputs.append((x, output))

            d = DLG(client_model, origin_grad, target_inputs)
            if d is not None:
                psnr_val += d
                cnt += 1
            
            # items.append((client_model, origin_grad, target_inputs))
                
        if cnt > 0:
            print('PSNR value is {:.2f} dB'.format(psnr_val / cnt))
        else:
            print('PSNR error')

        # self.save_item(items, f'DLG_{R}')

    def set_new_clients(self, clientObj):
        for i in range(self.num_clients, self.num_clients + self.num_new_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            client = clientObj(self.args, 
                            id=i, 
                            train_samples=len(train_data), 
                            test_samples=len(test_data), 
                            train_slow=False, 
                            send_slow=False)
            self.new_clients.append(client)

    # fine-tuning on new clients
    def fine_tuning_new_clients(self):
        for client in self.new_clients:
            client.set_parameters(self.global_model)
            opt = torch.optim.SGD(client.model.parameters(), lr=self.learning_rate)
            CEloss = torch.nn.CrossEntropyLoss()
            trainloader = client.load_train_data()
            client.model.train()
            for e in range(self.fine_tuning_epoch_new):
                for i, (x, y) in enumerate(trainloader):
                    if type(x) == type([]):
                        x[0] = x[0].to(client.device)
                    else:
                        x = x.to(client.device)
                    y = y.to(client.device)
                    output = client.model(x)
                    loss = CEloss(output, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    # evaluating on new clients
    def test_metrics_new_clients(self):
        num_samples = []
        tot_correct = []
        tot_auc = []
        for c in self.new_clients:
            ct, ns, auc = c.test_metrics()
            tot_correct.append(ct*1.0)
            tot_auc.append(auc*ns)
            num_samples.append(ns)

        ids = [c.id for c in self.new_clients]

        return ids, num_samples, tot_correct, tot_auc
