#!/usr/bin/env python
import copy
import torch
import argparse
import os
import time
import warnings
import numpy as np
import torchvision
import logging
from flcore.servers.serverpulse import PULSE
from flcore.trainmodel.models import *
from flcore.trainmodel.resnet import *
from flcore.trainmodel.transformer import *
from utils.mem_utils import MemReporter

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0)


def create_model(args, model_str):
    if model_str == "MLR":
        if "MNIST" in args.dataset:
            return Mclr_Logistic(1*28*28, num_classes=args.num_classes).to(args.device)
        elif "Cifar10" in args.dataset:
            return Mclr_Logistic(3*32*32, num_classes=args.num_classes).to(args.device)
        else:
            return Mclr_Logistic(60, num_classes=args.num_classes).to(args.device)

    elif model_str == "CNN":
        if "MNIST" in args.dataset:
            return FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=1024).to(args.device)
        elif "Cifar10" in args.dataset:
            return FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
        elif "Omniglot" in args.dataset:
            return FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=33856).to(args.device)
        elif "Digit5" in args.dataset:
            return Digit5CNN().to(args.device)
        else:
            return FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816).to(args.device)

    elif model_str == "DNN":
        if "MNIST" in args.dataset:
            return DNN(1*28*28, 100, num_classes=args.num_classes).to(args.device)
        elif "Cifar10" in args.dataset:
            return DNN(3*32*32, 100, num_classes=args.num_classes).to(args.device)
        else:
            return DNN(60, 20, num_classes=args.num_classes).to(args.device)
    
    elif model_str == "ResNet18":
        return resnet18(num_classes=args.num_classes).to(args.device)
    
    elif model_str == "ResNet10":
        return resnet10(num_classes=args.num_classes).to(args.device)
    
    elif model_str == "ResNet34":
        return torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes).to(args.device)

    elif model_str == "Transformer":
        return TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=2, 
                              num_classes=args.num_classes, max_len=args.max_len).to(args.device)

    elif model_str == "HARCNN":
        if args.dataset == 'HAR':
            return HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, conv_kernel_size=(1, 9), 
                        pool_kernel_size=(1, 2)).to(args.device)
        elif args.dataset == 'PAMAP2':
            return HARCNN(9, dim_hidden=3712, num_classes=args.num_classes, conv_kernel_size=(1, 9), 
                        pool_kernel_size=(1, 2)).to(args.device)
    else:
        raise NotImplementedError(f"Model '{model_str}' is not implemented. Supported models: MLR, CNN, DNN, ResNet18, ResNet10, ResNet34, AlexNet, GoogleNet, MobileNet, LSTM, BiLSTM, fastText, TextCNN, Transformer, AmazonMLP, HARCNN")


def run_algorithm(args, algorithm, run_idx, model_str):
    time_list = []

    print(f"\n============= Running {algorithm}, time: {run_idx}th =============")
    print("Creating server and clients ...")
    start = time.time()

    args.model = create_model(args, model_str)
    print(args.model)

    if algorithm == "PULSE":
        server = PULSE(args, run_idx)
    else:
        raise NotImplementedError(f"Algorithm {algorithm} not implemented")

    server.train()
    time_list.append(time.time() - start)
    
    return time_list


def run(args):
    reporter = MemReporter()
    all_time_list = []

    algorithms = args.algorithms if args.algorithms else [args.algorithm]
    model_str = args.model

    for algorithm in algorithms:
        print(f"\n========== Starting algorithm: {algorithm} ==========")
        args.algorithm = algorithm
        
        for i in range(args.prev, args.times):
            time_list = run_algorithm(args, algorithm, i, model_str)
            all_time_list.extend(time_list)

        print(f"\nAverage time cost for {algorithm}: {round(np.average(time_list), 2)}s.")
        
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    if all_time_list:
        print(f"\nOverall average time cost: {round(np.average(all_time_list), 2)}s.")
    
    print("All done!")
    reporter.report()


if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()
    # general
    parser.add_argument('-go', "--goal", type=str, default="test", 
                        help="The goal for this experiment")
    parser.add_argument('-dev', "--device", type=str, default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="Cifar100")#EMNIST Cifar10
    parser.add_argument('-ncl', "--num_classes", type=int, default=100)
    parser.add_argument('-m', "--model", type=str, default="ResNet18")
    parser.add_argument('-lbs', "--batch_size", type=int, default=32)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.005,
                        help="Local learning rate")
    parser.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-gr', "--global_rounds", type=int, default=2000)
    parser.add_argument('-tc', "--top_cnt", type=int, default=100, 
                        help="For auto_break")
    parser.add_argument('-ls', "--local_epochs", type=int, default=1, 
                        help="Multiple update steps in one local epoch.")
    parser.add_argument('-algo', "--algorithm", type=str, default="PULSE",
                        help="Single algorithm to run")
    parser.add_argument('-algos', "--algorithms", nargs='+', type=str, default=["PULSE"],
                        help="List of algorithms to run sequentially, e.g., -algos FedAvg FedProx PULSE")
    parser.add_argument('-jr', "--join_ratio", type=float, default=1,
                        help="Ratio of clients per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Random ratio of clients per round")
    parser.add_argument('-nc', "--num_clients", type=int, default=20,
                        help="Total number of clients")
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Previous Running times")
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Running times")
    parser.add_argument('-eg', "--eval_gap", type=int, default=10,
                        help="Rounds gap for evaluation")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='items')
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    parser.add_argument('-dlg', "--dlg_eval", type=bool, default=False)
    parser.add_argument('-dlgg', "--dlg_gap", type=int, default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int, default=2)
    parser.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    parser.add_argument('-fd', "--feature_dim", type=int, default=512)
    parser.add_argument('-vs', "--vocab_size", type=int, default=32000, 
                        help="Set this for text tasks. 80 for Shakespeare. 32000 for AG_News and SogouNews.")
    parser.add_argument('-ml', "--max_len", type=int, default=200)
    parser.add_argument('-fs', "--few_shot", type=int, default=0)
    # practical
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0,
                        help="Rate for clients that train but drop out")
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when training locally")
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when sending global model")
    parser.add_argument('-ts', "--time_select", type=bool, default=False,
                        help="Whether to group and select clients at each round according to time cost")
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000,
                        help="The threthold for droping slow clients")

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"

    print("=" * 50)
    for arg in vars(args):
        print(arg, '=',getattr(args, arg))
    print("=" * 50)
    
    run(args)
