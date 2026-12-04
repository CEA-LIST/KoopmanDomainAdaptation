import torch
import numpy as nx
import matplotlib.pyplot as pl
import os
import torch
from tabulate import tabulate
from datetime import datetime

def oracle_cost(ys, yt, C, penalty=nx.inf):
    assert C.shape == (ys.shape[0], yt.shape[0]), "shape of cost matrix!!!"
    _C = C.clone() if isinstance(C, torch.Tensor) else C.copy()
    classes = [c for c in nx.unique(ys) if c != -1]
    for c in classes:
        idx_s = nx.where((ys != c) & (ys != -1))[0]
        idx_t = nx.where(yt==c)[0]
        for j in idx_t:
            _C[idx_s, j] = penalty
    return _C

def emp2gauss(XP, XQ, sigma):
    Xs = torch.cat(XP, dim=0) if isinstance(XP, list) else XP
    Xt = XQ
    Ns = Xs.shape[0]
    Nt = Xt.shape[0]
    cov_s = sigma**2 * torch.eye(2).unsqueeze(0).repeat(Ns, 1, 1)
    cov_t = sigma**2 * torch.eye(2).unsqueeze(0).repeat(Nt, 1, 1)
    ws = torch.ones(Ns) / Ns
    wt = torch.ones(Nt) / Nt
    return Xs, cov_s, ws, Xt, cov_t, wt

def _gaussian_cost(mu_s, mu_t, std_s, std_t):
    return torch.cdist(mu_s, mu_t, p=2) ** 2 + torch.cdist(std_s, std_t, p=2) ** 2

def set_seed(seed=1):
    nx.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def set_plot_params():
    pl.rcParams['font.size'] = 16
    params = {"ytick.color":"black",
            "xtick.color" : "black",
            "axes.labelcolor" : "black",
            "axes.edgecolor" : "black",
            "text.usetex" : True,
            "font.family" : "Serif",
            "font.serif" : ['Latin Modern Roman']}
    pl.rcParams.update(params)

def get_benchmark_info():
    return {
        "MSD": {"file": "MSD.npy", "fold": "MSD_crossval_index.json",        "remove_col": 17,
                "domains": ['Noiseless', "buccaneer2", "destroyerengine", "f16", "factory2"]},
                
        "MGR": {"file": "MGR.npy", "fold": "MGR_crossval_index.json",       "remove_col": 17,
                "domains": ['Noiseless', "buccaneer2", "destroyerengine", "f16", "factory2"]},

        "CSRT": {"file":"CSRT_DA.pkl","domains": ["TH","CF2","CF4","CF16"],"is_pickle": True},
        
        "CMU-PIE": {"file": "FR.npy",                     "fold": "Faces_crossval_index.json",
                "domains": ['PIE07', 'PIE29', 'PIE05', 'PIE09'],         "remove_col": None},}

def log_results(results, args):
    table_data = []
    all_accs = []
    all_accs_oos=[]
    for r in results:
        accs = nx.array(r["accs"])
        accs_oos = nx.array(r["accs_oos"])
        mean_acc = nx.mean(accs)
        std_acc = nx.std(accs)
        mean_acc_oos = nx.mean(accs_oos)
        std_acc_oos = nx.std(accs_oos)
        table_data.append([r["Source"], r["Target"],                f"{mean_acc * 100:.2f}%",
            f"{std_acc * 100:.2f}%", f"{mean_acc_oos * 100:.2f}%", f"{std_acc_oos * 100:.2f}%"])
        all_accs.extend(accs.tolist())
        all_accs_oos.extend(accs_oos.tolist())

    all_accs = nx.array(all_accs)
    mean = nx.mean(all_accs)
    std = nx.std(all_accs)
    all_accs_oos = nx.array(all_accs_oos)
    mean_oos = nx.mean(all_accs_oos)
    std_oos = nx.std(all_accs_oos)
    print("\n" + "=" * 60)
    print(f"Benchmark: {args.benchmark}")
    print(f"Algorithm: {args.algo}")
    print("=" * 60 + "\n")
    print(tabulate(
        table_data,
        headers=["Source", "Target", "Mean Acc TGT", "Std Acc TGT", "Mean Acc OOS", "Std Acc OOS" ],
        tablefmt="grid"))
    os.makedirs(f"logs/log/{args.experiment}", exist_ok=True)
    with open(f"./logs/log/{args.experiment}/{args.benchmark}_{args.algo}.log", "a", encoding="utf-8") as f:
        f.write(f"\n#### {args.benchmark} - {args.algo} - epsilon:{args.eps} - iters:{args.iters} - {datetime.now().strftime('%Y/%m/%d_%H:%M:%S')} ####\n")
        f.write(tabulate(
            table_data,
            headers=["Source", "Target", 
                     "Mean Acc TGT", "Std Acc TGT", 
                     "Mean Acc OOS", "Std Acc OOS" ],
            tablefmt="grid"))
        f.write(f"\nAVG: {mean*100:.2f}% ± {std*100:.2f}%\n")
        f.write(f"\nAVG OOS: {mean_oos*100:.2f}% ± {std_oos*100:.2f}%\n")


def sample_oos(xt, yt, ratio=0.2):
    xt_oos_list, yt_oos_list = [], []
    xt_in_list, yt_in_list = [], []
    classes = torch.unique(yt)
    for c in classes:
        idx = torch.where(yt == c)[0]
        perm = idx[torch.randperm(len(idx))]
        n_oos = int(ratio * len(idx))
        oos_idx = perm[:n_oos]
        in_idx = perm[n_oos:]
        xt_oos_list.append(xt[oos_idx])
        yt_oos_list.append(yt[oos_idx])
        xt_in_list.append(xt[in_idx])
        yt_in_list.append(yt[in_idx])
    xt_oos = torch.cat(xt_oos_list, dim=0)
    yt_oos = torch.cat(yt_oos_list, dim=0)
    xt_in = torch.cat(xt_in_list, dim=0)
    yt_in = torch.cat(yt_in_list, dim=0)
    return xt_in, yt_in, xt_oos, yt_oos


def _noise_it(xs, xt, ys, yt, target_size=250, noise_std=0.5):
    xs = xs.float()
    xt = xt.float()
    if ys.dim() == 2 and ys.size(1) == 1:
        ys = ys.view(-1)
    if yt.dim() == 2 and yt.size(1) == 1:
        yt = yt.view(-1)
    def augment_to_size(x, y):
        n = x.shape[0]
        if n >= target_size:
            return x, y
        n_needed = target_size
        idx = torch.randint(0, n, (n_needed,))
        x_aug = x[idx].clone() + noise_std * torch.randn_like(x[idx])
        y_aug = y[idx].clone()
        #x_out = torch.cat([x, x_aug], dim=0)
        #y_out = torch.cat([y, y_aug], dim=0)
        return x_aug, y_aug
    xs, ys = augment_to_size(xs, ys)
    xt, yt = augment_to_size(xt, yt)
    return xs, xt, ys, yt

