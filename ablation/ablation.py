import os
import time
import warnings
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from src.DomainDynamics import DoDynIso
from src.DataLoader import DataLoader
from src.ot_solvers import OptimalTransportSolver
from src.utils import set_seed, sample_oos, _noise_it

warnings.filterwarnings("ignore")

mpl.rcParams.update({
    "font.family": "serif", "font.size": 12, "axes.labelsize": 14,
    "axes.titlesize": 15, "legend.fontsize": 11, "xtick.labelsize": 11,
    "ytick.labelsize": 11, "axes.grid": True, "text.usetex": True,
    "grid.alpha": 0.3, "grid.linestyle": "--", "axes.spines.top": True,
    "axes.spines.right": True, "figure.dpi": 130,
})

BENCHMARKS_INFO = {
    "MSD": {"file": "MSD.npy", "fold": "MSD_crossval_index.json",
            "domains": ['Noiseless', "buccaneer2", "destroyerengine", "f16", "factory2"],
            "remove_col": 17},
    "MGR": {"file": "MGR.npy", "fold": "MGR_crossval_index.json",
            "domains": ['Noiseless', "buccaneer2", "destroyerengine", "f16", "factory2"],
            "remove_col": 17}}


def get_default_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ablation', default="sigma", type=str)
    parser.add_argument('--benchmark', default="MSD", type=str)
    parser.add_argument('--data_path', default="./data/", type=str)
    parser.add_argument('--src', default='Noiseless', type=str)
    parser.add_argument('--tgt', default='buccaneer2', type=str)
    parser.add_argument('--eps', default=0.001, type=float)
    parser.add_argument('--sigma', default=0.1, type=float)
    parser.add_argument('--eta', default=0.1, type=float)
    parser.add_argument('--oos_samples', default=0.7, type=float)
    parser.add_argument('--n_component', default=2, type=int)
    parser.add_argument('--iters', type=int, default=20000)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--force_recompute', action='store_true')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def load_data(args, src, tgt, seed):
    domain_names = BENCHMARKS_INFO[args.benchmark]["domains"]
    name2idx = {name: i for i, name in enumerate(domain_names)}
    set_seed(seed)
    xs, xt, xt_oos, ys, yt, yt_oos = DataLoader.load_pair(
        args, name2idx[src], name2idx[tgt], BENCHMARKS_INFO,
        oos=args.oos_samples, random_state=seed)
    if args.benchmark.upper() == 'MSD':
        xt_rem, yt_rem, xt_sampled, yt_sampled = sample_oos(xt, yt, ratio=0.4)
        _, xt_oos, _, yt_oos = _noise_it(xt_rem, xt_sampled, yt_rem, yt_sampled, target_size=100, noise_std=0.01)
    return xs, xt, xt_oos, ys, yt, yt_oos


def compute_ot_plan(xs, xt, ys, eps, device):
    solver = OptimalTransportSolver(eps=eps, device=device)
    return solver.fit(xs.cpu(), xt.cpu(), ys.cpu(), None, oracle=False, C=None, gmm=False)


def evaluate_config(args, src, tgt, seed, sigma, eps, mcs):
    xs, xt, xt_oos, ys, yt, yt_oos = load_data(args, src, tgt, seed)
    pi = compute_ot_plan(xs, xt, ys, eps, args.device)
    OpSpot = DoDynIso(Xs=xs, Xt=xt, Ys=ys, Yt=yt, pi=pi, eps=eps, k=args.n_component,
                   sigma=sigma, eta=args.eta, mcs=mcs, lr=args.lr, verbose=False)
    OpSpot.fit(n_iters=args.iters)
    return float(OpSpot.target_pred(xt, yt)), float(OpSpot.target_pred(xt_oos, yt_oos))


def evaluate_k(args, src, tgt, seed, k):
    xs, xt, xt_oos, ys, yt, yt_oos = load_data(args, src, tgt, seed)
    pi = compute_ot_plan(xs, xt, ys, args.eps, args.device)
    OpSpot = DoDynIso(Xs=xs, Xt=xt, Ys=ys, Yt=yt, pi=pi, eps=args.eps, k=k,
                   sigma=args.sigma, eta=args.eta, mcs=200, lr=args.lr, verbose=False)
    OpSpot.fit(n_iters=args.iters)
    return float(OpSpot.target_pred(xt, yt)), float(OpSpot.target_pred(xt_oos, yt_oos))


def time_overlap(args, seed, n_samples, d, mcs):
    set_seed(seed)
    xs = torch.randn(n_samples, d).to(args.device)
    xt = torch.randn(n_samples, d).to(args.device)
    ys = torch.randint(0, 10, (n_samples,)).to(args.device)
    yt = torch.randint(0, 10, (n_samples,)).to(args.device)
    pi = compute_ot_plan(xs, xt, ys, args.eps, args.device)
    model = DoDynIso(Xs=xs, Xt=xt, Ys=ys, Yt=yt, pi=pi, eps=args.eps, k=args.n_component,
                  sigma=args.sigma, eta=args.eta, mcs=mcs, lr=args.lr, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        MSS, MST, MTS, MTT = model._overlap_matx()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    return t1 - t0


def ablate_scalar(args, src, tgt, seeds, values, varying, defaults,
                  cache_path=None, force_recompute=False):
    if cache_path is not None and os.path.exists(cache_path) and not force_recompute:
        print(f" loading {cache_path}")
        v, m_in, s_in, m_oos, s_oos = load_scalar_results(cache_path)
        return m_in, s_in, m_oos, s_oos
    means_in, stds_in = [], []
    means_oos, stds_oos = [], []
    for v in values:
        params = dict(defaults)
        params[varying] = v
        per_seed_in, per_seed_oos = [], []
        for s in seeds:
            print(f"  [{varying}={v:.1e}] seed={s} ...", end=" ", flush=True)
            acc, acc_oos = evaluate_config(args, src, tgt, s,
                                           sigma=params["sigma"], eps=params["eps"], mcs=params["mcs"])
            per_seed_in.append(100.0 * acc)
            per_seed_oos.append(100.0 * acc_oos)
            print(f"acc={100*acc:.2f} oos={100*acc_oos:.2f}")
        means_in.append(np.mean(per_seed_in))
        stds_in.append(np.std(per_seed_in))
        means_oos.append(np.mean(per_seed_oos))
        stds_oos.append(np.std(per_seed_oos))
    means_in, stds_in = np.array(means_in), np.array(stds_in)
    means_oos, stds_oos = np.array(means_oos), np.array(stds_oos)
    if cache_path is not None:
        meta = {"benchmark": args.benchmark, "src": src, "tgt": tgt,
                "seeds": seeds, "varying": varying, "defaults": defaults}
        save_scalar_results(cache_path, values, means_in, stds_in, means_oos, stds_oos, meta=meta)
    return means_in, stds_in, means_oos, stds_oos


def ablate_k(args, src, tgt, seeds, k_values, cache_path=None, force_recompute=False):
    if cache_path is not None and os.path.exists(cache_path) and not force_recompute:
        print(f"  [cache hit] loading {cache_path}")
        v, m_in, s_in, m_oos, s_oos = load_scalar_results(cache_path)
        return m_in, s_in, m_oos, s_oos
    means_in, stds_in = [], []
    means_oos, stds_oos = [], []
    for k in k_values:
        per_seed_in, per_seed_oos = [], []
        for s in seeds:
            print(f"[k={k}] seed={s} ...", end=" ", flush=True)
            acc, acc_oos = evaluate_k(args, src, tgt, s, k=int(k))
            per_seed_in.append(100.0 * acc)
            per_seed_oos.append(100.0 * acc_oos)
            print(f"acc={100*acc:.2f} oos={100*acc_oos:.2f}")
        means_in.append(np.mean(per_seed_in))
        stds_in.append(np.std(per_seed_in))
        means_oos.append(np.mean(per_seed_oos))
        stds_oos.append(np.std(per_seed_oos))
    means_in, stds_in = np.array(means_in), np.array(stds_in)
    means_oos, stds_oos = np.array(means_oos), np.array(stds_oos)
    if cache_path is not None:
        meta = {"benchmark": args.benchmark, "src": src, "tgt": tgt,
                "seeds": seeds, "k_values": list(k_values)}
        save_scalar_results(cache_path, k_values, means_in, stds_in, means_oos, stds_oos, meta=meta)
    return means_in, stds_in, means_oos, stds_oos


def ablate_timing(args, seeds, n_values, mcs_values, d, cache_path=None, force_recompute=False):
    if cache_path is not None and os.path.exists(cache_path) and not force_recompute:
        print(f"  [cache hit] loading {cache_path}")
        return load_timing_results(cache_path)
    results = {}
    for mcs in mcs_values:
        mean_times, std_times = [], []
        for n in n_values:
            times = []
            for s in seeds:
                print(f"  [mcs={mcs} n={n}] seed={s} ...", end=" ", flush=True)
                t = time_overlap(args, s, n_samples=n, d=d, mcs=mcs)
                times.append(t)
                print(f"time={t:.3f}s")
            mean_times.append(np.mean(times))
            std_times.append(np.std(times))
        results[mcs] = (np.array(mean_times), np.array(std_times))
    if cache_path is not None:
        meta = {"d": d, "seeds": seeds, "n_values": list(n_values), "mcs_values": list(mcs_values)}
        save_timing_results(cache_path, n_values, mcs_values, results, meta=meta)
    return n_values, mcs_values, results


def save_scalar_results(npz_path, values, m_in, s_in, m_oos, s_oos, meta=None):
    payload = dict(values=np.asarray(values), m_in=np.asarray(m_in), s_in=np.asarray(s_in),
                   m_oos=np.asarray(m_oos), s_oos=np.asarray(s_oos))
    if meta is not None:
        payload["meta"] = np.array(repr(meta))
    np.savez_compressed(npz_path, **payload)
    print(f"  cached {npz_path}")


def save_timing_results(npz_path, n_values, mcs_values, results, meta=None):
    payload = dict(n_values=np.asarray(n_values), mcs_values=np.asarray(mcs_values))
    for mcs in mcs_values:
        payload[f"mean_{mcs}"] = results[mcs][0]
        payload[f"std_{mcs}"] = results[mcs][1]
    if meta is not None:
        payload["meta"] = np.array(repr(meta))
    np.savez_compressed(npz_path, **payload)
    print(f"  cached {npz_path}")


def load_scalar_results(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    return (data["values"], data["m_in"], data["s_in"], data["m_oos"], data["s_oos"])


def load_timing_results(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    n_values = data["n_values"]
    mcs_values = list(data["mcs_values"])
    results = {mcs: (data[f"mean_{mcs}"], data[f"std_{mcs}"]) for mcs in mcs_values}
    return n_values, mcs_values, results


def plot_accuracy_curve(values, m_in, s_in, m_oos, s_oos, xlabel, out_path, log_x=False, annotate_k=None):
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    c_in, c_oos = "#19603a","#f4a75a"
    ax.plot(values, m_in, linewidth=1.0, color=c_in, label="Target")
    ax.fill_between(values, m_in - s_in, m_in + s_in, color=c_in, alpha=0.35, linewidth=0)
    ax.plot(values, m_oos, linewidth=1.0, color=c_oos, label="Out-of-sample")
    ax.fill_between(values, m_oos - s_oos, m_oos + s_oos, color=c_oos, alpha=0.35, linewidth=0)
    if log_x:
        ax.set_xscale("log")
    ylim_bottom = max(0, min(m_in.min(), m_oos.min()) - 5)
    ylim_top = min(100, max(m_in.max(), m_oos.max()) + 5)
    if annotate_k is not None:
        idx = np.where(values == annotate_k)[0]
        if len(idx) > 0:
            idx = idx[0]
            y_in, y_oos = m_in[idx], m_oos[idx]
            ax.plot(annotate_k, y_in, 'o', color=c_in, markersize=5, zorder=5)
            ax.plot(annotate_k, y_oos, 'o', color=c_oos, markersize=5, zorder=5)
            ax.annotate(rf"$k = N_c$", xy=(annotate_k, y_in), xytext=(annotate_k + 6, y_in - 15),
                        fontsize=7, color=c_in, arrowprops=dict(arrowstyle="->", color=c_in, lw=0.8))
            ax.annotate(rf"$k = N_c$", xy=(annotate_k, y_oos), xytext=(annotate_k, y_oos - 15),
                        fontsize=7, color=c_oos, arrowprops=dict(arrowstyle="->", color=c_oos, lw=0.8))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Accuracy (\%)")
    ax.set_ylim(bottom=ylim_bottom, top=ylim_top)
    ax.legend(frameon=False, loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_timing_curve(n_values, mcs_values, results, out_path):
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    colors = ["#19603a", "#f4a75a", "#b44435", "#3a7ebf", "#838566"]
    for i, mcs in enumerate(mcs_values):
        mean_times, std_times = results[mcs]
        c = colors[i % len(colors)]
        ax.plot(n_values, mean_times, linewidth=1.0, color=c, label=rf"$N={mcs}$")
        ax.fill_between(n_values, mean_times - std_times, mean_times + std_times,
                        color=c, alpha=0.25, linewidth=0)
    ax.set_xlabel(r"$n$")
    ax.set_ylabel(r"Running time (s)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


def main():
    args = get_default_args()
    SRC, TGT = args.src, args.tgt
    base = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base, "ablation_plots")
    cache_dir = os.path.join(base, "dicts")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    if args.ablation in ("sigma", "eps", "mcs"):
        SEEDS = [0]
        DEFAULTS = {"sigma": 0.1, "eps": 0.001, "mcs": 200}
        if args.ablation == "sigma":
            values = np.logspace(-5, 1, 7)
            xlabel = r"$\sigma$"
            cache_path = os.path.join(cache_dir, "ablation_sigma_MSD_2.npz")
            out_path = os.path.join(out_dir, "ablation_sigma_MSD.pdf")
            log_x, varying = True, "sigma"
        elif args.ablation == "eps":
            values = np.logspace(-5, 1, 7)
            xlabel = r"$\varepsilon$"
            cache_path = os.path.join(cache_dir, "ablation_eps_MSD.npz")
            out_path = os.path.join(out_dir, "ablation_eps_MSD.pdf")
            log_x, varying = True, "eps"
        elif args.ablation == "mcs":
            values = np.array([25, 50, 100, 200, 800, 1600])
            xlabel = r"$\mathrm{N}$"
            cache_path = os.path.join(cache_dir, f"ablation_mcs_{args.benchmark}.npz")
            out_path = os.path.join(out_dir, f"ablation_mcs_{args.benchmark}.pdf")
            log_x, varying = False, "mcs"
        print(f"\nAblation: {args.ablation}")
        m_in, s_in, m_oos, s_oos = ablate_scalar(
            args, SRC, TGT, SEEDS, values, varying=varying, defaults=DEFAULTS,
            cache_path=cache_path, force_recompute=args.force_recompute)
        plot_accuracy_curve(values, m_in, s_in, m_oos, s_oos,
                            xlabel=xlabel, out_path=out_path, log_x=log_x)

    elif args.ablation == "k":
        SEEDS = [0, 2, 5]
        k_values = np.array([1, 2, 5, 10, 20, 50, 70, 100])
        cache_path = os.path.join(cache_dir, f"ablation_k_{args.benchmark}.npz")
        out_path = os.path.join(out_dir, f"ablation_k_{args.benchmark}.pdf")
        print("\nAblation: number of eigenfunctions k")
        m_in, s_in, m_oos, s_oos = ablate_k(
            args, SRC, TGT, SEEDS, k_values,
            cache_path=cache_path, force_recompute=args.force_recompute)
        plot_accuracy_curve(k_values, m_in, s_in, m_oos, s_oos,
                            xlabel=r"Number of eigenfunctions $k$",
                            out_path=out_path, log_x=False, annotate_k=10)

    elif args.ablation == "timing":
        SEEDS = [0]
        D = 256
        n_values = np.array([100, 200, 500, 1000, 3000, 5000, 10000])
        mcs_values = [25, 100, 200, 300, 500, 700]
        cache_path = os.path.join(cache_dir, "ablation_timing_synthetic.npz")
        out_path = os.path.join(out_dir, "ablation_timing_synthetic.pdf")
        print("\nAblation: overlap matrix computation time vs number of samples (synthetic)")
        n_values, mcs_values, results = ablate_timing(
            args, SEEDS, n_values, mcs_values, d=D,
            cache_path=cache_path, force_recompute=args.force_recompute)
        plot_timing_curve(n_values, mcs_values, results, out_path=out_path)

    else:
        raise ValueError(f"Unknown ablation type: {args.ablation}")


if __name__ == "__main__":
    main()