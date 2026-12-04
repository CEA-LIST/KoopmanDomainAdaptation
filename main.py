import ot
import os
import warnings
import torch
import logging
import argparse
import numpy as nx
from functools import partial
import matplotlib.pyplot as pl
from src.DomainDynamics import DoDynIso
from NeuralSPOT.NeuralSPOT import NeuralSPOT
from Baselines.SOT.StochasticOTDiscrete import PyTorchStochasticDiscreteOT
from Baselines.DeepJDOT.DeepJDOT import Deepjdot
from src.models import (MultiLayerPerceptron, DeepJDOTModelWrapper)
from src.ot_solvers import OptimalTransportSolver
from Baselines.DANN.model import (Extractor, Classifier, Discriminator)
from Baselines.DANN.train import (train_dann, evaluate_dann)
from src.DataLoader import DataLoader
from Baselines.GMMOT.gmm import (em_gmm, conditional_em_gmm)
from Baselines.GMMOT.gmm_otda import GMMOTDA
from sklearn.metrics import accuracy_score
from src.utils import (sample_oos, _noise_it, set_seed, log_results, get_benchmark_info)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("DA")

HP_BY_ALGO = {
    'source_only': ['lr',                        'epochs',                      'batch_size'],
    'dodyn':       ['eps', 'sigma', 'eta', 'n_component', 'sampling', 'iters', 'optim', 'lr'],
    'neural_spot': ['eps',       'eta',         'n_component',      'iters',            'lr'],
    'ot_mapping_estimation': ['reg_type',   'eps', 'epochs_sot', 'batch_size', 'lr_ot', 'lr'],
    'deepjdot':    ['iters',                                'batch_size',               'lr'],
    'dann':        ['epochs',                                                   'batch_size'],
    'gmm_otda':    ['clusters_per_class',                'min_var',     'eps', 'lr', 'iters'],
    'sinkhorn':    ['eps',                                                              'lr'],
    'sinkhorn_lap':['eps',                               'reg_lp',                      'lr'],
}

def train_eval_clf(args, x_train, y_train, xt, yt, xt_oos, yt_oos):
    clf = MultiLayerPerceptron(input_dim=x_train.shape[1], output_dim=torch.unique(y_train).numel())
    args.criterion = torch.nn.CrossEntropyLoss().to(args.device)
    args.optimizer = torch.optim.Adam(clf.parameters(), lr=args.lr)
    hst = clf._trainer_fit(args, x_train, y_train, xt, yt, test=True)
    hst_oos = clf._test_step(args, xt_oos, yt_oos, desc='[OOS]')
    return hst['t_test_acc'][-1], hst_oos['test_acc']


def main(seed_list=[0]):
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark',      default="MSD",      type=str)
    parser.add_argument('--experiment', default="main_results", type=str)
    parser.add_argument('--algo',        default="dodyn",       type=str)
    parser.add_argument('--data_path',   default="./data/",     type=str)
    parser.add_argument('--numItermax',     default=500,        type=int)
    parser.add_argument('--reg_type',       default='l2',       type=str)
    parser.add_argument('--eps',         default=0.001,       type=float)
    parser.add_argument('--reg_lp',      default=0.01,        type=float)
    parser.add_argument('--sigma',          default=0.1,      type=float)
    parser.add_argument('--eta',             default=0.1,     type=float)
    parser.add_argument('--train_lambda', type=lambda s: s.lower() in ('true', '1', 'yes'), default=False)
    parser.add_argument('--clusters_per_class',      default=2, type=int)
    parser.add_argument('--min_var',        default=1e-2,     type=float)
    parser.add_argument('--sampling',        default=200,       type=int)
    parser.add_argument('--oos_samples',         default=0.8, type=float)
    parser.add_argument('--n_component',        default=2,      type=int)
    parser.add_argument('--iters',          type=int,      default=20000)
    parser.add_argument('--batch_size',         type=int,     default=32)
    parser.add_argument('--epochs_sot',         type=int,    default=200)
    parser.add_argument('--epochs',           type=int,      default=100)
    parser.add_argument('--optim',           type=str,    default='Adam')
    parser.add_argument('--lr',         type=float,         default=1e-3)
    parser.add_argument('--lr_ot',      type=float,         default=1e-4)
    parser.add_argument('--mcc_temp',       default=2.0,      type=float)
    parser.add_argument('--mcc_mu',         default=1.0,      type=float)
    parser.add_argument('--out_pref',        type=str,     default='OOS')
    parser.add_argument('--seed',           type=int,          default=0)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    results = []

    os.makedirs(f"logs/dicts/{args.experiment}", exist_ok=True)
    benchmarks_info = get_benchmark_info()
    info = benchmarks_info.get(args.benchmark)
    domain_names = info["domains"]
    num_domains = len(domain_names)
    pairs = [(i, j) for i in range(num_domains) for j in range(num_domains) if i != j]

    hp_str = ", ".join(f"{k}={getattr(args, k)}" for k in HP_BY_ALGO.get(args.algo.lower(), []))
    logger.info(f"Benchmark   : {args.benchmark}")
    logger.info(f"Method      : {args.algo}")
    logger.info(f"Seeds       : {seed_list}")
    logger.info(f"Hyperparams : {hp_str}")

    for source_idx, target_idx in pairs:
        logger.info(f"===== Domain pair {domain_names[source_idx]} -> {domain_names[target_idx]} =====")
        accs = []
        accs_oos = []
        for seed in seed_list:
            set_seed(seed)
            xs, xt, xt_oos, ys, yt, yt_oos = DataLoader.load_pair(
                args,                       source_idx, 
                target_idx,             benchmarks_info, 
                oos=args.oos_samples, random_state=seed)

            if args.benchmark.upper() == 'MSD':
                xt_rem, yt_rem, xt_sampled, yt_sampled = sample_oos(xt, yt,   ratio=0.4)
                _, xt_oos, _, yt_oos = _noise_it(xt_rem, xt_sampled, yt_rem, yt_sampled, 
                                                 target_size=100,        noise_std=0.01)

            if args.algo.lower() == 'source_only':
                tgt_acc, tgt_acc_oos = train_eval_clf(args, xs, ys, xt, yt, xt_oos, yt_oos)

            elif args.algo.lower() == 'dodyn':
                OpSpot=DoDynIso(Xs=xs,   Xt=xt,  Ys=ys,   Yt=yt, pi=None, eps= args.eps, k=args.n_component,            sigma=args.sigma,
                             eta=args.eta, mcs=args.sampling, optim=args.optim, lr=args.lr,train_lambda=args.train_lambda,  verbose=True)
                
                OpSpot.fit(n_iters=args.iters)
                tgt_acc = OpSpot.target_pred(xt, yt)
                tgt_acc_oos = OpSpot.target_pred(xt_oos, yt_oos)

            elif args.algo.lower() == 'neural_spot':
                NNSPOT = NeuralSPOT(xs, xt, ys, yt,     oracle=False, ot_plan=None, n_component=args.n_component, reg_e=args.eps,lamda=0, 
                beta=args.eta, optimizer_name='Adam', lr=args.lr, drop_first=False, verbose=True,dtype=torch.float32, device=args.device)
                NNSPOT.learnF(iters=args.iters)
                tgt_acc = NNSPOT.target_pred(xt, yt)
                tgt_acc_oos = NNSPOT.target_pred(xt_oos, yt_oos)

            elif args.algo.lower()== 'ot_mapping_estimation':
                ws = nx.ones((xs.shape[0],))/xs.shape[0]
                wt = nx.ones((xt.shape[0],))/xt.shape[0]
                discreteOTComputer = PyTorchStochasticDiscreteOT(xs.cpu().numpy(), ws, xt.cpu().numpy(), wt, args.reg_type, args.eps, device_type='cuda', device_index=0)
                dual_log = discreteOTComputer.learn_OT_dual_variables(epochs=args.epochs_sot, batch_size=args.batch_size, lr=args.lr_ot)
                bp_log = discreteOTComputer.learn_barycentric_mapping(epochs=args.epochs_sot, batch_size=args.batch_size, lr=args.lr_ot)
                xs_transp = torch.from_numpy(discreteOTComputer.evaluate_barycentric_mapping(xs)).float()
                tgt_acc, tgt_acc_oos = train_eval_clf(args, xs_transp, ys, xt, yt, xt_oos, yt_oos)

            elif args.algo.lower() == 'deepjdot':
                n_classes = int(torch.unique(torch.cat([ys, yt])).numel())
                xs_np = xs.cpu().numpy().astype(nx.float32)
                xt_np = xt.cpu().numpy().astype(nx.float32)
                ys_oh = ys.cpu().numpy().astype(nx.int64)
                base_mlp = MultiLayerPerceptron(input_dim=xs.shape[1], output_dim=n_classes)
                args.criterion = torch.nn.CrossEntropyLoss().to(args.device)
                args.optimizer = torch.optim.Adam(base_mlp.parameters(), lr=args.lr)
                base_mlp._trainer_fit(args, xs, ys, xt, yt, test=False)
                wrapped_model = DeepJDOTModelWrapper(base_mlp).cpu()
                djdot = Deepjdot(model = wrapped_model,batch_size  = args.batch_size,        
                    n_class = n_classes, jdot_alpha  = 5.0,int_lr= args.lr,ot_method   = 'emd',
                    tar_cl_loss = 1.0,allign_loss = 1.0,sloss = 2.0,tloss= 1.0,lr_decay = True,verbose= 0)
                djdot.fit(source_traindata = xs_np,ys_label= ys_oh,target_traindata = xt_np,target_label= None,
                    n_iter = args.iters, cal_bal= False,sample_size = None)
                tgt_acc = float(djdot.evaluate(xt.cpu(),     yt.cpu()))
                tgt_acc_oos = float(djdot.evaluate(xt_oos.cpu(), yt_oos.cpu()))

            elif args.algo.lower() == 'dann':
                n_classes  = int(torch.unique(torch.cat([ys, yt])).numel())
                hidden_dim = 256
                encoder = Extractor(input_dim=xs.shape[1], hidden_dim=hidden_dim)
                classifier= Classifier(hidden_dim=hidden_dim, n_classes=n_classes)
                discriminator = Discriminator(hidden_dim=hidden_dim)
                train_dann(encoder, classifier, discriminator, xs, xt, ys,
                        batch_size=args.batch_size, n_epochs=args.epochs)
                tgt_acc= evaluate_dann(encoder, classifier, xt,     yt)
                tgt_acc_oos = evaluate_dann(encoder, classifier, xt_oos, yt_oos)

            elif args.algo.lower() == 'gmm_otda':
                n_classes = int(torch.unique(torch.cat([ys, yt])).numel())
                Xs_cpu, Xt_cpu = xs.cpu().float(), xt.cpu().float()
                Ys_oh = torch.nn.functional.one_hot(ys.cpu().long(), num_classes=n_classes).float()
                Yt_oh = torch.nn.functional.one_hot(yt.cpu().long(), num_classes=n_classes).float()
                clustering_source = partial(conditional_em_gmm,n_clusters=args.clusters_per_class,random_state=seed)
                clustering_target = partial(em_gmm,n_clusters=args.clusters_per_class * n_classes,random_state=seed)
                optimaltransport = OptimalTransportSolver()
                ot_solver = partial(optimaltransport.gmmotda_sinkhorn, reg_e=args.eps)
                otda = GMMOTDA(clustering_source=clustering_source,
                clustering_target=clustering_target,ot_solver=ot_solver,min_var=args.min_var)
                otda.fit(Xs_cpu, Ys_oh, Xt_cpu, Yt_oh)
                yp_in = otda.predict_target_labels(Xt_cpu, use_estimated_labels=True).argmax(dim=1)
                tgt_acc_map = accuracy_score(yp_in.numpy(), yt.cpu().numpy())
                yp_oos = otda.predict_target_labels(xt_oos.cpu().float(), use_estimated_labels=True).argmax(dim=1)
                tgt_acc_map_oos = accuracy_score(yp_oos.numpy(), yt_oos.cpu().numpy())
                logger.info(f"[GMM-OTDA MAP LP]     Target Acc = {tgt_acc_map * 100:.2f}%")
                logger.info(f"[GMM-OTDA MAP OOS LP] Target Acc = {tgt_acc_map_oos * 100:.2f}%")
                numel = 2 * n_classes * args.clusters_per_class
                w, TXs, TYs = otda.transport_samples(Xs_cpu, Ys_oh, numel=numel)
                ys_transp = TYs.argmax(dim=1)
                clf = MultiLayerPerceptron(input_dim=TXs.shape[1], output_dim=n_classes)
                args.criterion = torch.nn.CrossEntropyLoss().to(args.device)
                args.optimizer = torch.optim.Adam(clf.parameters(), lr=args.lr)
                hst = clf._trainer_fit(args, TXs, ys_transp, xt, yt, test=True)
                hst_oos = clf._test_step(args, xt_oos, yt_oos, desc='[OOS]')
                tgt_acc = tgt_acc_map#hst['t_test_acc'][-1]
                tgt_acc_oos = tgt_acc_map_oos#hst_oos['test_acc']

            elif args.algo.lower() == 'sinkhorn':
                ot_sinkhorn = ot.da.SinkhornTransport(reg_e=args.eps)
                ot_sinkhorn.fit(Xs=xs.cpu().numpy(), ys= ys.cpu().numpy(), Xt=xt.cpu().numpy())
                xs_transp = torch.from_numpy(ot_sinkhorn.transform(Xs=xs.cpu().numpy()))
                tgt_acc, tgt_acc_oos = train_eval_clf(args, xs_transp, ys, xt, yt, xt_oos, yt_oos)

            elif args.algo.lower() == 'sinkhorn_lap':
                ot_sinkhorn = ot.da.SinkhornLpl1Transport(reg_e=args.eps, reg_cl=args.reg_lp)
                ot_sinkhorn.fit(Xs=xs.cpu().numpy(), ys= ys.cpu().numpy(), Xt=xt.cpu().numpy())
                xs_transp = torch.from_numpy(ot_sinkhorn.transform(Xs=xs.cpu().numpy()))
                tgt_acc, tgt_acc_oos = train_eval_clf(args, xs_transp, ys, xt, yt, xt_oos, yt_oos)

            accs_oos.append(float(tgt_acc_oos))
            accs.append(float(tgt_acc))

        for seed_idx, seed in enumerate(seed_list):
            logger.info(f"[{domain_names[source_idx]} -> {domain_names[target_idx]}] "
            f"seed {seed}: target={accs[seed_idx]*100:.2f}% | oos={accs_oos[seed_idx]*100:.2f}%")

        results.append({
        "Source": domain_names[source_idx],
        "Target": domain_names[target_idx],
        "accs": accs,
        "accs_oos": accs_oos})

    log_results(results, args)

if __name__ == '__main__':
    main()