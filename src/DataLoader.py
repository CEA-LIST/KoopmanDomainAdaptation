import os
import json
import pickle
import numpy as nx
import torch
from sklearn.preprocessing import LabelEncoder

class DataLoader:
    def __init__(self, args, benchmark_info, random_state=0):
        self.args = args
        self.benchmark_info = benchmark_info
        self.random_state = random_state
        self.info = benchmark_info.get(args.benchmark)
        if self.info is None:
            raise ValueError("unknown benchmark")
        self.domain_names = self.info["domains"]

    @classmethod
    def load_pair(cls, args, source_idx, target_idx, benchmark_info, oos=0.8, random_state=0):
        loader = cls(args, benchmark_info, random_state=random_state)
        return loader.get_pair(source_idx, target_idx, oos=oos)

    def get_pair(self, source_idx, target_idx, oos=0.8):
        benchmark = self.args.benchmark.lower()
        if benchmark == "msd":
            xs, ys, xt, yt, xt_oos, yt_oos = self._load_msd(source_idx, target_idx)
        elif benchmark in ["mgr", "cmu-pie"]:
            xs, ys, xt, yt, xt_oos, yt_oos = self._load_fold_benchmark(source_idx, target_idx, oos)
        elif self.args.benchmark.upper() == "CSRT":
            xs, ys, xt, yt, xt_oos, yt_oos = self._load_csrt(source_idx, target_idx)
        else:
            xs, ys, xt, yt, xt_oos, yt_oos = self._load_dict_benchmark(source_idx, target_idx, oos)

        xs, ys = self._center_features(xs, ys)
        xt, yt = self._center_features(xt, yt)
        xt_oos, yt_oos = self._center_features(xt_oos, yt_oos)

        ys, yt, yt_oos = self._encode_labels(ys, yt, yt_oos)

        xs, ys = self._to_device(xs, ys)
        xt, yt = self._to_device(xt, yt)
        xt_oos, yt_oos = self._to_device(xt_oos, yt_oos)
        return xs, xt, xt_oos, ys, yt, yt_oos

    #per-benchmark loaders

    def _load_msd(self, source_idx, target_idx):
        data = self._read_numpy()
        fold_dict = self._read_fold_json()
        X = data[:, :-2]
        y = data[:, -2]
        if self.info["remove_col"] is not None:
            X = nx.delete(X, self.info["remove_col"], axis=1)
        X = self._minmax_scale(X)
        ind_s = self._fold_indices(fold_dict, source_idx)
        ind_t = self._fold_indices(fold_dict, target_idx)
        xs, ys = X[ind_s], y[ind_s]
        xt, yt = X[ind_t], y[ind_t]
        xt_oos, yt_oos = xt, yt
        return xs, ys, xt, yt, xt_oos, yt_oos

    def _load_fold_benchmark(self, source_idx, target_idx, oos):
        data = self._read_numpy()
        fold_dict = self._read_fold_json()
        X = data[:, :-2]
        y = data[:, -2]
        if self.info["remove_col"] is not None:
            X = nx.delete(X, self.info["remove_col"], axis=1)
        X = self._minmax_scale(X)
        ind_s = self._fold_indices(fold_dict, source_idx)
        ind_t = self._fold_indices(fold_dict, target_idx)
        xs_full, ys_full = X[ind_s], y[ind_s]
        xt_full, yt_full = X[ind_t], y[ind_t]

        if self.args.benchmark.lower() == "cmu-pie":
            rng = nx.random.RandomState(self.random_state)

            def _proportional_subsample(x, y, n_target):
                classes, counts = nx.unique(y, return_counts=True)
                proportions = counts / counts.sum()
                raw = proportions * n_target
                alloc = nx.floor(raw).astype(int)
                remainder = n_target - alloc.sum()
                if remainder > 0:
                    frac_order = nx.argsort(-(raw - alloc))
                    alloc[frac_order[:remainder]] += 1
                sel = []
                for c, n_c in zip(classes, alloc):
                    idx_c = nx.where(y == c)[0]
                    rng.shuffle(idx_c)
                    sel.extend(idx_c[:n_c])
                sel = nx.array(sel)
                return x[sel], y[sel]

            n_match = min(len(xs_full), len(xt_full))
            if len(xs_full) > n_match:
                xs_full, ys_full = _proportional_subsample(xs_full, ys_full, n_match)
            if len(xt_full) > n_match:
                xt_full, yt_full = _proportional_subsample(xt_full, yt_full, n_match)

        xs, ys = xs_full, ys_full
        xt, yt, xt_oos, yt_oos = self._stratified_split(xt_full, yt_full, train=oos)
        xs = self._zscore(xs)
        xt = self._zscore(xt)
        xt_oos = self._zscore(xt_oos)
        return xs, ys, xt, yt, xt_oos, yt_oos

    def _load_csrt(self, source_idx, target_idx):
        data = self._read_pickle()
        src = self.domain_names[source_idx]
        tgt = self.domain_names[target_idx]
        xs = data[src]["Train"]["x"].cpu().numpy()
        ys = data[src]["Train"]["y"].cpu().numpy()
        xt = data[tgt]["Train"]["x"].cpu().numpy()
        yt = data[tgt]["Train"]["y"].cpu().numpy()
        xt_oos = data[tgt]["Test"]["x"].cpu().numpy()
        yt_oos = data[tgt]["Test"]["y"].cpu().numpy()
        return xs, ys, xt, yt, xt_oos, yt_oos

    def _load_dict_benchmark(self, source_idx, target_idx, oos):
        data = self._read_pickle_or_numpy()
        xs, ys = data[self.domain_names[source_idx]]
        xt, yt = data[self.domain_names[target_idx]]
        if self.args.benchmark.lower() == "tdr":
            xs, ys, _, _ = self._stratified_split(xs, ys, train=oos)
        xt, yt, xt_oos, yt_oos = self._stratified_split(xt, yt, train=oos)
        return xs, ys, xt, yt, xt_oos, yt_oos

    def _file_path(self):
        return os.path.join(self.args.data_path, self.info["file"])

    def _read_numpy(self):
        return nx.load(self._file_path())

    def _read_pickle(self):
        with open(self._file_path(), "rb") as f:
            return pickle.load(f)

    def _read_pickle_or_numpy(self):
        if self.info.get("is_pickle", False):
            return self._read_pickle()
        return self._read_numpy()

    def _read_fold_json(self):
        with open(os.path.join(self.args.data_path, self.info["fold"]), "r") as f:
            return json.load(f)

    def _fold_indices(self, fold_dict, domain_idx):
        return nx.concatenate([fold_dict[f"Domain {domain_idx+1}"][f"Fold {f}"] for f in range(1, 6)])

    #transforms

    def _minmax_scale(self, X):
        return (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0) + 1e-8)

    def _zscore(self, x):
        return (x - x.mean(0)) / (x.std(0) + 1e-8)

    def _center_features(self, x, y):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        if isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        x = x - x.mean(axis=0, keepdims=True)
        return x, y

    def _encode_labels(self, *label_arrays):
        all_y = nx.concatenate(label_arrays)
        le = LabelEncoder()
        le.fit(all_y)
        return [le.transform(y) for y in label_arrays]

    def _to_device(self, x, y):
        x = torch.from_numpy(x) if isinstance(x, nx.ndarray) else x
        y = torch.from_numpy(y) if isinstance(y, nx.ndarray) else y
        return x.float().to(self.args.device), y.long().to(self.args.device)

    def _stratified_split(self, x, y, train=0.8):
        rng = nx.random.RandomState(self.random_state)
        train_idx, test_idx = [], []
        for c in nx.unique(y):
            idx = nx.where(y == c)[0]
            rng.shuffle(idx)
            n_train = int(len(idx) * train)
            train_idx.extend(idx[:n_train])
            test_idx.extend(idx[n_train:])
        train_idx = nx.array(train_idx)
        test_idx = nx.array(test_idx)
        return x[train_idx], y[train_idx], x[test_idx], y[test_idx]