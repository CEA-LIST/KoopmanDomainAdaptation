import torch
import numpy as nx
from src.ot_solvers import OptimalTransportSolver 
from src.models import MultiLayerPerceptron
from Baselines.GMMOT.models import WeightedShallowNeuralNet  

class DoDynIso:
    def __init__(self, Xs, Xt, Ys, Yt, pi, eps=1e-2, ws=None, wt=None, k=2,     sigma=1,  eta=1, 
                 mcs=100, optim='adam', lr=1e-3, train_lambda=False, verbose=True, device=None):
        
        self.device = device if device else ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float32
        self.Xs, self.Ys = self._to_tensor(Xs), self._to_tensor(Ys)
        self.Xt, self.Yt = self._to_tensor(Xt), self._to_tensor(Yt) if Yt is not None else None
        self.ns, self.d = self.Xs.shape
        self.nt = self.Xt.shape[0]
        self.k = k
        self.sigma = sigma
        self.eta = eta
        self.mcs = mcs
        self.train_lambda = train_lambda
        self.verbose = verbose

        if pi is None:
            solver = OptimalTransportSolver(eps=eps, device=self.device)
            self.pi = self._to_tensor(
                solver.fit(self.Xs.cpu(),      self.Xt.cpu(),self.Ys.cpu() if self.Ys is not None else None,
                           self.Yt.cpu() if self.Yt is not None else None, oracle=False, C=None, gmm=False)
                           )
        else:
            self.pi = self._to_tensor(pi)

        self.ws = (torch.ones(self.ns) / self.ns).to(self.device) if ws is None else self._to_tensor(ws)
        self.wt = (torch.ones(self.nt) / self.nt).to(self.device) if wt is None else self._to_tensor(wt)

        self.theta_S = torch.nn.Parameter(torch.randn(self.ns, self.k, device=self.device))
        self.theta_T = torch.nn.Parameter(torch.randn(self.nt, self.k, device=self.device))
        
        self.u = torch.nn.Parameter(torch.ones(self.k, device=self.device, dtype=self.dtype)) if self.train_lambda else None    # u (varphi in Eq. 80): to learn eigenvalues 
        self.clf = MultiLayerPerceptron(input_dim=self.k, output_dim=torch.unique(self.Ys).numel()).to(self.device)
        self.criterion = torch.nn.CrossEntropyLoss()
        #learnable coordinates
        self.koop_coords = [self.theta_S, self.theta_T]

        if self.train_lambda:
            self.koop_coords.append(self.u)    
        
        if optim.lower() == 'adam':
            self.optimizer = torch.optim.Adam([
                {'params': self.koop_coords, 'lr': lr},
                {'params': list(self.clf.parameters()),  'lr': lr}])
        else:
            self.optimizer = torch.optim.SGD([
                {'params': self.koop_coords, 'lr': lr},
                {'params': list(self.clf.parameters()),  'lr': lr},
            ], momentum=0.9, weight_decay=5e-4, nesterov=True)
            
    def _to_tensor(self, x):
        if isinstance(x, nx.ndarray):
            x = torch.from_numpy(x)
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be narray or Tensor")
        return x.to(device=self.device, dtype=self.dtype)

    def _gaussian(self, x, mu_k):
        dist = torch.sum((x-mu_k) ** 2, dim=-1, keepdim=True)
        a = ((2*torch.pi*self.sigma**2) ** (-self.d/2))
        return a * torch.exp(-dist / (2*self.sigma**2))

    def _lambda_(self):
        if self.train_lambda:
            return 1 - 0.2 * torch.sigmoid(self.u)
        return torch.ones(self.k, device=self.device, dtype=self.dtype)
    
    def _operator_loss(self, MSS, MST, MTS, MTT):
        #operator fixed-point residual (Eq. 14)
        lamda = self._lambda_() if self.train_lambda else 1.0
        rec_s = MSS@(self.pi @ self.theta_T) + MST@(self.pi.T @ self.theta_S)
        rec_t = MTS@(self.pi @ self.theta_T) + MTT @(self.pi.T @ self.theta_S)
        return torch.sum((lamda * self.theta_S - rec_s) ** 2) + torch.sum((lamda * self.theta_T - rec_t) ** 2)
    
    def _orthogonality(self):
        Theta = torch.cat([self.theta_S, self.theta_T], dim=0)
        Theta = Theta / (Theta.norm(dim=0, keepdim=True) + 1e-8)
        G = Theta.T @ Theta
        I = torch.eye(self.k, device=self.device, dtype=self.dtype)
        return torch.norm((G - I), 'fro') ** 2
    
    def _overlap_matx(self):  #MC estimate of overlap matrices (Eq. 13a, 13b)
        device= self.device
        sigma = self.sigma
        sigma2 = torch.tensor(sigma**2, device=device, dtype=self.dtype)
        log_a = -(self.d / 2) * torch.log(2 * torch.pi * sigma2)

        MSS = torch.zeros(self.ns, self.ns, device=device)
        MST = torch.zeros(self.ns, self.nt, device=device)
        MTS = torch.zeros(self.nt, self.ns, device=device)
        MTT = torch.zeros(self.nt, self.nt, device=device)
        log_ws = torch.log(self.ws+1e-12)
        log_wt = torch.log(self.wt+1e-12)

        for i in range(self.ns):
            mu_xi = self.Xs[i]
            xi = mu_xi + sigma * torch.randn(self.mcs, self.d, device=device)
            dist_xs = torch.sum((xi.unsqueeze(1) - self.Xs.unsqueeze(0)) ** 2, dim=2)
            dist_xt = torch.sum((xi.unsqueeze(1) - self.Xt.unsqueeze(0)) ** 2, dim=2)

            log_Pskx = log_a - dist_xs / (2*(sigma**2))
            log_Ptkx = log_a - dist_xt / (2*(sigma**2))
            log_PSx = torch.logsumexp(log_Pskx + log_ws, dim=1, keepdim=True)
            log_PTx = torch.logsumexp(log_Ptkx + log_wt, dim=1, keepdim=True)
            log_denom_x = torch.logsumexp(torch.cat([log_PSx, log_PTx], dim=1), dim=1, keepdim=True)
            gSx = torch.exp(log_Pskx - log_denom_x)
            gTx = torch.exp(log_Ptkx - log_denom_x)

            MSS[i] = gSx.mean(dim=0)
            MST[i] = gTx.mean(dim=0)
        
        for j in range(self.nt):
            mu_yj = self.Xt[j]
            yj = mu_yj + sigma * torch.randn(self.mcs, self.d, device=device)
            dist_ys = torch.sum((yj.unsqueeze(1) - self.Xs.unsqueeze(0)) ** 2, dim=2)
            dist_yt = torch.sum((yj.unsqueeze(1) - self.Xt.unsqueeze(0)) ** 2, dim=2)

            log_Psky = log_a - dist_ys/(2*(sigma**2))
            log_Ptky = log_a - dist_yt/(2*(sigma**2))
            log_PSy = torch.logsumexp(log_Psky + log_ws, dim=1, keepdim=True)
            log_PTy = torch.logsumexp(log_Ptky + log_wt, dim=1, keepdim=True)
            log_denom_y = torch.logsumexp(torch.cat([log_PSy, log_PTy], dim=1), dim=1, keepdim=True)
            gSy = torch.exp(log_Psky - log_denom_y)
            gTy = torch.exp(log_Ptky - log_denom_y)

            MTS[j] = gSy.mean(dim=0)
            MTT[j] = gTy.mean(dim=0)
        return MSS, MST, MTS, MTT
    
    def _reconstruct_f(self, x=None, mb_size=64):
        #we can reconstruct f pointwise even for out-of-sample (Eq. 12)
        if x is None:
            X = torch.cat([self.Xs, self.Xt], dim=0)
        else:
            X = self._to_tensor(x)
            if X.dim() == 1:
                X = X.unsqueeze(0)
        device = self.device
        sigma = self.sigma
        sigmaSQR = torch.tensor(sigma**2, device=device, dtype=self.dtype)
        log_a = -(self.d / 2) * torch.log(2 * torch.pi * sigmaSQR)
        log_ws = torch.log(self.ws + 1e-12)
        log_wt = torch.log(self.wt + 1e-12)
        lamda = self._lambda_()
        pi_theta_T = self.pi @ self.theta_T
        piT_theta_S = self.pi.T @ self.theta_S
        fs = []
        for i in range(0, X.shape[0], mb_size):
            X_mb = X[i:i + mb_size]
            dist_xs = torch.sum((X_mb.unsqueeze(1) - self.Xs.unsqueeze(0)) ** 2, dim=2)
            dist_xt = torch.sum((X_mb.unsqueeze(1) - self.Xt.unsqueeze(0)) ** 2, dim=2)
            log_Ps_x = log_a - dist_xs / (2 * sigmaSQR)
            log_Pt_x = log_a - dist_xt / (2 * sigmaSQR)
            log_PS = torch.logsumexp(log_Ps_x + log_ws, dim=1, keepdim=True)
            log_PT = torch.logsumexp(log_Pt_x + log_wt, dim=1, keepdim=True)
            log_denom = torch.logsumexp(torch.cat([log_PS, log_PT], dim=1), dim=1, keepdim=True)
            gS = torch.exp(log_Ps_x - log_denom)
            gT = torch.exp(log_Pt_x - log_denom)
            f_ = (gS @ pi_theta_T + gT @ piT_theta_S) / lamda
            fs.append(f_)
        return torch.cat(fs, dim=0)
    
    def fit(self, n_iters=1000, print_every=100):
        self.log = {'Operator loss': [], 'Clf loss':[], 'Acc':[], 'Lambda': [], 'u': []}
        self.clf.train()
        with torch.no_grad():
            MSS, MST, MTS, MTT = self._overlap_matx()
        for it in range(n_iters):
            self.optimizer.zero_grad()
            self.f = self._reconstruct_f()
            fx, fy = self.f[:self.ns], self.f[self.ns:]
            logits, _ = self.clf(fx.to(self.device))
            task_loss = self.criterion(logits, self.Ys.to(self.device).long())
            task_accuracy = (logits.argmax(dim=1) == self.Ys.to(self.device)).float().mean().item()
            loss = (self._operator_loss(MSS, MST, MTS, MTT)) + self.eta * task_loss  #+ 0.1 * self._orthogonality()
            loss.backward()
            self.optimizer.step()
            lamdas = self._lambda_().detach().cpu().numpy().copy()
            self.log['Lambda'].append(lamdas)
            if self.train_lambda:
                self.log['u'].append(self.u.detach().cpu().numpy().copy())

            if self.verbose and (it % print_every == 0 or it == n_iters - 1):
                print(
                    f"[Iter {it}] | Lambda = {nx.array2string(lamdas, precision=4)} | "
                    f"Operator Loss = {(loss-self.eta*task_loss).item():.6e} |  "
                    f"Task Loss = {(task_loss).item():.6e} | Acc = {task_accuracy * 100 : .2e}"
                )

            self.log['Operator loss'].append((loss-self.eta*task_loss).item())
            self.log['Clf loss'].append((task_loss).item())
        return self

    def get_coordinates(self):
        Theta = torch.cat([self.theta_S, self.theta_T], dim=0)
        return Theta
    
    def target_pred(self, x_os=None, y_os=None):
        if x_os is not None and y_os is not None:
            fxs, fxt = None, self._reconstruct_f(x_os)
            ys, yt = None, y_os
        else:    
            fx = self._reconstruct_f()
            fxs, fxt =fx[:self.ns], fx[self.ns:]
            ys, yt = self.Ys, self.Yt
        
        self.clf.eval()
        with torch.no_grad():
            #logits_s, _ = self.clf(fxs.to(self.device))
            logits_t, _ = self.clf(fxt.to(self.device))
            #source_accuracy = (logits_s.argmax(dim=1) == ys.to(self.device)).float().mean().item()
            target_accuracy = (logits_t.argmax(dim=1) == yt.to(self.device)).float().mean().item()
            print(f" Target accuracy = {target_accuracy * 100 : .2e}")
        return target_accuracy


class DoDynGMM_:
    def __init__(self, mS, mT, vS, vT, wS, wT, yS, Yt_raw=None, pi=None,
                 eps=1e-2,
                 k=2, eta=1.0, mcs=100, lr_theta=1e-3, device=None,
                 train_lambda=True, clf_lr=1e-4, clf_l2=0.0, clf_momentum=0.9,
                 clf_optimizer='sgd', clf_max_norm=None):
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float32
        t = lambda x: None if x is None else (
            torch.from_numpy(x) if isinstance(x, nx.ndarray) else x
        ).to(self.device, self.dtype)

        self.Xs, self.Xt = t(mS), t(mT)
        self.vS, self.vT = t(vS), t(vT)
        self.ws, self.wt = t(wS), t(wT)
        self.yS_soft = t(yS)
        self.Ys = self.yS_soft.argmax(dim=1).long()
        self.Yt = Yt_raw
        self.ns, self.d = self.Xs.shape
        self.nt = self.Xt.shape[0]
        self.k, self.eta, self.mcs = k, eta, mcs
        self.train_lambda = train_lambda
        if pi is None:
            solver = OptimalTransportSolver(eps=eps, device=self.device)
            pi = solver.fit(mS=mS, vS=vS, wS=wS, mT=mT, vT=vT, wT=wT, gmm=True)
        self.pi = t(pi)
        self.theta_S = torch.nn.Parameter(torch.randn(self.ns, self.k, device=self.device))
        self.theta_T = torch.nn.Parameter(torch.randn(self.nt, self.k, device=self.device))
        self.u = torch.nn.Parameter(torch.ones(self.k, device=self.device, dtype=self.dtype)) if self.train_lambda else None
        n_classes = int(self.yS_soft.shape[1])
        self.clf = WeightedShallowNeuralNet(n_features=self.k, n_classes=n_classes,
        learning_rate=clf_lr,      l2_penalty=clf_l2,        momentum=clf_momentum,
        optimizer_name=clf_optimizer,        max_norm=clf_max_norm).to(self.device)
        koop_coords = [self.theta_S, self.theta_T]
        if self.train_lambda:
            koop_coords.append(self.u)

        self.opt_clf = self.clf.configure_optimizers()
        self.opt_theta = torch.optim.Adam(koop_coords, lr=lr_theta)

    @staticmethod
    def _log_gauss_diag(x, m, v, eps=1e-12):
        vv = v.clamp_min(eps)
        log_norm = -0.5 * torch.log(2.0 * torch.pi * vv).sum(dim=1)
        diff2 = (x.unsqueeze(1) - m.unsqueeze(0)) ** 2
        return -0.5 * (diff2 / vv.unsqueeze(0)).sum(dim=2) + log_norm.unsqueeze(0)

    def _lambda_(self):
            if self.train_lambda:
                return 1.0 - 0.2 * torch.sigmoid(self.u)
            return torch.ones(self.k, device=self.device, dtype=self.dtype)

    def _operator_loss(self, MSS, MST, MTS, MTT):
        lamda = self._lambda_() if self.train_lambda else 1.0
        rec_s = MSS @ (self.pi @ self.theta_T) + MST @ (self.pi.T @ self.theta_S)
        rec_t = MTS @ (self.pi @ self.theta_T) + MTT @ (self.pi.T @ self.theta_S)
        return ((lamda*self.theta_S - rec_s) ** 2).sum() + ((lamda*self.theta_T - rec_t) ** 2).sum()

    def _overlap_matx(self):
        lw_s, lw_t = torch.log(self.ws + 1e-12), torch.log(self.wt + 1e-12)
        MSS = torch.zeros(self.ns, self.ns, device=self.device, dtype=self.dtype)
        MST = torch.zeros(self.ns, self.nt, device=self.device, dtype=self.dtype)
        MTS = torch.zeros(self.nt, self.ns, device=self.device, dtype=self.dtype)
        MTT = torch.zeros(self.nt, self.nt, device=self.device, dtype=self.dtype)
        for i in range(self.ns):
            s = torch.sqrt(self.vS[i].clamp_min(1e-12))
            xi = self.Xs[i] + s * torch.randn(self.mcs, self.d, device=self.device, dtype=self.dtype)
            lp_s = self._log_gauss_diag(xi, self.Xs, self.vS)
            lp_t = self._log_gauss_diag(xi, self.Xt, self.vT)
            den = torch.logsumexp(torch.cat([torch.logsumexp(lp_s + lw_s, 1, True),
                                             torch.logsumexp(lp_t + lw_t, 1, True)], 1), 1, True)
            MSS[i] = torch.exp(lp_s - den).mean(0)
            MST[i] = torch.exp(lp_t - den).mean(0)
        for j in range(self.nt):
            s = torch.sqrt(self.vT[j].clamp_min(1e-12))
            yj = self.Xt[j] + s * torch.randn(self.mcs, self.d, device=self.device, dtype=self.dtype)
            lp_s = self._log_gauss_diag(yj, self.Xs, self.vS)
            lp_t = self._log_gauss_diag(yj, self.Xt, self.vT)
            den = torch.logsumexp(torch.cat([torch.logsumexp(lp_s + lw_s, 1, True),
                                             torch.logsumexp(lp_t + lw_t, 1, True)], 1), 1, True)
            MTS[j] = torch.exp(lp_s - den).mean(0)
            MTT[j] = torch.exp(lp_t - den).mean(0)
        return MSS, MST, MTS, MTT

    def _reconstruct_f_log(self, x=None):
        X = torch.cat([self.Xs, self.Xt], 0) if x is None else (
            torch.from_numpy(x) if isinstance(x, nx.ndarray) else x).to(self.device, self.dtype)
        if X.dim() == 1:
            X = X.unsqueeze(0)
        lamda = self._lambda_()
        lw_s, lw_t = torch.log(self.ws + 1e-12), torch.log(self.wt + 1e-12)
        lp_s = self._log_gauss_diag(X, self.Xs, self.vS)
        lp_t = self._log_gauss_diag(X, self.Xt, self.vT)
        den = torch.logsumexp(torch.cat([torch.logsumexp(lp_s + lw_s, 1, True),
                                         torch.logsumexp(lp_t + lw_t, 1, True)], 1), 1, True)
        gS = torch.exp(lp_s - den)
        gT = torch.exp(lp_t - den)
        return (gS @ (self.pi @ self.theta_T) + gT @ (self.pi.T @ self.theta_S)) / lamda

    def _weighted_task_loss(self, logits):
        Lvec = self.clf.loss_fn(input=logits, target=self.Ys)
        w = self.ws / (self.ws.sum() + 1e-9)
        return (Lvec * w).sum()

    def fit(self, n_iters=20000, print_every=500):
        self.log = {'Operator loss': [], 'Clf loss':[], 'Acc':[], 'Lambda': [], 'u': []}
        self.clf.train()
        with torch.no_grad():
            MSS, MST, MTS, MTT = self._overlap_matx()
        for it in range(n_iters):
            self.opt_theta.zero_grad(); self.opt_clf.zero_grad()
            f = self._reconstruct_f_log()
            logits = self.clf(f[:self.ns].to(self.device))
            task_loss = self._weighted_task_loss(logits)
            op_loss = self._operator_loss(MSS, MST, MTS, MTT)
            (op_loss + self.eta * task_loss).backward()
            self.opt_theta.step(); self.opt_clf.step()
            lamdas = self._lambda_().detach().cpu().numpy().copy()
            self.log['Lambda'].append(lamdas)
            if self.train_lambda:
                self.log['u'].append(self.u.detach().cpu().numpy().copy())
            if it % print_every == 0 or it == n_iters - 1:
                acc = (logits.argmax(1) == self.Ys).float().mean().item()
                print(f"[Iter {it}] Operator={op_loss.item():.4e} "
                      f"Task={task_loss.item():.4e} Acc={acc*100:.2f}")
            self.log['Operator loss'].append(op_loss.item())
            self.log['Clf loss'].append(task_loss.item())
        return self

    def target_pred(self, x_os=None, y_os=None):
        if x_os is not None and y_os is not None:
            fxt, yt = self._reconstruct_f_log(x_os), y_os
        else:
            fxt, yt = self._reconstruct_f_log()[self.ns:], self.Yt
        self.clf.eval()
        with torch.no_grad():
            logits_t = self.clf(fxt.to(self.device))
            acc = (logits_t.argmax(1) == yt.to(self.device)).float().mean().item()
        print(f" Target accuracy = {acc*100:.2f}")
        return acc

class DoDynGMM:
    def __init__(self, mS, mT, vS, vT, wS, wT, yS, Yt_raw=None, pi=None,
                 k=2, eta=1.0, mcs=100, lr_theta=1e-3, device=None,
                 train_lambda=True, clf_lr=1e-4, clf_l2=0.0, clf_momentum=0.9,
                 clf_optimizer='sgd', clf_max_norm=None):
        
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.dtype = torch.float32
        t = lambda x: None if x is None else (
            torch.from_numpy(x) if isinstance(x, nx.ndarray) else x
        ).to(self.device, self.dtype)

        self.Xs, self.Xt = t(mS), t(mT)              
        self.vS, self.vT = t(vS), t(vT)                 
        self.ws, self.wt = t(wS), t(wT)                 
        self.yS_soft = t(yS)                            
        self.Ys = self.yS_soft.argmax(dim=1).long()     
        self.Yt = Yt_raw
        self.ns, self.d = self.Xs.shape
        self.nt = self.Xt.shape[0]
        self.k, self.eta, self.mcs = k, eta, mcs
        self.train_lambda = train_lambda
        if pi is None:
            raise ValueError("Pass the GMMOTDA OT plan (otda.ot_plan).")
        self.pi = t(pi)                                 
        self.theta_S = torch.nn.Parameter(torch.randn(self.ns, self.k, device=self.device))
        self.theta_T = torch.nn.Parameter(torch.randn(self.nt, self.k, device=self.device))
        self.u = torch.nn.Parameter(torch.ones(self.k, device=self.device, dtype=self.dtype)) if self.train_lambda else None
        n_classes = int(self.yS_soft.shape[1])
        self.clf = WeightedShallowNeuralNet(n_features=self.k, n_classes=n_classes,
        learning_rate=clf_lr,      l2_penalty=clf_l2,        momentum=clf_momentum,
        optimizer_name=clf_optimizer,        max_norm=clf_max_norm).to(self.device)
        koop_coords = [self.theta_S, self.theta_T]
        if self.train_lambda:
            koop_coords.append(self.u)    

        self.opt_clf = self.clf.configure_optimizers()  
        self.opt_theta = torch.optim.Adam(koop_coords, lr=lr_theta)

    @staticmethod
    def _log_gauss_diag(x, m, v, eps=1e-12):
        vv = v.clamp_min(eps)
        log_norm = -0.5 * torch.log(2.0 * torch.pi * vv).sum(dim=1)
        diff2 = (x.unsqueeze(1) - m.unsqueeze(0)) ** 2
        return -0.5 * (diff2 / vv.unsqueeze(0)).sum(dim=2) + log_norm.unsqueeze(0)

    def _lambda_(self):
            if self.train_lambda:
                return 1.0 - 0.2 * torch.sigmoid(self.u)
            return torch.ones(self.k, device=self.device, dtype=self.dtype)

    def _operator_loss(self, MSS, MST, MTS, MTT):
        lamda = self._lambda_() if self.train_lambda else 1.0
        rec_s = MSS @ (self.pi @ self.theta_T) + MST @ (self.pi.T @ self.theta_S)
        rec_t = MTS @ (self.pi @ self.theta_T) + MTT @ (self.pi.T @ self.theta_S)
        return ((lamda*self.theta_S - rec_s) ** 2).sum() + ((lamda*self.theta_T - rec_t) ** 2).sum()

    def _overlap_matx_log(self):
        lw_s, lw_t = torch.log(self.ws + 1e-12), torch.log(self.wt + 1e-12)
        MSS = torch.zeros(self.ns, self.ns, device=self.device, dtype=self.dtype)
        MST = torch.zeros(self.ns, self.nt, device=self.device, dtype=self.dtype)
        MTS = torch.zeros(self.nt, self.ns, device=self.device, dtype=self.dtype)
        MTT = torch.zeros(self.nt, self.nt, device=self.device, dtype=self.dtype)
        for i in range(self.ns):
            s = torch.sqrt(self.vS[i].clamp_min(1e-12))
            xi = self.Xs[i] + s * torch.randn(self.mcs, self.d, device=self.device, dtype=self.dtype)
            lp_s = self._log_gauss_diag(xi, self.Xs, self.vS)
            lp_t = self._log_gauss_diag(xi, self.Xt, self.vT)
            den = torch.logsumexp(torch.cat([torch.logsumexp(lp_s + lw_s, 1, True),
                                             torch.logsumexp(lp_t + lw_t, 1, True)], 1), 1, True)
            MSS[i] = torch.exp(lp_s - den).mean(0)
            MST[i] = torch.exp(lp_t - den).mean(0)
        for j in range(self.nt):
            s = torch.sqrt(self.vT[j].clamp_min(1e-12))
            yj = self.Xt[j] + s * torch.randn(self.mcs, self.d, device=self.device, dtype=self.dtype)
            lp_s = self._log_gauss_diag(yj, self.Xs, self.vS)
            lp_t = self._log_gauss_diag(yj, self.Xt, self.vT)
            den = torch.logsumexp(torch.cat([torch.logsumexp(lp_s + lw_s, 1, True),
                                             torch.logsumexp(lp_t + lw_t, 1, True)], 1), 1, True)
            MTS[j] = torch.exp(lp_s - den).mean(0)
            MTT[j] = torch.exp(lp_t - den).mean(0)
        return MSS, MST, MTS, MTT

    def _reconstruct_f_log(self, x=None):
        X = torch.cat([self.Xs, self.Xt], 0) if x is None else (
            torch.from_numpy(x) if isinstance(x, nx.ndarray) else x).to(self.device, self.dtype)
        if X.dim() == 1:
            X = X.unsqueeze(0)
        lamda = self._lambda_()
        lw_s, lw_t = torch.log(self.ws + 1e-12), torch.log(self.wt + 1e-12)
        lp_s = self._log_gauss_diag(X, self.Xs, self.vS)
        lp_t = self._log_gauss_diag(X, self.Xt, self.vT)
        den = torch.logsumexp(torch.cat([torch.logsumexp(lp_s + lw_s, 1, True),
                                         torch.logsumexp(lp_t + lw_t, 1, True)], 1), 1, True)
        gS = torch.exp(lp_s - den)
        gT = torch.exp(lp_t - den)
        return (gS @ (self.pi @ self.theta_T) + gT @ (self.pi.T @ self.theta_S)) / lamda

    def _weighted_task_loss(self, logits):
        Lvec = self.clf.loss_fn(input=logits, target=self.Ys)          
        w = self.ws / (self.ws.sum() + 1e-9)
        return (Lvec * w).sum()

    def fit(self, n_iters=20000, print_every=500):
        self.log = {'Operator loss': [], 'Clf loss':[], 'Acc':[], 'Lambda': [], 'u': []}
        self.clf.train()
        with torch.no_grad():
            MSS, MST, MTS, MTT = self._overlap_matx_log()
        for it in range(n_iters):
            self.opt_theta.zero_grad(); self.opt_clf.zero_grad()
            f = self._reconstruct_f_log()
            logits = self.clf(f[:self.ns].to(self.device))           
            task_loss = self._weighted_task_loss(logits)
            op_loss = self._operator_loss(MSS, MST, MTS, MTT)
            (op_loss + self.eta * task_loss).backward()
            self.opt_theta.step(); self.opt_clf.step()
            lamdas = self._lambda_().detach().cpu().numpy().copy()
            self.log['Lambda'].append(lamdas)
            if self.train_lambda:
                self.log['u'].append(self.u.detach().cpu().numpy().copy())
            if it % print_every == 0 or it == n_iters - 1:
                acc = (logits.argmax(1) == self.Ys).float().mean().item()
                print(f"[Iter {it}] Operator={op_loss.item():.4e} "
                      f"Task={task_loss.item():.4e} Acc={acc*100:.2f}")
            self.log['Operator loss'].append(op_loss.item())
            self.log['Clf loss'].append(task_loss.item())
        return self

    def target_pred(self, x_os=None, y_os=None):
        if x_os is not None and y_os is not None:
            fxt, yt = self._reconstruct_f_log(x_os), y_os
        else:
            fxt, yt = self._reconstruct_f_log()[self.ns:], self.Yt
        self.clf.eval()
        with torch.no_grad():
            logits_t = self.clf(fxt.to(self.device))                 
            acc = (logits_t.argmax(1) == yt.to(self.device)).float().mean().item()
        print(f" Target accuracy = {acc*100:.2f}")
        return acc