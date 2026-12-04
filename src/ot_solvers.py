import torch
import ot
import numpy as nx
from src.utils import oracle_cost

class OptimalTransportSolver:
    def __init__(self, eps=1e-2, numitermax=1000, stopthr=1e-12, penalty=nx.inf,
                 device=      'cuda:0' if torch.cuda.is_available() else 'cpu'):
        self.eps = eps
        self.numitermax = numitermax
        self.stopthr = stopthr
        self.penalty = penalty
        self.device = device
        self.pi = None

    @staticmethod
    def _log_boltzman_kernel(u, v, C, eps):
        k = -C + u.unsqueeze(-1) + v.unsqueeze(-2)
        k /= eps
        return k

    def log_sinkhorn_(self, a, b, C, eps, stopthr, numitermax, thr, device):
        #we implement sinkhorn (solver of Eq. 4) in log-space for stability at small eps
        a = torch.tensor(a, dtype=torch.float32, device=device) if not isinstance(a, torch.Tensor) else a.to(dtype=torch.float32, device=device)
        b = torch.tensor(b, dtype=torch.float32, device=device) if not isinstance(b, torch.Tensor) else b.to(dtype=torch.float32, device=device)
        C = torch.tensor(C, dtype=torch.float32, device=device) if not isinstance(C, torch.Tensor) else C.to(dtype=torch.float32, device=device)
        u, v = torch.ones_like(a).to(device), torch.ones_like(b).to(device)

        for it in range(numitermax):
            u0, v0 = u, v
            K = self._log_boltzman_kernel(u, v, C, eps)
            u_ = torch.log(a + thr) - torch.logsumexp(K, dim=1)
            u = u + eps * u_
            Kt = self._log_boltzman_kernel(u, v, C, eps).transpose(-2, -1)
            v_ = torch.log(b + thr) - torch.logsumexp(Kt, dim=1)
            v = v + eps * v_

            err = torch.mean(torch.sum(torch.abs(u-u0), dim=-1) + torch.sum(torch.abs(v-v0), dim=-1))
            if err.item() < stopthr:
                break

        K = self._log_boltzman_kernel(u, v, C, eps)
        pi = torch.exp(K)
        #cost = torch.sum(pi * C, dim=(-2, -1))
        return pi

    def gmmotda_sinkhorn(self, a, b, C, reg_e, numitermax=1000, stopthr=1e-12, thr=1e-8):
        C_norm = C / C.max()
        pi = self.log_sinkhorn_(a, b, C_norm, reg_e, stopthr, numitermax, thr, device='cpu')
        return pi

    def fit(self, XP=None, XQ=None, YP=None, YQ=None, mS=None, vS=None, wS=None, mT=None, 
            vT=None, wT=None,   C=None, oracle=False,     normalize=True,     gmm=False):
        
        if gmm:
            mS = torch.as_tensor(mS, dtype=torch.float32)
            mT = torch.as_tensor(mT, dtype=torch.float32)
            sS = torch.sqrt(torch.as_tensor(vS, dtype=torch.float32).clamp_min(1e-12))
            sT = torch.sqrt(torch.as_tensor(vT, dtype=torch.float32).clamp_min(1e-12))
            wS = torch.as_tensor(wS, dtype=torch.float32)
            wT = torch.as_tensor(wT, dtype=torch.float32)

            C = torch.cdist(mS, mT, p=2) ** 2 + torch.cdist(sS, sT, p=2) ** 2 #Bures cost
            if normalize:
                C = C / C.max().clamp_min(1e-12)
            wS = wS / wS.sum()
            wT = wT / wT.sum()
            self.pi = self.log_sinkhorn_(wS, wT, C, self.eps, self.stopthr,
                            self.numitermax, thr=1e-8, device=self.device)
        else:
            ns, nt = XP.shape[0],       XQ.shape[0]
            a, b = nx.ones(ns)/ns,   nx.ones(nt)/nt
            if C is None:
                C = ot.utils.cost_normalization(ot.dist(XP, XQ, metric='sqeuclidean'), norm='max')

            if oracle and YQ is not None:
                # oracle cost, unused in our experiments as we lack target labels
                #it controls transport leakage, (see approximate domain invariance Prop. 2 in the paper)
                C = oracle_cost(YP, YQ, C, self.penalty)
            self.pi = self.log_sinkhorn_(a, b, C, self.eps, self.stopthr,
                            self.numitermax, thr=1e-8, device=self.device)
        return self.pi
