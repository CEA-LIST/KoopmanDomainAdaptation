import torch
import ot
import numpy as np

def sinkhorn_(a, b, M, reg_e, numItermax=1000, stopThr=1e-9, device='cuda:0'):
    
    a = torch.tensor(a, dtype=torch.float32, device=device) if not isinstance(a, torch.Tensor) else a.to(dtype=torch.float32, device=device)
    b = torch.tensor(b, dtype=torch.float32, device=device) if not isinstance(b, torch.Tensor) else b.to(dtype=torch.float32, device=device)
    M = torch.tensor(M, dtype=torch.float32, device=device) if not isinstance(M, torch.Tensor) else M.to(dtype=torch.float32, device=device)
    
    ns = len(a)
    nt = len(b)

    u = torch.ones(ns, device=device, dtype=torch.float32) / ns
    v = torch.ones(nt, device=device, dtype=torch.float32) / nt
    K = torch.exp(- M / reg_e)
    Kp = (1 / a).view(-1, 1) * K

    cpt = 0
    err = 1
    while (err > stopThr and cpt < numItermax):
        uprev = u.clone()
        vprev = v.clone()

        KtU = K.t().matmul(u)
        v = torch.div(b.view(-1, 1), KtU.view(-1,1))
        u = 1. / Kp.matmul(v)

        if (torch.any(KtU == 0) or
            torch.any(torch.isnan(u)) or
            torch.any(torch.isnan(v))):
            u = uprev
            v = vprev

        if cpt % 100 == 0:
            transp = u.view(-1, 1) * K * v.view(1, -1)
            err = (transp.sum(dim=0) - b).norm(1)

        cpt += 1

    G = torch.matmul(torch.diag(u.view(-1)), torch.matmul(K, torch.diag(v.view(-1))))
    return G.detach().cpu().numpy()


def penalize_y(ys, yt, M, limit_max = np.inf):
    assert M.shape == (ys.shape[0], yt.shape[0]), "Expected cost matrix to have shape ({}, {})"
    _M = M.clone() if isinstance(M, torch.Tensor) else M.copy()
    classes = [c for c in np.unique(ys) if c != -1]
    for c in classes:
        idx_s = np.where((ys != c) & (ys != -1))[0]
        idx_t = np.where(yt == c)[0]
        for j in idx_t:
            _M[idx_s, j] = limit_max
    return _M


def ot_sinkhorn(XP, XQ, yP=None, yQ=None, oracle=False, reg=1e-3, limit_max=np.inf,
                            numItermax=1000, stopThr=1e-12, device='cuda:0' if torch.cuda.is_available() else 'cpu'):
    
    n_src = XP.shape[0]
    n_tgt = XQ.shape[0]
    a = np.ones(n_src) / n_src
    b = np.ones(n_tgt) / n_tgt
    #M = torch.cdist(X_src, X_tgt, p=2).numpy() ** 2
    M = ot.dist(XP, XQ, metric='sqeuclidean')
    M = ot.utils.cost_normalization(M, norm='max')
    if oracle and yP is not None and yQ is not None:
        M = penalize_y(ys=yP, yt=yQ, M=M, limit_max=limit_max)
    G = sinkhorn(a, b, M, reg, stopThr=stopThr, numItermax=numItermax, device=device)
    return G


def sinkhorn(p,q,C, epsilon,stopThr,numItermax,device):
    p = torch.tensor(p, dtype=torch.float32, device=device) if not isinstance(p, torch.Tensor) else p.to(dtype=torch.float32, device=device)
    q = torch.tensor(q, dtype=torch.float32, device=device) if not isinstance(q, torch.Tensor) else q.to(dtype=torch.float32, device=device)
    C = torch.tensor(C, dtype=torch.float32, device=device) if not isinstance(C, torch.Tensor) else C.to(dtype=torch.float32, device=device)  

    u = torch.ones_like(p).to(device)
    v = torch.ones_like(q).to(device)

    for i in range(numItermax): 
        u0, v0 = u, v
        K = _log_boltzmann_kernel(u, v, C,epsilon)
        u_ = torch.log(p + 1e-8) - torch.logsumexp(K, dim=1)
        u = epsilon * u_ + u

        K_t = _log_boltzmann_kernel(u, v, C,epsilon).transpose(-2, -1)
        v_ = torch.log(q + 1e-8) - torch.logsumexp(K_t, dim=1)
        v = epsilon * v_ + v

        diff = torch.sum(torch.abs(u - u0), dim=-1) + torch.sum(torch.abs(v - v0), dim=-1)
        mean_diff = torch.mean(diff)
                    
        if mean_diff.item() < stopThr:
            break
    K = _log_boltzmann_kernel(u, v, C,epsilon)
    pi = torch.exp(K)
    #cost = torch.sum(pi * C, dim=(-2, -1))

    return pi
    
def _log_boltzmann_kernel(u, v,C,epsilon):
    kernel = -C + u.unsqueeze(-1) + v.unsqueeze(-2)
    kernel /= epsilon
    return kernel

def ot_adjacency(G,  device='cuda:0'):
    if isinstance(G, np.ndarray):
        G = torch.from_numpy(G)
    G = G.to(device=device)
    n_src, n_tgt = G.shape
    A = torch.zeros((n_src + n_tgt, n_src + n_tgt), device=device)
    A[:n_src, n_src:] = G
    A[n_src:, :n_src] = G.T
    return A
