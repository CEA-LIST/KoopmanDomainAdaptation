import torch
import numpy as np
from NeuralSPOT.models import MultiLayerPerceptron, FNet
from NeuralSPOT.ot_solvers import ot_sinkhorn, sinkhorn_, ot_adjacency
from packaging.version import parse as parse_version
sp_version = parse_version(np.__version__)


class NeuralSPOT:
    def __init__(self, XP, XQ, YP=None, YQ=None,       oracle=False, ot_plan=None, n_component=4, reg_e=0.01, lamda=0.1, beta=0.1, optimizer_name='SGD', 
                 lr=1e-3, drop_first=True, sched_lr=False, verbose=True, dtype=torch.float32, device= 'cuda:0' if torch.cuda.is_available() else 'cpu'):
        
        self.device = device
        self.dtype = dtype
        self.XP, self.XQ = self._to_tensor(XP), self._to_tensor(XQ)
        self.YP, self.YQ = self._to_tensor(YP), self._to_tensor(YQ) if YQ is not None else None
        self.nP, self.nQ = XP.shape[0], XQ.shape[0]
        self.d = XP.shape[1]
        self.oracle = oracle
        self.reg_e = reg_e
        self.k = n_component
        self.lamda = lamda
        self.beta = beta
        self.optimizer_name = optimizer_name
        self.lr = lr
        self.drop_first = drop_first
        self.sched_lr = sched_lr
        self.verbose = verbose
        #if self.drop_first == True:
        #    self.k +=1

        if ot_plan is None:
            self.ot_plan = self._to_tensor(
                ot_sinkhorn(XP=self.XP.cpu(), 
                XQ=self.XQ.cpu(), 
                yP=self.YP.cpu() if self.YP is not None else None, 
                yQ=self.YQ.cpu() if self.YQ is not None else None,
                oracle=self.oracle,
                reg=self.reg_e,
                device=self.device))
            self.adjacency = ot_adjacency(self.ot_plan)
        else:
            self.ot_plan = self._to_tensor(ot_plan)
            self.adjacency = ot_adjacency(self.ot_plan)      

        self.n_nodes = self.adjacency.shape[0]
        self.I = torch.eye(self.k, device=self.device, dtype=self.dtype)
        self.SpotNet = FNet(k=self.k, d=self.d).to(device=self.device, dtype=self.dtype)
        self.classifier = MultiLayerPerceptron(input_dim=self.k, output_dim=torch.unique(self.YP).numel()).to(self.device, self.dtype)
        self.criterion = torch.nn.CrossEntropyLoss()

        if self.optimizer_name.lower() == 'sgd':
            self.optimizer = torch.optim.SGD(list(self.SpotNet.parameters()) + list(self.classifier.parameters()), lr= self.lr)
            
        else:
            self.optimizer = torch.optim.Adam(list(self.SpotNet.parameters()) + list(self.classifier.parameters()), lr= self.lr)

        if self.sched_lr:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer)

    def _to_tensor(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be ndarray or Tensor")
        return x.to(device=self.device, dtype=self.dtype)

    def SpectralLoss(self, F):
        n = self.ot_plan.shape[0]
        FP = F[:self.nP]   
        FQ = F[self.nP:]
        FtF = F.T @ F
        #print(FP.shape)
        #print(FQ.shape)    
        reconstruction_loss =  torch.sum(((n * self.ot_plan @ FQ - FP) ** 2) + ((n * self.ot_plan.T @ FP - FQ) ** 2))
        orthogonality_loss = self.lamda * torch.norm(FtF - self.I, 'fro') ** 2
        loss = reconstruction_loss + orthogonality_loss
        return loss, reconstruction_loss, orthogonality_loss
    
    def learnF(self, X=None, iters=1000, print_every=100):
        self.log = {"Spectral loss": [],
                    "Classification loss": [],
                    "Reconstruction loss": [],
                    "Orthogonality loss": [],
                    "Classification accuracy": [],
                    "Spectral_grad_SpotNet": [],
                    "Classif_grad_SpotNet": [],
                    "Classif_grad_Classifier": []}
        if X is None:
            feats = torch.cat([self.XP, self.XQ], dim=0)
            #print(feats.shape)
        else:
            feats = X

        for it in range(iters):
            self.SpotNet.train()
            self.classifier.train()
            self.optimizer.zero_grad()
            Fout = self.SpotNet(feats.to(self.device, self.dtype))
            logits, _ = self.classifier(Fout[: self.nP].to(self.device))
            spectral_loss, rec_loss, orthogo_loss = self.SpectralLoss(F = Fout)
            task_loss = self.criterion(logits, self.YP.to(self.device).long())
            task_accuracy = (logits.argmax(dim=1) == self.YP).float().mean().item()
            loss = spectral_loss + self.beta * task_loss
            loss.backward(retain_graph=True)
            #torch.nn.utils.clip_grad_norm_(self.SpotNet.parameters(), max_norm=1.0)
            #spec_grad, task_spotnet_grad, task_classifier_grad = self._get_grad(spectral_loss, task_loss)
            self.optimizer.step()

            loss_val = loss.item()
            self.log["Spectral loss"].append(spectral_loss.item())
            self.log["Classification loss"].append(task_loss.item())
            self.log["Reconstruction loss"].append(rec_loss.item())
            self.log["Orthogonality loss"].append(orthogo_loss.item())
            self.log["Classification accuracy"].append(task_accuracy)
            #self.log["Spectral_grad_SpotNet"].append(spec_grad)
            #self.log["Classif_grad_SpotNet"].append(task_spotnet_grad)
            #elf.log["Classif_grad_Classifier"].append(task_classifier_grad)

            if self.verbose and (it % print_every == 0 or it == iters - 1):
                print(
                    f"[Iter {it:05d}/{iters}] | "
                    f"Spectral Loss = {spectral_loss.item():.6e}  |   "
                    f"Reconstruction Loss = {rec_loss.item():.6e}  |   "
                    f"Orthogonality Loss = {orthogo_loss.item():.6e}  |   "
                    #f"Classification Loss = {task_loss.item():.6e}  |  "
                    f"classification Acc = {task_accuracy * 100 : .2e}  |  ")
            if self.sched_lr:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(loss_val)
        self.Fout = Fout.detach()
        return self
    
    def get_embeddings(self, x=None):
        self.SpotNet.eval()
        with torch.no_grad():
            if x is None:
                F = self.Fout
            else:
                x = torch.tensor(
                    x, device=self.device, dtype=self.dtype
                    ) if isinstance(x, np.ndarray) else x.to(self.device, self.dtype)
                F = self.SpotNet(x)
        #if self.drop_first:
            #return F[:, 1:]
        return F
    
    def target_pred(self, xt=None, yt=None):
        if self.verbose:
            print('-'*40)
            print('Evaluating On target Embeddings ')
            print('-'*40)
        self.SpotNet.eval()
        self.classifier.eval()
        
        with torch.no_grad():
            if xt is None:
                    Ft = self.Fout[self.nP:]
            else:
                xt = torch.tensor(xt, device=self.device, dtype=self.dtype) if isinstance(xt, np.ndarray) else xt.to(self.device, self.dtype)
                Ft = self.SpotNet(xt)
                self.YQ = self._to_tensor(yt)
            logits, _ = self.classifier(Ft.to(self.device))
            task_loss = self.criterion(logits, self.YQ.to(self.device).long())
            task_accuracy = (logits.argmax(dim=1) == self.YQ).float().mean().item()
            print(f"Target Acc = {task_accuracy * 100 : .4e} " )
        return task_accuracy


class StochasticNeuralSPOT:
    def __init__(self, XP, XQ, YP=None, YQ=None, oracle=False, ot_plan=None, n_component=4, reg_e=0.01, eta=0.1, optimizer_name='Adam',lr=1e-3, drop_first=False, 
                 sched_lr=False, verbose=True, batch_size=128,                     dtype=torch.float32, device='cuda:0' if torch.cuda.is_available() else 'cpu'):
        
        self.device=device
        self.dtype=dtype
        self.XP, self.XQ= self._to_tensor(XP), self._to_tensor(XQ)
        self.YP, self.YQ = self._to_tensor(YP), self._to_tensor(YQ) if YQ is not None else None
        self.nP, self.nQ = XP.shape[0], XQ.shape[0]
        self.d = XP.shape[1]
        self.oracle = oracle
        self.reg_e = reg_e
        self.k = n_component
        self.eta = eta
        self.optimizer_name = optimizer_name
        self.lr = lr
        self.drop_first = drop_first
        self.sched_lr = sched_lr
        self.verbose = verbose
        self.batch_size = batch_size

        if ot_plan is None:
            self.ot_plan = self._to_tensor(
                ot_sinkhorn(XP=self.XP.cpu(), 
                XQ=self.XQ.cpu(), 
                yP=self.YP.cpu() if self.YP is not None else None, 
                yQ=self.YQ.cpu() if self.YQ is not None else None,
                oracle=self.oracle,
                reg=self.reg_e,
                device=self.device))
            self.adjacency = ot_adjacency(self.ot_plan)
        else:
            self.ot_plan = self._to_tensor(ot_plan)
            self.adjacency = ot_adjacency(self.ot_plan)      

        self.n_nodes = self.adjacency.shape[0]
        self.SpotNet = FNet(k=self.k, d=self.d).to(device=self.device, dtype=self.dtype)
        self.classifier = MultiLayerPerceptron(input_dim=self.k, output_dim=torch.unique(self.YP).numel()).to(self.device, self.dtype)
        self.criterion = torch.nn.CrossEntropyLoss()

        if self.optimizer_name.lower() == 'sgd':
            self.optimizer = torch.optim.SGD(list(self.SpotNet.parameters()) + list(self.classifier.parameters()), lr=self.lr)
        else:
            self.optimizer = torch.optim.Adam(list(self.SpotNet.parameters()) + list(self.classifier.parameters()), lr=self.lr)

        if self.sched_lr:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer)

    def _to_tensor(self, x):
        if x is None:
            return None
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be ndarray or Tensor")
        return x.to(device=self.device, dtype=self.dtype)
    
    def _sample(self, replace=True):
        iP = torch.from_numpy(np.random.choice(self.nP, self.batch_size, replace=replace)).type(torch.LongTensor).to(self.device)
        iQ = torch.from_numpy(np.random.choice(self.nQ, self.batch_size, replace=replace)).type(torch.LongTensor).to(self.device)
        return iP, iQ
    
    def SpectralLoss(self, F, iP, iQ):
        n = self.ot_plan.shape[0]
        bs = iP.shape[0]
        G_batch = self.ot_plan[iP][:, iQ]
        FP = F[:bs]
        FQ = F[bs:]
        spec_loss = torch.sum(((n*G_batch @ FQ - FP)**2) + ((n*G_batch @ FP - FQ)**2))
        return spec_loss
    
    def learnF(self, x=None, epochs=100, print_every=100):
        self.log = {"Spectral loss": [],
                    "Classification loss": [],
                    "Reconstruction loss": [],
                    "Classification accuracy": []}

        if x is None:
            feats = torch.cat([self.XP, self.XQ], dim=0)
        else:
            feats = x

        batches_per_epoch = max(1, min(self.nP, self.nQ) // self.batch_size)
        total_batches = epochs * batches_per_epoch
        batch_count = 0

        for epoch in range(epochs):
            epoch_spectral_loss = 0.0
            epoch_class_loss = 0.0
            epoch_accuracy = 0.0
            
            for batch in range(batches_per_epoch):
                self.SpotNet.train()
                self.classifier.train()

                iP, iQ = self._sample()
                feats_batch = torch.cat([feats[:self.nP][iP], feats[self.nP:][iQ]], dim=0)
                self.optimizer.zero_grad()
                Fout_batch = self.SpotNet(feats_batch.to(self.device, self.dtype))
                FP_batch = Fout_batch[:self.batch_size]
                logits, _ = self.classifier(FP_batch.to(self.device))
                YP_batch = self.YP[iP]
                
                spectral_loss = self.SpectralLoss(F=Fout_batch, iP=iP, iQ=iQ)
                task_loss = self.criterion(logits, YP_batch.to(self.device).long())
                task_accuracy = (logits.argmax(dim=1) == YP_batch).float().mean().item()
                loss = spectral_loss + self.eta * task_loss
                loss.backward()
                self.optimizer.step()

                epoch_spectral_loss += spectral_loss.item()
                epoch_class_loss += task_loss.item()
                epoch_accuracy += task_accuracy
                
                self.log["Spectral loss"].append(spectral_loss.item())
                self.log["Classification loss"].append(task_loss.item())
                self.log["Reconstruction loss"].append(spectral_loss.item())
                self.log["Classification accuracy"].append(task_accuracy)
                
                batch_count += 1
            
            avg_spectral_loss = epoch_spectral_loss / batches_per_epoch
            avg_class_loss = epoch_class_loss / batches_per_epoch
            avg_accuracy = epoch_accuracy / batches_per_epoch

            if self.verbose and (epoch % print_every == 0 or epoch == epochs - 1):
                print(
                    f"[Epoch {epoch:03d}/{epochs}] | "
                    f"Avg Spectral Loss = {avg_spectral_loss:.6e}  |   "
                    f"Avg Classification Acc = {avg_accuracy * 100 : .2f}%  |  "
                )
            
            if self.sched_lr:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(avg_spectral_loss)
                else:
                    self.scheduler.step()

        self.SpotNet.eval()
        with torch.no_grad():
            self.Fout = self.SpotNet(feats.to(self.device, self.dtype)).detach()
        
        return self

    def get_embeddings(self, x=None):
        self.SpotNet.eval()
        with torch.no_grad():
            if x is None:
                F = self.Fout
            else:
                x = torch.tensor(
                    x, device=self.device, dtype=self.dtype
                    ) if isinstance(x, np.ndarray) else x.to(self.device, self.dtype)
                F = self.SpotNet(x)
        return F
    
    def target_pred(self, xt=None, yt=None):
        if self.verbose:
            print('-'*40)
            print('Evaluating On target Embeddings ')
            print('-'*40)
        self.SpotNet.eval()
        self.classifier.eval()
        with torch.no_grad():
            if xt is None:
                Ft = self.Fout[self.nP:]
            else:
                xt = torch.tensor(xt, device=self.device, dtype=self.dtype) if isinstance(xt, np.ndarray) else xt.to(self.device, self.dtype)
                Ft = self.SpotNet(xt)
                self.YQ = self._to_tensor(yt)
            
            logits, _ = self.classifier(Ft.to(self.device))
            task_loss = self.criterion(logits, self.YQ.to(self.device).long())
            task_accuracy = (logits.argmax(dim=1) == self.YQ).float().mean().item()
            print(
                    f"Classification Loss = {task_loss.item():.6e}  |  "
                    f"Classification Acc = {task_accuracy * 100 : .2f}%  |  "
                )
            
        return task_loss, task_accuracy
