import torch
from tqdm import tqdm
    
class FNet(torch.nn.Module):
    def __init__(self, k, d, device=None):
        super().__init__()
        self.device = device if device else ('cuda:0' if torch.cuda.is_available() else 'cpu')

        self.fc1 = torch.nn.Linear(d, 128)
        self.fc2 = torch.nn.Linear(128, 256)
        self.fc3 = torch.nn.Linear(256, 128)
        self.fc4 = torch.nn.Linear(128, k)
        self.to(self.device)
    
    def forward(self, x):
        x = torch.nn.functional.relu(self.fc1(x))
        x = torch.nn.functional.relu(self.fc2(x))
        x = torch.nn.functional.relu(self.fc3(x))
        x = self.fc4(x)
        return x
    
    
class MultiLayerPerceptron(torch.nn.Module):
    def __init__(self, input_dim = 512, hidden_dim = 512, output_dim = 4):
        super(MultiLayerPerceptron, self).__init__()

        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 1024),
            #torch.nn.BatchNorm1d(1024), 
            torch.nn.ReLU())
        self.classifier = torch.nn.Linear(1024,output_dim)

    def forward(self, x, feats_only = False):
        if x.size(0) == 0:
            return (torch.empty(0, self.classifier.out_features, device = x.device), 
                    torch.empty(0, self.encoder[-2].out_features, device=x.device))
        elif x.dim() > 2:
            x = x.view(x.size(0), -1)

        if feats_only:
            return self.encoder(x)

        else:
            return self.classifier(self.encoder(x)), self.encoder(x)
    
    def _train_step(self, args, source_data, source_labels):
        self.train().to(args.device)
        
        tot_loss, tot_acc = 0.0, 0.0
        dataset_size = source_data.size(0)
        num_batches = (dataset_size + args.batch_size - 1) // args.batch_size
        pbar = tqdm(range(num_batches), desc='Training', leave=False)
        for i in pbar:
            start = i * args.batch_size
            end = min(start + args.batch_size, dataset_size)
            source_data_batch = source_data[start:end].to(args.device)
            source_labels_batch = source_labels[start:end].to(args.device)
            args.optimizer.zero_grad()
            logits, _ = self(source_data_batch, feats_only=False)
            #task_loss = _weighted_loss(logits, source_labels_batch)
            task_loss = args.criterion(logits, source_labels_batch)
            accuracy = (logits.argmax(dim=1) == source_labels_batch).float().mean().item()
            loss = task_loss
            loss.backward()
            args.optimizer.step()
            tot_loss += task_loss.item()
            tot_acc += accuracy
            _tot_loss = tot_loss / (i + 1)
            _tot_acc = tot_acc / (i + 1)
            #pbar.set_description(f"Train Acc:{_tot_acc * 100: 4f}, Task Loss:{_tot_loss: 4f}")

        return {'train_loss': _tot_loss,
                'train_acc': _tot_acc}
    
    def _test_step(self, args, source_data, source_labels, desc = '[S]'):
        self.eval().to(args.device)
        tot_loss, tot_acc = 0.0, 0.0
        dataset_size = source_data.size(0)
        num_batches = (dataset_size + args.batch_size - 1) // args.batch_size
        pbar = tqdm(range(num_batches), desc = 'Eval', leave= False)
        with torch.no_grad():
            for i in pbar:
                start = i * args.batch_size
                end = min(start + args.batch_size, dataset_size)
                source_data_batch = source_data[start:end].to(args.device)
                source_labels_batch = source_labels[start:end].to(args.device)
                logits, _ = self(source_data_batch, feats_only = False)
                #task_loss = _weighted_loss(logits, source_labels_batch)
                task_loss = args.criterion(logits, source_labels_batch)
                accuracy = (logits.argmax(dim = 1) == source_labels_batch).float().mean().item()
                tot_loss += task_loss.item()
                tot_acc += accuracy
                _tot_loss = tot_loss / (i+1)
                _tot_acc = tot_acc / (i+1)
                #pbar.set_description(f" Test Acc {desc}:{_tot_acc * 100: 4f}, Test Loss {desc}:{_tot_loss: 4f}")
        return{'test_loss': _tot_loss, 'test_acc': _tot_acc}
    
    def _trainer_fit(self, args, source_data_train, source_labels_train, target_data, target_labels, test = True):
        history = {'train_loss':[],'train_acc':[],'t_test_loss':[],'t_test_acc':[] }
        for epoch in range(args.epochs):
            #print(f"Epoch {epoch + 1}/{args.epochs}")
            train_metrics = self._train_step(args, source_data_train, source_labels_train)
            history['train_loss'].append(train_metrics['train_loss'])
            history['train_acc'].append(train_metrics['train_acc'])
            if test:
                #s_test_metrics = self._test_step(args, source_data_test, source_labels_test, desc = '[S]')
                test_metrics = self._test_step(args, target_data, target_labels, desc = '[T]')
                history['t_test_loss'].append(test_metrics['test_loss'])
                history['t_test_acc'].append(test_metrics['test_acc'])
                if hasattr(args, "scheduler") and hasattr(args.scheduler, "step"):
                    args.scheduler.step()
        return history