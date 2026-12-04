import torch
import numpy as np

def train_dann(encoder, classifier, discriminator, xs, xt, ys, batch_size, n_epochs):
    classifier_criterion    = torch.nn.CrossEntropyLoss()
    discriminator_criterion = torch.nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        list(encoder.parameters()) +
        list(classifier.parameters()) +
        list(discriminator.parameters()),
        lr=0.01, momentum=0.9
    )

    src_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xs.cpu(), ys.cpu()),
        batch_size=batch_size, shuffle=True, drop_last=True
    )
    tgt_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            xt.cpu(), torch.zeros(xt.shape[0], dtype=torch.long)
        ),
        batch_size=batch_size, shuffle=True, drop_last=True
    )

    for epoch in range(n_epochs):
        encoder.train(); classifier.train(); discriminator.train()
        start_steps = epoch * len(src_loader)
        total_steps = n_epochs * len(src_loader)

        for batch_idx, (src_batch, tgt_batch) in enumerate(zip(src_loader, tgt_loader)):
            src_x, src_y = src_batch
            tgt_x, _     = tgt_batch

            p     = float(batch_idx + start_steps) / total_steps
            alpha = 2. / (1. + np.exp(-10 * p)) - 1

            optimizer.zero_grad()

            src_feat      = encoder(src_x)
            combined_feat = encoder(torch.cat((src_x, tgt_x), 0))

            class_loss = classifier_criterion(classifier(src_feat), src_y)

            domain_pred   = discriminator(combined_feat, alpha)
            domain_labels = torch.cat([
                torch.zeros(src_x.shape[0], dtype=torch.long),
                torch.ones(tgt_x.shape[0],  dtype=torch.long)
            ], dim=0)
            domain_loss = discriminator_criterion(domain_pred, domain_labels)

            (class_loss + domain_loss).backward()
            optimizer.step()

def evaluate_dann(encoder, classifier, data, labels):
    encoder.eval(); classifier.eval()
    with torch.no_grad():
        preds = torch.argmax(classifier(encoder(data.cpu())), dim=1)
        acc   = float((preds == labels.cpu()).float().mean())
    return acc