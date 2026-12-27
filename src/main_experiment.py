"""Train a matched main-experiment pair or evaluate a selected checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model.metrics import hit, ndcg
from model.paired import PairedModel


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Graph:
    def __init__(self, path):
        self.path = path
        self.data = read(path / 'statistics.json')
        self.offset = self.data['n_users'] + 1
        w = self.width = self.data['n_items'] + 1
        train = read(path / 'train.json')
        self.buy = np.sort(np.array([int(u)*w + i for u, items in train.items() for i in items],
                                    dtype=np.int64))
        rng = np.random.default_rng(20261219)
        rows = np.split(self.buy, np.flatnonzero(np.diff(self.buy // w)) + 1)
        self.valid = np.array([rng.choice(row) for row in rows if len(row) >= 2])
        self.fit = np.setdiff1d(self.buy, self.valid)
        relations = {'buy': self.fit}
        for name in self.data['bsg_types']:
            if name == 'buy':
                continue
            u, i = np.loadtxt(path / (name + '.txt'), dtype=np.int64, ndmin=2).T
            pairs = relations[name] = np.sort(u*w + i)
            relations[name + '_buy'] = np.intersect1d(pairs, self.fit)
            relations[name + '_not_buy'] = np.setdiff1d(pairs, self.fit)
        relations['ubg'] = np.unique(np.concatenate([relations[k] for k in self.data['bsg_types']]))
        self.data['edge_dict'] = {}
        for name, pairs in relations.items():
            edge = torch.from_numpy(np.stack([pairs // w, pairs % w + self.offset]))
            self.data['edge_dict'][name] = torch.cat((edge, edge.flip(0)), dim=1)

    def batches(self, seed, epoch):
        rng = np.random.default_rng([seed, epoch, 20261219])
        w = self.width
        pairs = rng.permutation(self.fit)
        neg = rng.integers(1, w, size=len(pairs), dtype=np.int64)
        while True:
            bad = np.isin(pairs // w * w + neg, self.buy)
            if not bad.any():
                break
            neg[bad] = rng.integers(1, w, size=bad.sum())
        triples = torch.from_numpy(np.stack([pairs // w, pairs % w, neg]))
        yield from triples.split(1024, dim=1)


@torch.no_grad()
def validate(model, graph):
    model.eval()
    w = graph.width
    users, truth = np.divmod(graph.valid, w)
    mask = graph.fit[np.isin(graph.fit // w, users)]
    ix, jx = np.searchsorted(users, mask // w), mask % w - 1
    results = []
    with torch.random.fork_rng():
        for draw in range(3 if model.hgib else 1):
            torch.manual_seed(900000 + draw)
            z = model()['final']
            ranks = []
            for start in range(0, len(users), 256):
                stop = start + 256
                y = z[users[start:stop]] @ z[graph.offset + 1:].T
                a, b = np.searchsorted(ix, [start, stop])
                y[ix[a:b] - start, jx[a:b]] = -torch.inf
                values, top = y.topk(11, dim=1)
                tied = (values[:, 1:] == values[:, :-1]).any(dim=1)
                if tied.any():
                    top[tied] = y[tied].argsort(dim=1, descending=True, stable=True)[:, :11]
                ranks.append(top[:, :10].cpu().numpy() + 1)
            matches = np.vstack(ranks) == truth[:, None]
            results.append((matches / np.log2(np.arange(2, 12))).sum(axis=1))
    return float(np.mean(results, axis=0).mean())


@torch.no_grad()
def test(model, graph, seed):
    """HGIB test order and normalization, including repeated purchase rows."""
    model.cpu().eval()
    torch.manual_seed(910000 + seed - 2026121901)
    z = model(readout=True)['final']
    test_rows = read(graph.path / 'test.json')
    train = read(graph.path / 'train.json')
    lengths = np.array([len(items) for items in test_rows.values()])
    users = np.repeat(np.array(list(map(int, test_rows))), lengths)
    items = np.array([i for row in test_rows.values() for i in row])
    labels = users * graph.width + items
    if np.intersect1d(labels, graph.buy).size:
        raise ValueError('Train and test overlap')
    ranks = []
    for start in range(0, len(users), 384):
        u = users[start:start + 384]
        y = z[u] @ z[graph.offset:].T
        seen = [train.get(str(uid), []) for uid in u]
        ix = np.repeat(np.arange(len(u)), list(map(len, seen)))
        jx = np.array([i for row in seen for i in row], dtype=np.int64)
        y[ix, jx] = -torch.inf
        ranks.append(y.topk(10, dim=1).indices.numpy())
    matches = np.isin(users[:, None] * graph.width + np.vstack(ranks), labels)
    return {'HR@10': float(hit(matches, lengths)[:, -1].mean()),
            'NDCG@10': float(ndcg(matches, lengths)[:, -1].mean())}


def run(args, graph, variant):
    torch.manual_seed(args.seed)
    model = PairedModel(graph.data, args.dataset, args.model, variant == 'artda')
    tag = f'{args.model}-{args.dataset}-{args.seed}-{variant}'
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    else:
        model.to(args.device)
        if model.hgib:
            torch.manual_seed(args.seed + 100)
        optimizer = model.optimizer()
        best, selected = -1., 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in graph.batches(args.seed, epoch):
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(*batch.to(args.device))
                if not torch.isfinite(loss).all():
                    raise FloatingPointError(f'{tag} epoch {epoch}')
                loss.backward()
                optimizer.step()
            score = validate(model, graph)
            print(f'{tag} epoch={epoch} val_NDCG@10={score:.8f}', flush=True)
            if score > best:
                best, selected = score, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if epoch - selected >= 10:
                break
        if selected == 0:
            raise FloatingPointError('No finite validation score')
        print(f'{tag} selected={selected}', flush=True)
        if args.save_dir:
            args.save_dir.mkdir(parents=True, exist_ok=True)
            torch.save(state, args.save_dir / (tag + '.pt'))
    model.load_state_dict(state, strict=True)
    print(json.dumps({'run': tag, **test(model, graph, args.seed)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['mule', 'hgib'], required=True)
    parser.add_argument('--dataset', choices=['taobao', 'tmall', 'jdata'], required=True)
    parser.add_argument('--variant', choices=['baseline', 'artda', 'both'], default='both')
    parser.add_argument('--seed', type=int, default=2026121901)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--save-dir', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='Evaluate one selected state dictionary')
    args = parser.parse_args()
    if args.epochs < 1 or (args.checkpoint and args.variant == 'both'):
        parser.error('Use positive epochs and specify a single variant with --checkpoint')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(3)
    graph = Graph(args.data_dir / args.dataset)
    for variant in (['baseline', 'artda'] if args.variant == 'both' else [args.variant]):
        run(args, graph, variant)
