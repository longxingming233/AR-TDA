"""Paired MuLe and HGIB backbones for the main comparison."""
import torch
from torch import nn
from torch.nn.functional import normalize
from torch.utils.checkpoint import checkpoint
from torch_scatter import scatter_add, scatter_softmax

from .graph_conv import EntropyAwareGraphConv
from .hgib import EmbLoss, Fusion, HGIB
from .readout import CART, PRESETS, VIEW, integrate_view
from .rega import REGA


class FinalHop(EntropyAwareGraphConv):
    """The paired checkpoints use degree-normalized score dispersion."""
    prior_after_selection = True

    def compute_entropy(self, attention_score, key, num_nodes):
        scores = attention_score.squeeze(-1).detach()
        count = scatter_add(torch.ones_like(scores), key, dim=0, dim_size=num_nodes)
        mean = scatter_add(scores, key, dim=0, dim_size=num_nodes) / count.clamp_min(1)
        variance = scatter_add((scores - mean[key]).square(), key, dim=0, dim_size=num_nodes)
        spread = (variance / count.clamp_min(1)).sqrt() / count.clamp_min(2).log()
        return spread.sigmoid().masked_fill(count < 2, 0.)


class MuLeFusion(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.lin = nn.ModuleList(nn.Linear(128, 1) for _ in groups)

    def reset_parameters(self):
        for layer in self.lin:
            nn.init.xavier_uniform_(layer.weight)

    def forward(self, states):
        key = states['buy']
        for layer, group in zip(self.lin, self.groups):
            values = torch.stack([states[k] for k in group], dim=1)
            pairs = torch.cat((key[:, None].expand_as(values), values), dim=2)
            key = (layer(pairs).softmax(dim=1) * values).sum(dim=1)
        return key


def target_attention(x, edges, target):
    src, dst = edges
    score = (target[src] * x[dst]).sum(-1, keepdim=True)
    weights = scatter_softmax(score, src, dim=0, dim_size=len(x))
    return scatter_add(weights * x[src], dst, dim=0, dim_size=len(x))


def compute(fn, *args):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=True)
    return fn(*args)


class PairedModel(nn.Module):
    # Share the graph sampler and auxiliary losses with the existing HGIB module.
    graph_learner = HGIB.graph_learner
    hsic_graph = HGIB.hsic_graph
    cl_loss = HGIB.cl_loss

    def __init__(self, data, dataset, backbone, enhanced):
        super().__init__()
        self.dataset, self.enhanced = dataset, enhanced
        self.hgib = backbone == 'hgib'
        self.n_users, self.n_items = data['n_users'], data['n_items']
        self.bsg_types = data['bsg_types']
        self.tcb_types, self.tib_types = data['tcb_types'], data['tib_types']
        self.trbg_types = self.tcb_types + self.tib_types
        self.total_behaviors = ['ubg'] + self.bsg_types + self.trbg_types
        for name in self.total_behaviors:
            self.register_buffer('graph_' + name, data['edge_dict'][name], persistent=False)
        groups = [self.bsg_types, self.trbg_types]
        self.depth = 3 if self.hgib else (4 if dataset == 'taobao' else 5)
        if self.hgib:
            self.temperature = self.sigma = self.alpha = 1.
            self.threshold, self.beta = .05, 50.
            self.reg_loss, self.ce_loss = EmbLoss(), nn.CrossEntropyLoss()
            self.dropout = nn.Dropout(.1)
            # HGIB initializes unused per-behavior linears. Preserve the RNG
            # sequence without registering these as trainable parameters.
            unused = [layer for _ in self.total_behaviors
                      for layer in (nn.Linear(128, 64), nn.Linear(64, 1))]
            self.fusion = Fusion(64, *groups)
        else:
            self.mga = MuLeFusion(groups)
        self.user_embedding = nn.Embedding(self.n_users + 1, 64, padding_idx=0)
        self.item_embedding = nn.Embedding(self.n_items + 1, 64, padding_idx=0)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        if self.hgib:
            for layer in unused:
                nn.init.xavier_uniform_(layer.weight)
        self.aggregator.reset_parameters()
        self.gcn = EntropyAwareGraphConv(64, 64, 'gcn')
        if enhanced:
            self.convs = nn.ModuleDict()
            for name in self.tcb_types:
                # Retain the original final-layer index in state dictionaries.
                self.convs[name] = nn.ModuleDict({
                    str(self.depth - 1): FinalHop(64, 64, 'tda', tda_mode='entropy')
                })
            rega = REGA(64, behavior_groups=groups, key_behavior='buy',
                        enable_gate=True, eg_alpha=.3, use_attn_agg=True,
                        attn_dim=16, rega_blend=.1)
            rega.reset_parameters()
            if self.hgib:
                self.fusion = rega
            else:
                self.mga = rega
                if dataset != 'taobao':
                    scale = {'tmall': .75, 'jdata': .4}[dataset]
                    rega._rega_blend_raw.requires_grad_(False)
                    rega.value_proj[1].register_forward_hook(lambda mod, args, out: out * scale)

    @property
    def aggregator(self):
        return self.fusion if self.hgib else self.mga

    def optimizer(self):
        if self.hgib:
            return torch.optim.Adam(self.parameters(), lr=.0005)
        lr, wd, gate_lr = {'taobao': (.0001, 0., None), 'tmall': (.0002, 1e-5, .00005),
                           'jdata': (.001, 0., .0001)}[self.dataset]
        if self.enhanced and gate_lr:
            gate = [v for v in self.mga.parameters() if v.requires_grad]
            ids = {id(v) for v in gate}
            base = [v for v in self.parameters() if v.requires_grad and id(v) not in ids]
            return torch.optim.Adam([dict(params=base, lr=lr), dict(params=gate, lr=gate_lr)],
                                    weight_decay=wd)
        return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=wd)

    def forward(self, user_indices=None, *, readout=False):
        states = {'init': torch.cat((self.user_embedding.weight, self.item_embedding.weight))}
        dispersion = {}
        for name in ['ubg'] + self.bsg_types + self.tib_types + self.tcb_types:
            edges = getattr(self, 'graph_' + name)
            parent = 'init' if name == 'ubg' else ('ubg' if name in self.bsg_types else name.split('_')[0])
            x = states[parent]
            prior = None
            if self.hgib:
                prior = compute(self.graph_learner, name, edges, x)
                if name != 'ubg':
                    x = self.dropout(x)
            outputs = [x]
            complementary = name in self.tcb_types
            for i in range(self.depth if complementary else 1):
                if complementary and self.enhanced and i == self.depth - 1:
                    layer = self.convs[name][str(i)]
                    raw, h = compute(layer, x, edges, states['buy'], True, 'full', 'auto', False, prior)
                    dispersion[name] = h.detach()
                    if name == VIEW and readout:
                        view_input, view_message = x, raw
                elif complementary and not self.hgib:
                    raw = compute(target_attention, x, edges, states['buy'])
                else:
                    raw, _ = compute(self.gcn, x, edges, None, False, None, 0., False, prior)
                x = normalize(raw, dim=1)
                outputs.append(x if self.hgib else x / (i + 1))
            states[name] = torch.stack(outputs, dim=1).sum(dim=1)

        final = self.aggregator(states, dispersion) if self.enhanced else self.aggregator(states)
        if self.enhanced and readout:
            final = integrate_view(final, states[VIEW], states['init'], self.graph_view_not_buy,
                                   states['buy'], states['view'], view_input, view_message,
                                   self.n_users + 1, use_aegd=True, use_rega=True,
                                   cart_edges=getattr(self, 'graph_' + CART), coeffs=PRESETS[self.dataset])
        states['final'] = final
        return states

    def loss(self, users, pos, neg):
        if self.hgib:
            return HGIB.loss(self, users, pos, neg)
        z = self()['final']
        u, items = z[users], z[self.n_users + 1:]
        diff = (u * items[pos]).sum(1) - (u * items[neg]).sum(1)
        return -(1e-10 + diff.sigmoid()).log().mean()
