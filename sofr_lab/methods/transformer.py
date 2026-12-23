"""Petit Transformer sur les dernières séances. Demande torch ; sans torch, le module reste vide et le site l'ignore.

Un jeton par séance passée (J-L à J-1), un jeton pour le jour J (calendrier, règlements, Fed, régime,
retour à la moyenne).
Encodage de position appris, une ou deux couches d'attention, prévision lue sur le jeton du jour J.
Variables, échelle, perte de Huber, poids, arrondi et intervalle : les mêmes que pour les autres réseaux.
"""
from __future__ import annotations

import numpy as np

from .linear import robust_linear
from .sequence import SeqNet

try:
    import torch
    from torch import nn
except ImportError:
    torch = None

if torch is not None:
    class TinyTransformer(nn.Module):
        def __init__(self, n_day, n_chan, length, d_model=16, heads=2, layers=1, drop=.3, drop_x=.2):
            super().__init__()
            self.length, self.n_chan = length, n_chan
            self.past, self.today = nn.Linear(n_chan, d_model), nn.Linear(n_day, d_model)
            self.pos = nn.Parameter(.1 * torch.randn(length + 1, d_model))
            layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, drop, "gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm, self.out, self.dx = nn.LayerNorm(d_model), nn.Linear(d_model, 1), nn.Dropout(drop_x)
            nn.init.normal_(self.out.weight, std=.01)
            nn.init.zeros_(self.out.bias)

        def tokens(self, day, win):
            return torch.cat([self.past(self.dx(win)), self.today(self.dx(day))[:, None]], 1) + self.pos

        def forward(self, day, win):
            return self.out(self.norm(self.enc(self.tokens(day, win))[:, -1]))[:, 0]

    class SeqTransformer(SeqNet):
        name, label = "seq_transformer", "Petit Transformer"
        family = "transformer"
        description = ("Transformer très réduit qui lit les dernières séances et le jour J ; moyenne de plusieurs graines, "
                       "prévision arrondie au pb. Demande torch.")
        basket, refit_every = 5, 126
        d_model, heads, layers = 16, 2, 1
        seeds, steps, batch, lr, decay, drop_h, drop_x = 4, 150, 256, .003, .5, .3, .2

        def _split(self, Z):
            """Tableau plat -> jour J [ligne, variable] et fenêtre [ligne, séance, mesure], de la plus ancienne à J-1."""
            k = self.basket * len(self.channels)
            win = Z[:, -k:].reshape(len(Z), len(self.channels), self.basket).transpose(0, 2, 1)
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
            return t(Z[:, 1:-k]), t(win)

        def _learn(self, Z, Q, z, s):
            w = .5 ** (np.arange(len(z))[::-1] / self.halflife) * s ** self.weight_pow
            b = np.zeros(Z.shape[1])
            if self.residual:
                b = robust_linear(Z, z, w, self.l2, 0.0, self.delta, np.r_[.1, np.ones(Z.shape[1] - 1)])
            day, win = self._split(Z)
            y, w = torch.from_numpy(np.asarray(z - Z @ b, np.float32)), torch.from_numpy(w / w.sum())
            nets, warm = [], max(1, self.steps // 10)
            with torch.random.fork_rng(devices=[]):          # ne modifie pas le hasard du reste du programme
                for k in range(self.seeds):
                    torch.manual_seed(self.seed + k)
                    net = TinyTransformer(day.shape[1], win.shape[2], self.basket, self.d_model, self.heads, self.layers,
                                          self.drop_h, self.drop_x)
                    opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.decay)
                    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(
                        (i + 1) / warm, .5 * (1 + np.cos(np.pi * max(0, i - warm) / max(1, self.steps - warm)))))
                    for _ in range(self.steps):
                        i = torch.multinomial(w, self.batch, replacement=True)     # tirage selon le poids de la séance
                        opt.zero_grad()
                        nn.functional.huber_loss(net(day[i], win[i]), y[i], delta=self.delta).backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        opt.step()
                        sched.step()
                    nets.append(net.eval())
            return b, nets

        def _apply(self, model, Z, Q):
            b, nets = model
            day, win = self._split(Z)
            with torch.no_grad():
                return Z @ b + np.stack([n(day, win).numpy() for n in nets]).astype(float)

        def _seq(self, Z):
            return None

    METHODS = [SeqTransformer]
else:
    METHODS = []
