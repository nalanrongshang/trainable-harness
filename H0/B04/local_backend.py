import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as functional

root = Path(__file__).resolve().parent
release = root
manifest = (release / 'manifest.json').read_bytes()
source = hashlib.sha256(manifest).hexdigest()
if source != '40d83e55eb74f0a4dc39df5be894eb759ce61d482f5d67356fb89c9a890af101':
    raise ValueError('Unexpected B04 manifest')
for filename, digest in json.loads(manifest).items():
    if hashlib.sha256((release / filename).read_bytes()).hexdigest() != digest:
        raise ValueError(filename)
sys.path.insert(0, str(release))
import train5080 as original
import tasks


def amd():
    import torch_directml as dml
    name = dml.device_name(0).strip('\0')
    if 'AMD' not in name:
        raise RuntimeError(name)
    return dml.device(0), name


class Unrolled(original.FusedController):
    def forward(self, features):
        cell = self.cell
        encoded = self.enc(features).tanh()
        gates = functional.linear(encoded, cell.weight_ih_l0, cell.bias_ih_l0)
        hidden = features.new_zeros(features.shape[0], cell.hidden_size)
        states = []
        for token in gates.transpose(0, 1).contiguous().unbind(0):
            current = functional.linear(hidden, cell.weight_hh_l0, cell.bias_hh_l0)
            reset_in, update_in, proposal_in = token.chunk(3, -1)
            reset_h, update_h, proposal_h = current.chunk(3, -1)
            proposal = (proposal_in + (reset_in + reset_h).sigmoid() * proposal_h).tanh()
            hidden = proposal + (update_in + update_h).sigmoid() * (hidden - proposal)
            states.append(hidden)
        sequence = torch.stack(states, 1)
        return self.operation(sequence), self.target(sequence).reshape(*sequence.shape[:2], 4, 2), None


class Prefix(original.PrefixController):
    def forward(self, features):
        size, length, _ = features.shape
        hidden = self.enc(features) + self.pos.weight[:length].unsqueeze(0)
        bias = torch.ones(length, length).triu(1).mul_(-1e6).to(features.device)
        for block in self.blocks:
            projected = block.qkv(block.ln1(hidden))
            query, key, value = [part.reshape(size, length, block.num_heads, block.head_dim).transpose(1, 2)
                                 for part in projected.chunk(3, dim=-1)]
            scores = (query @ key.transpose(-2, -1)) / math.sqrt(block.head_dim)
            attended = (scores + bias).softmax(-1) @ value
            hidden = hidden + block.proj(attended.transpose(1, 2).reshape(size, length, self.width))
            hidden = hidden + block.mlp(block.ln2(hidden))
        hidden = self.ln_f(hidden)
        return self.operation(hidden), self.target(hidden).reshape(size, length, 4, 2), None


def make(mode, device):
    net = (Unrolled(192) if mode == 'gru' else Prefix(width=192)).to(device)
    return net, torch.optim.AdamW(net.parameters(), lr=.0006, foreach=False)


def prepare(example):
    features, truth, mask = example
    valid = torch.zeros(*truth.shape[:2], 9, dtype=torch.bool)
    valid[..., 2:4] = ~truth
    valid[..., 6:8] = ~truth
    valid[..., 8] = truth.all(-1)
    if mask is None:
        mask = torch.ones_like(truth[..., 0])
    return features, (~valid).float().mul_(-1e6), mask.float() / mask.sum()


def step(net, optimizer, mode, example, micro, device):
    features, bias, importance = prepare(example)
    optimizer.zero_grad(set_to_none=True)
    total = 0
    for offset in range(0, len(features), micro):
        chunk = slice(offset, offset + micro)
        scores = tasks.log_policy(net, mode, features[chunk].to(device))
        valid = scores + bias[chunk].to(device)
        loss = -(valid.logsumexp(-1) * importance[chunk].to(device)).sum()
        loss.backward()
        total = total + loss.detach()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., foreach=False)
    optimizer.step()
    return total.cpu().item(), norm.cpu().item()


def vector(net, gradient):
    return torch.cat([(param.grad if gradient else param.detach()).cpu().flatten()
                      for param in net.parameters() if param.grad is not None])


def verify(mode, device):
    torch.manual_seed(14007)
    net, optimizer = make(mode, device)
    reference, adam = original.make(mode, 'cpu')
    reference.load_state_dict({key: value.cpu() for key, value in net.state_dict().items()})
    reference.requires_grad_(True)
    for index, branch in [(3, 'mixed'), (2, 'original'), (0, 'mixed')]:
        example = original.batch(70001, index, 32, 'cpu', branch)
        expected = original.update(reference, adam, mode, example, 'cpu').item()
        actual, norm = step(net, optimizer, mode, example, 16, device)
        ref = vector(reference, True)
        relative = float((ref-vector(net, True)).norm()/ref.norm())
        delta = float((vector(reference, False)-vector(net, False)).abs().max())
        print('verify', mode, index, expected, actual, relative, delta, flush=True)
        if not (abs(actual-expected)<1e-4 and relative<1e-3 and delta<2e-4 and math.isfinite(norm)):
            raise RuntimeError('CPU comparison failed')


def benchmark(mode, device, size):
    torch.manual_seed(70000)
    net, optimizer = make(mode, device)
    for index in (3, 0, 2, 3, 4, 6):
        example = original.batch(70000, index, size, 'cpu', 'mixed')
        if index == 0:
            start = time.perf_counter()
        loss, norm = step(net, optimizer, mode, example, size, device)
        if not math.isfinite(loss + norm):
            raise ArithmeticError(mode)
    print('probe', mode, device, size, round(5 * size / (time.perf_counter() - start)), 'seq/s', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(6)
    backend, mode, *sizes = sys.argv[1:]
    device = amd()[0] if backend=='amd' else 'cpu'
    verify(mode, device)
    for size in sizes:
        benchmark(mode, device, int(size))
