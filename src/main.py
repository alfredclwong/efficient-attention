# %%
import torch
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from tqdm import tqdm
import time
from abc import ABC, abstractmethod
from einops import rearrange, einsum

# %%
device = "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu"
device

# %%
class Attention(ABC, torch.nn.Module):
    @abstractmethod
    def forward(self, x, kv_cache=None, inference=False):
        pass

class DummyAttention(Attention):
    def __init__(self):
        super(DummyAttention, self).__init__()

    def forward(self, x, kv_cache=None, inference=False):
        return x

class ScaledDotProductAttention(Attention):
    def __init__(self, d_model, n_head, d_head):
        super(ScaledDotProductAttention, self).__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_head
        self.n_kv = n_head
        self.W_q = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_k = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_v = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_o = torch.nn.Linear(n_head * d_head, d_model, bias=False)

    def forward(self, x, kv_cache=None, inference=False):
        batch_size, seq_len, _ = x.shape
        sqrtd = torch.sqrt(torch.tensor(self.d_head))
        if kv_cache is None:
            q = self.W_q(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            k = self.W_k(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            score = einsum(q, k, 'b h q d, b h k d -> b h q k') / sqrtd
            causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(x.device)
            score.masked_fill_(causal_mask, float('-inf'))
        else:
            assert inference  # required for now as we only support adding one token to kv cache at a time
            q = self.W_q(x[:, -1]).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
            k = self.W_k(x[:, -1]).view(batch_size, 1, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x[:, -1]).view(batch_size, 1, self.n_head, self.d_head).transpose(1, 2)
            k, v = kv_cache.add(k, v)  # shape (batch_size, n_head, seq_len, d_head)
            score = torch.matmul(q, k.transpose(-2, -1)) / sqrtd  # shape (batch_size, n_head, -1, seq_len)
        attn = torch.nn.functional.softmax(score, dim=-1)
        z = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch_size, -1, self.n_head * self.d_head)
        return self.W_o(z), attn

class KVCache:
    # for use within an autoregressive inference loop
    def __init__(self, batch_size, kv_cache_size, n_head, d_head):
        self.cache = torch.zeros((2, batch_size, n_head, kv_cache_size, d_head))
        self.cache_idx = 0
        self.kv_cache_size = kv_cache_size
        self.overflowed = False

    def add(self, k, v):
        self.cache[0, :, :, [self.cache_idx]] = k
        self.cache[1, :, :, [self.cache_idx]] = v
        self.cache_idx = (self.cache_idx + 1) % self.kv_cache_size
        if self.cache_idx == 0:
            self.overflowed = True
            # print("overflowed")
        return self.get()

    def get(self):
        if self.overflowed:
            return torch.cat([
                self.cache[:, :, :, self.cache_idx:],
                self.cache[:, :, :, :self.cache_idx]
            ], dim=-2)
        return self.cache[:, :, :, :self.cache_idx]

    def to(self, device):
        self.cache = self.cache.to(device)

# %%
@torch.no_grad()
def benchmark_attention(attention: Attention, batch_size, seq_len, d_model, n_iter=10, kv_cache_size=0):
    attention = attention.to(device)
    attention.eval()

    # Warm-up
    for _ in range(5):
        x = torch.randn(batch_size, seq_len, d_model).to(device)
        _ = attention(x)

    if device == "cuda":
        torch.cuda.synchronize()
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)
        start_time.record()
    else:
        start_time = time.time()

    for _ in range(n_iter):
        x = torch.randn(batch_size, seq_len, d_model).to(device)
        if kv_cache_size:
            kv_cache = KVCache(batch_size, kv_cache_size, attention.n_kv, attention.d_head)
            kv_cache.to(x.device)
        else:
            kv_cache = None
        for i in range(seq_len):
            _ = attention(x[:, :i+1], kv_cache=kv_cache, inference=True)

    if device == "cuda":
        end_time.record()
        torch.cuda.synchronize()
        elapsed_time = start_time.elapsed_time(end_time)
    else:
        end_time = time.time()
        elapsed_time = end_time - start_time

    return elapsed_time / n_iter

def plot_attn(attn):
    attn = attn.detach().cpu()
    batch_size, n_head = attn.shape[:2]
    fig = make_subplots(
        rows=batch_size,
        cols=n_head,
        subplot_titles=[f"Batch {i+1}, Head {j+1}" for i in range(batch_size) for j in range(n_head)],
        shared_yaxes=True,
    )
    for i in range(batch_size):
        for j in range(n_head):
            fig.add_trace(
                go.Heatmap(z=attn[i, j]),
                row=i+1,
                col=j+1,
            )
    fig.show()

@torch.no_grad()
def test_attention(attention_baseline, attention_test, batch_size, seq_len, d_model, kv_cache_size, plot=False, out_only=False):
    x = torch.randn(batch_size, seq_len, d_model).to(device)
    attention_baseline.eval()
    attention_test.eval()
    out_base, attn_base = attention_baseline(x)
    if kv_cache_size:
        kv_cache = KVCache(batch_size, kv_cache_size, attention_test.n_head, attention_test.d_head)
        kv_cache.to(x.device)
        out_test = torch.zeros_like(out_base)
        attn_test = torch.zeros_like(attn_base)
        for i in range(seq_len):
            out, attn = attention_test(x[:, :i+1], kv_cache=kv_cache, inference=True)
            if kv_cache is None:
                out_test = out
                attn_test = attn
            else:
                out_test[:, [i]] = out
                if attn.shape[-1] == i + 1:
                    attn_test[:, :, [i], :i+1] = attn
                else:  # sliding window
                    l = max(0, i - attn.shape[-1] + 1)
                    attn_test[:, :, [i], l:i+1] = attn
    else:
        out_test, attn_test = attention_test(x, kv_cache=None)
    if plot:
        plot_attn(attn_base)
        plot_attn(attn_test)
    if not out_only:
        assert torch.allclose(attn_base, attn_test, rtol=1e-3, atol=1e-6), f"{attn_base=}\n{attn_test=}"
    assert torch.allclose(out_base, out_test, rtol=1e-3, atol=1e-6)


def run_benchmarks():
    batch_size = 2
    seq_lens = [16, 32, 64, 128, 256, 512, 1024, 2048]
    d_model = 256
    n_head = 8
    d_head = d_model // n_head

    results = []

    for seq_len in tqdm(list(reversed(seq_lens))):
    # for seq_len in tqdm(seq_lens):
        sdpa = ScaledDotProductAttention(d_model, n_head, d_head).to(device)
        gqa = GroupedQueryAttention(d_model, n_kv=n_head, n_q_per_kv=1, d_head=d_head).to(device)
        gqa.W_q.weight.data = sdpa.W_q.weight.data.clone()
        gqa.W_k.weight.data = sdpa.W_k.weight.data.clone()
        gqa.W_v.weight.data = sdpa.W_v.weight.data.clone()
        gqa.W_o.weight.data = sdpa.W_o.weight.data.clone()
        gqa2 = GroupedQueryAttention(d_model, n_kv=n_head//8, n_q_per_kv=8, d_head=d_head).to(device)
        # gqa2 can't share weights - it's a smaller network that should run faster
        # we will benchmark trained model performance via perplexity
        swa = SlidingWindowAttention(d_model, n_head, d_head, window_size=seq_len).to(device)
        swa.W_q.weight.data = sdpa.W_q.weight.data.clone()
        swa.W_k.weight.data = sdpa.W_k.weight.data.clone()
        swa.W_v.weight.data = sdpa.W_v.weight.data.clone()
        swa.W_o.weight.data = sdpa.W_o.weight.data.clone()
        swa2 = SlidingWindowAttention(d_model, n_head, d_head, window_size=16).to(device)
        swa_fast = FastSlidingWindowAttention(d_model, n_head, d_head, window_size=16).to(device)
        swa_fast.W_q.weight.data = swa2.W_q.weight.data.clone()
        swa_fast.W_k.weight.data = swa2.W_k.weight.data.clone()
        swa_fast.W_v.weight.data = swa2.W_v.weight.data.clone()
        swa_fast.W_o.weight.data = swa2.W_o.weight.data.clone()
        dummy = DummyAttention().to(device)

        test_attention(sdpa, sdpa, batch_size, seq_len, d_model, seq_len)
        test_attention(sdpa, gqa, batch_size, seq_len, d_model, 0)
        test_attention(sdpa, gqa, batch_size, seq_len, d_model, seq_len)
        test_attention(sdpa, swa, batch_size, seq_len, d_model, 0)
        test_attention(sdpa, swa, batch_size, seq_len, d_model, seq_len)
        test_attention(swa2, swa2, batch_size, seq_len, d_model, seq_len)
        test_attention(swa2, swa_fast, batch_size, seq_len, d_model, 0, out_only=True)
        test_attention(swa2, swa_fast, batch_size, seq_len, d_model, swa_fast.window_size)

        sdpa_time = benchmark_attention(sdpa, batch_size, seq_len, d_model)
        sdpa_kv_cache_time = benchmark_attention(sdpa, batch_size, seq_len, d_model, kv_cache_size=seq_len)
        gqa_time = benchmark_attention(gqa, batch_size, seq_len, d_model)
        gqa_kv_cache_time = benchmark_attention(gqa, batch_size, seq_len, d_model, kv_cache_size=seq_len)
        gqa2_time = benchmark_attention(gqa2, batch_size, seq_len, d_model)
        gqa2_kv_cache_time = benchmark_attention(gqa2, batch_size, seq_len, d_model, kv_cache_size=seq_len)
        swa_time = benchmark_attention(swa, batch_size, seq_len, d_model)
        swa_kv_cache_time = benchmark_attention(swa, batch_size, seq_len, d_model, kv_cache_size=seq_len)
        swa2_time = benchmark_attention(swa2, batch_size, seq_len, d_model)
        swa2_kv_cache_time = benchmark_attention(swa2, batch_size, seq_len, d_model, kv_cache_size=seq_len)
        # swa_fast_time = benchmark_attention(swa_fast, batch_size, seq_len, d_model)
        swa_fast_kv_cache_time = benchmark_attention(swa_fast, batch_size, seq_len, d_model, kv_cache_size=seq_len)
        dummy_time = benchmark_attention(dummy, batch_size, seq_len, d_model)

        results.append({
            'seq_len': seq_len,
            'sdpa_time': sdpa_time,
            'sdpa_kv_cache_time': sdpa_kv_cache_time,
            'gqa_time': gqa_time,
            'gqa_kv_cache_time': gqa_kv_cache_time,
            'gqa2_time': gqa2_time,
            'gqa2_kv_cache_time': gqa2_kv_cache_time,
            'swa_time': swa_time,
            'swa_kv_cache_time': swa_kv_cache_time,
            'swa2_time': swa2_time,
            'swa2_kv_cache_time': swa2_kv_cache_time,
            # 'swa_fast_time': swa_fast_time,
            'swa_fast_kv_cache_time': swa_fast_kv_cache_time,
            'dummy_time': dummy_time
        })

    results_df = pd.DataFrame(results)
    return results_df

# %%
class GroupedQueryAttention(Attention):
    def __init__(self, d_model, n_kv, n_q_per_kv, d_head):
        super(GroupedQueryAttention, self).__init__()
        self.d_model = d_model
        self.n_kv = n_kv
        self.n_q_per_kv = n_q_per_kv
        self.d_head = d_head
        self.n_head = n_kv * n_q_per_kv
        self.W_q = torch.nn.Linear(d_model, self.n_head * d_head, bias=False)
        self.W_k = torch.nn.Linear(d_model, n_kv * d_head, bias=False)
        self.W_v = torch.nn.Linear(d_model, n_kv * d_head, bias=False)
        self.W_o = torch.nn.Linear(self.n_head * d_head, d_model, bias=False)

    def forward(self, x, kv_cache=None, inference=False):
        batch_size, seq_len, _ = x.shape
        sqrtd = torch.sqrt(torch.tensor(self.d_head))
        if kv_cache is None:
            q = self.W_q(x)
            k = self.W_k(x)
            v = self.W_v(x)
            q = rearrange(
                q, 'b s (n_kv n_q_per_kv d_head) -> b n_kv n_q_per_kv s d_head',
                n_kv=self.n_kv, n_q_per_kv=self.n_q_per_kv, d_head=self.d_head,
            )
            k = rearrange(
                k, 'b s (n_kv d_head) -> b n_kv s d_head',
                n_kv=self.n_kv, d_head=self.d_head,
            )
            v = rearrange(
                v, 'b s (n_kv d_head) -> b n_kv s d_head',
                n_kv=self.n_kv, d_head=self.d_head,
            )
            score = einsum(
                q, k, 'b n_kv n_q_per_kv q d_head, b n_kv k d_head -> b n_kv n_q_per_kv q k'
            ) / sqrtd
            causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(x.device)
            score.masked_fill_(causal_mask, float('-inf'))
        else:
            assert inference
            q = self.W_q(x[:, -1])
            k = self.W_k(x[:, -1])
            v = self.W_v(x[:, -1])
            q = rearrange(
                q, 'b (n_kv n_q_per_kv d_head) -> b n_kv n_q_per_kv 1 d_head',
                n_kv=self.n_kv, n_q_per_kv=self.n_q_per_kv, d_head=self.d_head
            )
            k = rearrange(
                k, 'b (n_kv d_head) -> b n_kv 1 d_head',
                n_kv=self.n_kv, d_head=self.d_head
            )
            v = rearrange(
                v, 'b (n_kv d_head) -> b n_kv 1 d_head',
                n_kv=self.n_kv, d_head=self.d_head
            )
            k, v = kv_cache.add(k, v)
            score = einsum(
                q, k, 'b n_kv n_q_per_kv q d_head, b n_kv k d_head -> b n_kv n_q_per_kv q k'
            ) / sqrtd
        attn = torch.nn.functional.softmax(score, dim=-1)
        z = einsum(
            attn, v, 'b n_kv n_q_per_kv q v, b n_kv v d_head -> b n_kv n_q_per_kv q d_head'
        )
        z = rearrange(z, 'b n_kv n_q_per_kv s d_head -> b s (n_kv n_q_per_kv d_head)')
        return self.W_o(z), attn.flatten(1, 2)

# %%
class SlidingWindowAttention(Attention):
    def __init__(self, d_model, n_head, d_head, window_size):
        super(SlidingWindowAttention, self).__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_head
        self.window_size = window_size
        self.n_kv = n_head
        self.W_q = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_k = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_v = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_o = torch.nn.Linear(n_head * d_head, d_model, bias=False)

    def forward(self, x, kv_cache=None, inference=False):
        batch_size, seq_len, _ = x.shape
        sqrtd = torch.sqrt(torch.tensor(self.d_head))
        if kv_cache is None:
            q = self.W_q(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            k = self.W_k(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            score = einsum(
                q, k, 'b h q d, b h k d -> b h q k'
            ) / sqrtd
            ones = torch.ones(seq_len, seq_len).bool().to(x.device)
            causal_mask = torch.triu(ones, diagonal=1)
            window_mask = torch.tril(ones, diagonal=-self.window_size)
            mask = causal_mask | window_mask
            score.masked_fill_(mask, float('-inf'))
        else:
            assert inference
            q = self.W_q(x[:, -1]).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
            k = self.W_k(x[:, -1]).view(batch_size, 1, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x[:, -1]).view(batch_size, 1, self.n_head, self.d_head).transpose(1, 2)
            k, v = kv_cache.add(k, v)
            score = torch.einsum('b h q d, b h k d -> b h q k', q, k) / sqrtd
            if kv_cache.overflowed or kv_cache.cache_idx > self.window_size:
                score[..., :-self.window_size] = float('-inf')
        attn = torch.nn.functional.softmax(score, dim=-1)
        z = torch.matmul(attn, v).transpose(1, 2).contiguous().view(batch_size, -1, self.n_head * self.d_head)
        return self.W_o(z), attn
    
# %%
class FastSlidingWindowAttention(Attention):
    def __init__(self, d_model, n_head, d_head, window_size):
        super(FastSlidingWindowAttention, self).__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_head
        self.window_size = window_size
        self.n_kv = n_head
        self.W_q = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_k = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_v = torch.nn.Linear(d_model, n_head * d_head, bias=False)
        self.W_o = torch.nn.Linear(n_head * d_head, d_model, bias=False)

    def forward(self, x, kv_cache=None, inference=False):
        batch_size, seq_len, _ = x.shape
        sqrtd = torch.sqrt(torch.tensor(self.d_head))
        if kv_cache is None:
            # Optimized computation for NW elements
            q = self.W_q(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            k = self.W_k(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)

            # Use efficient indexing to extract sliding window segments
            k_pad = torch.nn.functional.pad(k, (0, 0, self.window_size - 1, 0))
            v_pad = torch.nn.functional.pad(v, (0, 0, self.window_size - 1, 0))
            k_window = k_pad.unfold(dimension=-2, size=self.window_size, step=1).transpose(-2, -1)
            v_window = v_pad.unfold(dimension=-2, size=self.window_size, step=1).transpose(-2, -1)
            k_window = k_window.flip(3).contiguous()
            v_window = v_window.flip(3).contiguous()

            # Compute scores
            score = einsum(q, k_window, 'b h q d, b h q w d -> b h q w') / sqrtd

            # Apply causal mask
            ones = torch.ones(seq_len, self.window_size).bool().to(x.device)
            causal_mask = torch.triu(ones, diagonal=1)
            score.masked_fill_(causal_mask, float('-inf'))
        else:
            assert inference
            q = self.W_q(x[:, -1]).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
            k = self.W_k(x[:, -1]).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
            v = self.W_v(x[:, -1]).view(batch_size, -1, self.n_head, self.d_head).transpose(1, 2)
            k, v = kv_cache.add(k, v)
            k_window = k[:, :, -self.window_size:].unsqueeze(2).contiguous()
            v_window = v[:, :, -self.window_size:].unsqueeze(2).contiguous()
            score = einsum(q, k_window, 'b h q d, b h q w d -> b h q w') / sqrtd
        attn = torch.nn.functional.softmax(score, dim=-1)
        z = einsum(attn, v_window, 'b h q w, b h q w d -> b h q d')
        z = rearrange(z, 'b h s d -> b s (h d)')
        return self.W_o(z), attn

# %%
x = torch.randn(2, 16, 256).to(device)
swa = SlidingWindowAttention(x.shape[-1], 8, 32, 4).to(device)

test_attention(swa, swa, 2, x.shape[1], 256, x.shape[1], plot=True)

# %%
swa_fast = FastSlidingWindowAttention(x.shape[-1], 8, 32, 4).to(device)
swa_fast.W_q.weight.data = swa.W_q.weight.data.clone()
swa_fast.W_k.weight.data = swa.W_k.weight.data.clone()
swa_fast.W_v.weight.data = swa.W_v.weight.data.clone()
swa_fast.W_o.weight.data = swa.W_o.weight.data.clone()

test_attention(swa, swa_fast, 2, x.shape[1], 256, x.shape[1], plot=True, out_only=True)
test_attention(swa, swa_fast, 2, x.shape[1], 256, swa_fast.window_size, plot=True, out_only=True)

# %%
results_df = run_benchmarks()

# %%
def plot_results(df):
    x_col = 'seq_len'
    time_cols = df.columns.drop(x_col)
    kv_cols = [col for col in time_cols if 'kv_cache' in col]
    non_kv_cols = [col for col in time_cols if 'kv_cache' not in col]
    fig = go.Figure()
    for col in non_kv_cols:
        fig.add_trace(go.Scatter(x=df[x_col], y=df[col], mode='lines', name=col))
    for col in kv_cols:
        fig.add_trace(go.Scatter(x=df[x_col], y=df[col], mode='lines', name=col, line=dict(dash='dash')))
    fig.update_layout(
        title="Benchmark Results",
        xaxis_title="Sequence Length",
        yaxis_title="Time (ms)",
        legend_title="Attention Mechanism",
        template="plotly_white"
    )
    fig.show()

plot_results(results_df)

# %%
results_df

# %%
swa = SlidingWindowAttention(x.shape[-1], 8, 32, x.shape[-2]).to(device)
sdpa = ScaledDotProductAttention(x.shape[-1], 8, 32).to(device)
test_attention(sdpa, swa, 2, 16, 256, False)

# %%
torch.tril(torch.ones(8, 8), diagonal=-8)
