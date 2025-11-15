import torch
import torch.nn as nn
from torch.nn import functional as F

#variables
device = 'cuda' if torch.cuda.is_available() else 'cpu'
batch_size=64
block_size=256
iters=5000
n_embed=384
n_head=6
n_layer=6
dropout = 0.2
learning_rate = 3e-4

#reading file
with open("input.txt","r") as f:
    text=f.read()

#initializing vocab
chars=sorted(list(set(text)))
vocab_size=len(chars)
stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join(itos[c] for c in l)
data = torch.tensor(encode(text), dtype = torch.long)

#data spliting
n=int(len(data)*0.9)
train_data=data[:n]
val_data=data[n:]

#functions definition
def get_batch(batchtype):
    data = train_data if batchtype=="train" else val_data
    ix = torch.randint(len(data)-block_size,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device),y.to(device)

@torch.no_grad()
def estimate_loss():
  out={}
  m.eval()
  for split in ['train','val']:
    losses=torch.zeros(200)
    for k in range (200):
      x,y=get_batch(split)
      logits, loss = m(x,y)
      losses[k]=loss.item()
    out[split]=losses.mean()
  m.train()
  return out

class Head(nn.Module):
  def __init__(self,head_size):
    super().__init__()
    self.key=nn.Linear(n_embed,head_size,bias=False)
    self.query=nn.Linear(n_embed,head_size,bias=False)
    self.value=nn.Linear(n_embed,head_size,bias=False)
    self.register_buffer('trill', torch.tril(torch.ones(block_size, block_size)))
    self.drop=nn.Dropout(dropout)
  def forward(self,x):
    B,T,C=x.shape
    k=self.key(x)
    q=self.query(x)
    v=self.value(x)
    wei=q @ k.transpose(-2,-1)*C**-0.5
    wei=wei.masked_fill(self.trill[:T,:T]==0, float('-inf'))
    wei=F.softmax(wei,dim=-1)
    wei=self.drop(wei)
    out=wei @ v
    return out

class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, head_size):
    super().__init__()
    self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    self.projection = nn.Linear(n_embed, n_embed)
    self.drop = nn.Dropout(dropout)

  def forward(self, x):
    out = torch.cat([h(x) for h in self.heads], dim=-1)
    out = self.drop(self.projection(out))
    return out

class FeedForward(nn.Module):

  def __init__(self, n_embed):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(n_embed, n_embed*4),
      nn.ReLU(),
      nn.Linear(n_embed*4, n_embed),
      nn.Dropout(dropout)
    )

  def forward(self,x):
    return self.net(x)

class Block(nn.Module):

  def __init__(self, n_embed, n_head):
     super().__init__()
     headsize = n_embed//n_head
     self.self_attention = MultiHeadAttention(n_head, headsize)
     self.fw = FeedForward(n_embed)
     self.ln1 = nn.LayerNorm(n_embed)
     self.ln2 = nn.LayerNorm(n_embed)

  def forward(self, x):
    x = self.self_attention(self.ln1(x)) + x
    x = self.fw(self.ln2(x)) + x
    return x


#model definition
class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table=nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table=nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self,idx,targets=None):
        B,T=idx.shape
        token_embed=self.token_embedding_table(idx)
        position_embed=self.position_embedding_table(torch.arange(T, device=device))
        x=token_embed+position_embed
        x=self.blocks(x)
        x=self.ln_f(x)
        logits=self.lm_head(x)
        if targets is None: loss=None
        else:
            B,T,C=logits.shape
            logits=logits.view(B*T,C)
            targets=targets.view(B*T)
            loss=F.cross_entropy(logits,targets)
        return logits, loss
    
    def generate(self,idx,max_new_tokens):
        for _ in range (max_new_tokens):
            idx_con=idx[:, -block_size:]
            logits,loss=self(idx_con)
            logits=logits[:,-1,:]
            probs=F.softmax(logits, dim=-1)
            idx_next=torch.multinomial(probs,num_samples=1)
            idx=torch.cat((idx,idx_next),dim=1)
        return idx

m=GPT()
m=m.to(device)
optimizer=torch.optim.AdamW(m.parameters(), learning_rate)

for steps in range(iters+1):
    if not steps%500:
      out=estimate_loss()
      print(f"step {steps}: train loss: {out['train']:.4f}, val loss: {out['val']:.4f}")
    xb,yb=get_batch("train")
    logits,loss=m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
idx=torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(idx,max_new_tokens=100)[0].tolist()))