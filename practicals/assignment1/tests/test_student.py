"""Three behaviour tests for the assignment: each one names the mistake it catches.

They are written so that they hold for the baseline and for the variant
(tied or separate output weights).
"""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
import math
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from model import Config, GPT
from train import make_targets
#from tools import prompt

torch.set_num_threads(2)


def test_prompt_genetation():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    

    prompt = [1, 5, 7]                
    count = 2
    out1 = model.generate(prompt, count=count, temperature=0.0, top_k=0, stop=None)
    out2 = model.generate(prompt, count=count, temperature=0.0, top_k=0, stop=None)
    assert len(out1)==len(prompt)+count
    assert out1==out2
    assert out1[:len(prompt)] == prompt
    #print(out1)

def test_attention_matrix(monkeypatch):          # Name der Fixture = Parametername
       torch.manual_seed(0)
       model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
       attn = model.blocks[0].attn                  # das Modul, das wir beobachten
       B, T, C = 2, 6, 16
       x = torch.randn(B, T, C)

       seen = {}
       original = F.softmax                         # VOR dem Patchen merken

       def spy(tensor, dim=None, *args, **kwargs):
           result = original(tensor, dim=dim, *args, **kwargs)
           seen["scores"] = tensor.detach().clone()
           seen["weights"] = result.detach().clone()
           return result

       monkeypatch.setattr(torch.nn.functional, "softmax", spy)   # kein try/finally nötig

       attn(x, model.cos, model.sin)                # ← dieser Aufruf löst den Spion aus

       w = seen["weights"]                          # [B, H, T, T]
       #print(w)
       s = seen["scores"]
       #print(s)

       for t in w:
           for m in t:
            n = len(m)
            c = 0
            #print(m)
            for i in m:
                    print(i)
                    
                    i = list(i)
                    c+=1
                    assert (i[c:].count(0)==n-c), "die zukunfgt ist nicht 0"
                    assert np.mean(np.array(i)>=0)==1
                    assert math.isclose(sum(i),1,rel_tol=1e-5), f"die summe ist nicht 1 sondern: {sum(i)}"

def test_make_target(): 
    windos = torch.arange(18).reshape(2, 9)
    inputs, targets = make_targets(windos)
    assert torch.equal(inputs, windos[:,:-1])
    assert torch.equal(targets, windos[:,1:])

    
if __name__ == "__main__":
    #test_prompt_genetation()
    test_attention_matrix()
    #main()

