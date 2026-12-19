"""Generates the small .tflite fixtures in src/test/resources/models. Needs litert-torch (tested with 0.11.1)."""
import sys, pathlib, torch, litert_torch
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)

class AddSub(torch.nn.Module):  # two inputs and two outputs: catches swapped indices
    def forward(self, a, b):
        return a + b, a - b

class Scale(torch.nn.Module):
    def __init__(self, k):
        super().__init__(); self.k = k
    def forward(self, x):
        return x * self.k

class Conv(torch.nn.Module):  # exercises XNNPACK's convolution path with known weights
    def __init__(self):
        super().__init__(); self.c = torch.nn.Conv2d(1, 1, 3, padding=1, bias=False)
        torch.nn.init.ones_(self.c.weight)
    def forward(self, x):
        return self.c(x)

f = torch.ones(1, 4)
# The example inputs must be different objects: if one tensor is passed twice, the exported graph
# reads a single input for both operands and silently computes b + b.
litert_torch.convert(AddSub().eval(), (f, torch.zeros(1, 4))).export(str(out / "add_sub.tflite"))
litert_torch.convert(AddSub().eval(), (torch.ones(2, 3, dtype=torch.int32), torch.zeros(2, 3, dtype=torch.int32))).export(str(out / "add_sub_int32.tflite"))
litert_torch.convert(Conv().eval(), (torch.ones(1, 1, 8, 8),)).export(str(out / "conv.tflite"))
litert_torch.signature("double", Scale(2.0).eval(), (f,)).signature("triple", Scale(3.0).eval(), (f,)).convert().export(str(out / "two_signatures.tflite"))
