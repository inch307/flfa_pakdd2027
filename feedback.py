import torch
from torch import nn
from torch.nn import functional as F


class ConvBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, feedback, settings):
        ctx.save_for_backward(x, bias, feedback)
        ctx.settings = settings
        return F.conv2d(x, weight, bias, *settings)

    @staticmethod
    def backward(ctx, grad):
        x, bias, feedback = ctx.saved_tensors
        grad_input = torch.nn.grad.conv2d_input(x.shape, feedback, grad, *ctx.settings)
        grad_weight = torch.nn.grad.conv2d_weight(x, feedback.shape, grad, *ctx.settings)
        grad_bias = grad.sum(dim=(0, 2, 3)) if bias is not None else None
        return grad_input, grad_weight, grad_bias, None, None


class LinearBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, feedback):
        ctx.save_for_backward(x, bias, feedback)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad):
        x, bias, feedback = ctx.saved_tensors
        grad_input = grad.matmul(feedback)
        flat_grad = grad.reshape(-1, grad.size(-1))
        grad_weight = flat_grad.t().matmul(x.reshape(-1, x.size(-1)))
        grad_bias = flat_grad.sum(dim=0) if bias is not None else None
        return grad_input, grad_weight, grad_bias, None


class Feedback(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.register_buffer("B", layer.weight.detach().clone())
        if isinstance(layer, nn.Conv2d):
            self.settings = (layer.stride, layer.padding, layer.dilation, layer.groups)
        else:
            self.settings = None

    def forward(self, x):
        if self.settings is None:
            return LinearBackward.apply(x, self.weight, self.bias, self.B)
        return ConvBackward.apply(x, self.weight, self.bias, self.B, self.settings)

    @torch.no_grad()
    def rescale(self):
        local = self.weight.flatten(1).norm(p=2, dim=1, keepdim=True)
        rows = self.B.flatten(1)
        ratio = local / (rows.norm(p=2, dim=1, keepdim=True) + 1e-8)
        self.B.copy_((rows * ratio).view_as(self.B))
