import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from mac_alpha_zero.network import AlphaZeroNet


def loss_fn(
    net: AlphaZeroNet,
    obs: mx.array,
    policy: mx.array,
    z: mx.array,
    policy_weight: mx.array | None = None,
    value_weight: mx.array | None = None,
) -> mx.array:
    """Cross-entropy to the search policy plus squared error to the game outcome.

    With per-sample weights, each term is the weighted mean, so a sample can train one
    head only (weight 0 for the other).
    """
    logits, value = net(obs)
    cross_entropy = -(policy * nn.log_softmax(logits, axis=-1)).sum(axis=-1)
    squared = mx.square(value - z)
    return _mean(cross_entropy, policy_weight) + _mean(squared, value_weight)


def _mean(x: mx.array, weight: mx.array | None) -> mx.array:
    if weight is None:
        return x.mean()
    return (x * weight).sum() / mx.maximum(weight.sum(), 1)


def train_step(
    net: AlphaZeroNet,
    optimizer: optim.Optimizer,
    obs: mx.array,
    policy: mx.array,
    z: mx.array,
    policy_weight: mx.array | None = None,
    value_weight: mx.array | None = None,
) -> float:
    """One gradient step. The network must be in train mode."""
    loss, grads = nn.value_and_grad(net, loss_fn)(net, obs, policy, z, policy_weight, value_weight)
    optimizer.update(net, grads)
    mx.eval(net.parameters(), optimizer.state)
    return loss.item()
