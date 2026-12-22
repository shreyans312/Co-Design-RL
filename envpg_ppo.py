"""SB3 PPO for nominal trajectories with the two-copy EnvPG design update."""
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.logger import Logger

from rl_config import PPO_CONFIG


def make_ppo(seed, gamma, horizon, episodes, checkpoint=None, learning_rate=None, target_kl=None):
    config = PPO_CONFIG["algorithm"]
    # The building simulator supplies complete episodes outside SB3's collector
    model = PPO("MlpPolicy", None, device="cpu", seed=seed, gamma=gamma,
                n_steps=horizon * episodes, batch_size=config["minibatch_size"],
                learning_rate=config["learning_rate"] if learning_rate is None else learning_rate,
                target_kl=target_kl, n_epochs=config["epochs"],
                gae_lambda=config["gae_lambda"], clip_range=config["clip_ratio"],
                vf_coef=config["value_coefficient"], ent_coef=0.,
                policy_kwargs=dict(net_arch=list(config["hidden_sizes"])),
                _init_setup_model=False)
    model.n_envs = 1
    model.observation_space = spaces.Box(-np.inf, np.inf, (11 if checkpoint else 12,), dtype=np.float32)
    if checkpoint:
        source = PPO.load(checkpoint, device="cpu")
        model.policy_kwargs = source.policy_kwargs
        model.action_space = source.action_space
    else:
        model.action_space = spaces.Box(-np.inf, np.inf, (2,), dtype=np.float32)
    model._setup_model()
    if checkpoint:
        model.policy.load_state_dict(source.policy.state_dict())
        model.policy.optimizer.load_state_dict(source.policy.optimizer.state_dict())
    model.set_logger(Logger(None, []))
    return model


def policy_observations(model, observations):
    if model.observation_space.shape == (12,):
        return observations
    # Stored PV availability times nominal PV divided by the encoder's PV scale
    return torch.cat((observations[..., :3], observations[..., 3:4] * observations[..., 10:11],
                      observations[..., 4:9], observations[..., 10:12]), dim=-1)


def distribution(model, observations):
    shape = observations.shape[:-1] + (2,)
    normal = model.policy.get_distribution(policy_observations(model, observations).reshape(-1, model.observation_space.shape[0])).distribution
    return torch.distributions.Normal(normal.loc.reshape(shape), normal.scale.reshape(shape))


def bounded_log_prob(log_probs, latent):
    log_jac = 2 * (np.log(2.) - latent - torch.nn.functional.softplus(-2 * latent))
    return log_probs - log_jac.sum(-1)


@torch.no_grad()
def discounted_cost_to_go(costs, gamma):
    """Discount observed costs within each finite week, without bootstrapping."""
    returns = torch.empty_like(costs)
    running = torch.zeros_like(costs[:, 0])
    for hour in reversed(range(costs.shape[1])):
        running = costs[:, hour] + gamma * running
        returns[:, hour] = running
    return returns


@torch.no_grad()
def fill_buffer(model, trajectory, alpha):
    buffer = model.rollout_buffer
    buffer.reset()
    rows = trajectory.flatten(0, 1)
    observations = torch.cat((rows[:, :10], rows[:, 12:14]), dim=1)
    observations = policy_observations(model, observations)
    latent = rows[:, 10:12]
    values, log_probs, _ = model.policy.evaluate_actions(observations, latent)
    # Apply entropy in the bounded action space once, through the soft reward
    rewards = -rows[:, -2] - alpha * bounded_log_prob(log_probs, latent)
    starts = torch.roll(rows[:, -1], 1)
    if len(rows) != buffer.buffer_size or not trajectory[:, -1, -1].all():
        raise ValueError("Expected complete nominal weeks")
    for i in range(len(rows)):
        buffer.add(observations[i].numpy(), latent[i].numpy(), rewards[i].numpy(),
                   starts[i].numpy(), values[i], log_probs[i:i+1])
    buffer.compute_returns_and_advantage(torch.zeros(1), np.ones(1, dtype=bool))
    model.num_timesteps += len(rows)
