"""仅注册当前仓库的盲走任务。"""

from mjlab.tasks.registry import register_mjlab_task

from cyberdog_mjlab.tasks.amp.env_cfg import (
    cyberdog2_amp25_env_cfg,
    cyberdog2_amp_env_cfg,
)
from cyberdog_mjlab.tasks.amp.rl.runner import AmpOnPolicyRunner
from cyberdog_mjlab.tasks.amp.rl_cfg import amp25_runner_cfg, amp_runner_cfg
from cyberdog_mjlab.tasks.env_cfg import cyberdog2_flat_env_cfg
from cyberdog_mjlab.tasks.rl_cfg import ppo_runner_cfg
from cyberdog_mjlab.tasks.rough_cfg import cyberdog2_rough_env_cfg, rough_runner_cfg
from cyberdog_mjlab.tasks.runner import VelocityOnPolicyRunner

register_mjlab_task(
    task_id="CyberDog2-Rough",
    env_cfg=cyberdog2_rough_env_cfg(),
    play_env_cfg=cyberdog2_rough_env_cfg(play=True),
    rl_cfg=rough_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="CyberDog2-Flat",
    env_cfg=cyberdog2_flat_env_cfg(),
    play_env_cfg=cyberdog2_flat_env_cfg(play=True),
    rl_cfg=ppo_runner_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="CyberDog2-AMP-Flat",
    env_cfg=cyberdog2_amp_env_cfg(),
    play_env_cfg=cyberdog2_amp_env_cfg(play=True),
    rl_cfg=amp_runner_cfg(),
    runner_cls=AmpOnPolicyRunner,
)

register_mjlab_task(
    task_id="CyberDog2-AMP-Flat-25cm",
    env_cfg=cyberdog2_amp25_env_cfg(),
    play_env_cfg=cyberdog2_amp25_env_cfg(play=True),
    rl_cfg=amp25_runner_cfg(),
    runner_cls=AmpOnPolicyRunner,
)
