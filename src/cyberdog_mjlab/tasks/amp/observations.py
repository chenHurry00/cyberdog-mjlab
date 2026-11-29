"""与专家数据共用的无噪声刚体特征。"""

from cyberdog_mjlab.tasks.amp.rl.amp_features import multi_body_state


def amp_state(env):
    data = env.scene["robot"].data
    ids, anchor = env.amp_body_ids, env.amp_anchor_body_id
    return multi_body_state(
        data.body_link_pos_w[:, ids],
        data.body_link_quat_w[:, ids],
        data.body_link_lin_vel_w[:, ids],
        data.body_link_ang_vel_w[:, ids],
        data.body_link_pos_w[:, anchor],
        data.body_link_quat_w[:, anchor],
    )
