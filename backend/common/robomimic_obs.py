"""Map Q2RL observations to raw observations for robomimic RolloutPolicy."""

from collections import OrderedDict


def get_robomimic_obs(obs):
    return OrderedDict(
        robot0_eef_pos=obs[:3], robot0_eef_quat=obs[3:7],
        robot0_gripper_qpos=obs[7:9], object=obs[9:],
    )


def get_robomimic_obs_img(obs):
    # Keep HWC uint8 images intact. RolloutPolicy converts them exactly once.
    return OrderedDict(
        robot0_eef_pos=obs["state"][:3], robot0_eef_quat=obs["state"][3:7],
        robot0_gripper_qpos=obs["state"][7:9],
        agentview_image=obs["front"], robot0_eye_in_hand_image=obs["wrist"],
    )
