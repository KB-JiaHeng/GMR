import pickle, os
import numpy as np
import torch
from pathlib import Path

# Add GMR to path for importing KinematicsModel
import sys
GMR_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(GMR_ROOT))

from general_motion_retargeting.kinematics_model import KinematicsModel


HDMI_BODY_NAMES = {
    "g1": [
    "pelvis",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
    ],
    "pm01":[
        "LINK_BASE",
        "LINK_HIP_PITCH_L",
        "LINK_HIP_ROLL_L",
        "LINK_HIP_YAW_L",
        "LINK_KNEE_PITCH_L",
        "LINK_ANKLE_PITCH_L",
        "LINK_ANKLE_ROLL_L",
        "LINK_HIP_PITCH_R",
        "LINK_HIP_ROLL_R",
        "LINK_HIP_YAW_R",
        "LINK_KNEE_PITCH_R",
        "LINK_ANKLE_PITCH_R",
        "LINK_ANKLE_ROLL_R",
        "LINK_TORSO_YAW",
        "LINK_SHOULDER_PITCH_L",
        "LINK_SHOULDER_ROLL_L",
        "LINK_SHOULDER_YAW_L",
        "LINK_ELBOW_PITCH_L",
        "LINK_ELBOW_YAW_L",
        "LINK_SHOULDER_PITCH_R",
        "LINK_SHOULDER_ROLL_R",
        "LINK_SHOULDER_YAW_R",
        "LINK_ELBOW_PITCH_R",
        "LINK_ELBOW_YAW_R",
        "LINK_HEAD_YAW",
    ]
}

HDMI_JOINT_NAMES = {
    "g1": [    
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ],
    "pm01": [
        "J00_HIP_PITCH_L", "J01_HIP_ROLL_L", "J02_HIP_YAW_L",
        "J03_KNEE_PITCH_L", "J04_ANKLE_PITCH_L", "J05_ANKLE_ROLL_L",
        "J06_HIP_PITCH_R", "J07_HIP_ROLL_R", "J08_HIP_YAW_R",
        "J09_KNEE_PITCH_R", "J10_ANKLE_PITCH_R", "J11_ANKLE_ROLL_R",
        "J12_WAIST_YAW",
        "J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
        "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L",
        "J18_SHOULDER_PITCH_R", "J19_SHOULDER_ROLL_R", "J20_SHOULDER_YAW_R",
        "J21_ELBOW_PITCH_R", "J22_ELBOW_YAW_R",
        "J23_HEAD_YAW",
    ],
}

from rich import print
print(f"GMR ROOT {GMR_ROOT}")

ROBOT_XML_PATHS = {
    "g1": GMR_ROOT / "assets" / "unitree_g1" / "g1_mocap_29dof.xml",
    "pm01": GMR_ROOT / "assets" / "engineai_pm01" / "serial_pm_v2_expanded.xml",
}

def _finite_diff_first_order(arr, dt):
    """Simple first-order/central finite difference along time axis."""
    vel = np.zeros_like(arr)
    vel[1:-1] = (arr[2:] - arr[:-2]) / (2 * dt)
    vel[0] = (arr[1] - arr[0]) / dt
    vel[-1] = (arr[-1] - arr[-2]) / dt
    return vel


def _quat_conj(q):
    """Quaternion conjugate, input/output are wxyz."""
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def _quat_mul(q1, q2):
    """Quaternion multiplication, inputs/outputs are wxyz."""
    w1, x1, y1, z1 = np.split(q1, 4, axis=-1)
    w2, x2, y2, z2 = np.split(q2, 4, axis=-1)
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return np.concatenate([w, x, y, z], axis=-1)


def _angular_velocity_from_quat(quat, dt):
    """
    Approximate angular velocity from quaternion trajectory (wxyz).
    Uses finite differences on relative rotation.
    """
    # Relative rotation between consecutive frames
    dq = _quat_mul(quat[1:], _quat_conj(quat[:-1]))
    # Ensure shortest path
    dq = np.where(dq[..., :1] < 0, -dq, dq)
    ang_vel_mid = 2.0 * dq[..., 1:] / dt  # small-angle approximation
    # Align shape with original time dimension
    ang_vel = np.zeros_like(quat[..., 1:])
    ang_vel[1:] = ang_vel_mid
    ang_vel[0] = ang_vel[1]
    return ang_vel


def compute_body_poses_from_qpos(root_pos, root_rot, dof_pos, xml_path, device="cuda"):
    """
    使用 forward kinematics 计算所有 body 的世界坐标位置和旋转。

    Args:
        root_pos: [T, 3] pelvis 位置
        root_rot: [T, 4] pelvis 旋转 (xyzw 格式)
        dof_pos: [T, num_joints] 关节角度
        xml_path: G1/PM01 机器人 XML 模型路径
        device: "cpu" 或 "cuda"

    Returns:
        body_pos_w: [T, num_bodies, 3] 所有 body 的世界坐标位置
        body_quat_w: [T, num_bodies, 4] 所有 body 的旋转 (wxyz 格式)
        body_names: List[str] body 名称列表
    """
    kinematics_model = KinematicsModel(str(xml_path), device=device)

    # 转换为 torch tensor
    root_pos_t = torch.from_numpy(root_pos).float().to(device)
    root_rot_t = torch.from_numpy(root_rot).float().to(device)  # xyzw
    dof_pos_t = torch.from_numpy(dof_pos).float().to(device)

    # 计算 FK
    body_pos, body_rot = kinematics_model.forward_kinematics(
        root_pos_t, root_rot_t, dof_pos_t
    )

    # 转换回 numpy
    body_pos_w = body_pos.cpu().numpy()
    body_rot_xyzw = body_rot.cpu().numpy()

    # 将 body_rot 从 xyzw 转为 wxyz（HDMI 格式）
    body_quat_w = body_rot_xyzw[..., [3, 0, 1, 2]]  # xyzw -> wxyz

    return body_pos_w, body_quat_w, kinematics_model.body_names


def filter_and_reorder_bodies(body_pos, body_quat, gmr_body_names, target_body_names):
    """
    过滤并重排序 body 数据以匹配 HDMI 格式。

    Args:
        body_pos: [T, num_bodies_gmr, 3]
        body_quat: [T, num_bodies_gmr, 4]
        gmr_body_names: List[str] GMR 输出的 body 名称列表
        target_body_names: List[str] HDMI 需要的 body 名称列表

    Returns:
        filtered_body_pos: [T, num_bodies_hdmi, 3]
        filtered_body_quat: [T, num_bodies_hdmi, 4]
    """
    indices = [gmr_body_names.index(name) for name in target_body_names]
    return body_pos[:, indices, :], body_quat[:, indices, :]


if __name__ == "__main__":
    root_dir = "/home/sihengzhao/research/GMR/output/gvhmr/siheng_dual_box2"
    save_dir = "/home/sihengzhao/research/HDMI-Multi/test_data/dual_box"
    robot_names = ["g1", "pm01"]
    os.makedirs(save_dir, exist_ok=True)

    pkl_files = [f for f in os.listdir(root_dir) if f.endswith(".pkl")]

    for idx, name in enumerate(pkl_files):
        print(f"Processing {name}...")
        with open(os.path.join(root_dir, name), "rb") as f:
            motion_data = pickle.load(f)

        # 从 pkl 读取原始数据
        root_pos = motion_data["root_pos"]    # [T, 3]
        root_rot = motion_data["root_rot"]    # [T, 4] xyzw (gvhmr_to_robot.py 保存时已转换)
        dof_pos = motion_data["dof_pos"]      # [T, num_joints]
        if dof_pos.shape[1] == 43:
            dof_pos = np.concatenate([dof_pos[:, :22], dof_pos[:, 29:36]], axis=1)
        
        fps = motion_data.get("fps", 30.0)
        dt = 1.0 / fps

        print(f"  Frames: {root_pos.shape[0]}, FPS: {fps}")

        # 使用 FK 计算所有 body 位置和旋转
        body_pos_w, body_quat_w, gmr_body_names = compute_body_poses_from_qpos(
            root_pos, root_rot, dof_pos, ROBOT_XML_PATHS[robot_names[idx]]
        )
        print(f"  GMR bodies: {len(gmr_body_names)}")

        # 过滤和重排序 body 以匹配 HDMI 格式
        body_pos_w, body_quat_w = filter_and_reorder_bodies(
            body_pos_w, body_quat_w, gmr_body_names, HDMI_BODY_NAMES[robot_names[idx]]
        )
        print(f" For Robot {robot_names[idx]}: HDMI bodies: {len(HDMI_BODY_NAMES[robot_names[idx]])}")

        # 计算速度（使用有限差分）
        body_lin_vel_w = _finite_diff_first_order(body_pos_w, dt)
        body_ang_vel_w = _angular_velocity_from_quat(body_quat_w, dt)
        joint_vel = _finite_diff_first_order(dof_pos, dt)

        # 保存
        motion_name = name.replace(".pkl", "")
        motion_dir = os.path.join(save_dir, motion_name)
        os.makedirs(motion_dir, exist_ok=True)
        save_name = os.path.join(motion_dir, "motion.npz")
        np.savez(
            save_name,
            body_pos_w=body_pos_w,
            body_quat_w=body_quat_w,
            body_lin_vel_w=body_lin_vel_w,
            body_ang_vel_w=body_ang_vel_w,
            joint_pos=dof_pos,
            joint_vel=joint_vel,
        )
        print(f"  Saved to {save_name}")
        print(f"  Output shapes: body_pos_w={body_pos_w.shape}, joint_pos={dof_pos.shape}")
