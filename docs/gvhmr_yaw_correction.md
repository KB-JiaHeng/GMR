# GVHMR Yaw Correction: Fixing the ±180° Boundary Issue

## Problem Description

When using GVHMR output for motion retargeting, some subjects fail to retarget properly while others from the same video succeed. The symptoms include:
- Very high IK error (e.g., 6.76 instead of ~0.8)
- Unstable root rotation that changes dramatically between frames
- Joint angles exceeding normal ranges (e.g., `dof_pos` range of [-2.78, 2.81] instead of [-1.7, 1.6])

## Root Cause

### The ±180° Boundary Problem

After coordinate system transformation (via `rotation_matrix` and `rot_offset`), the pelvis yaw angle can end up on either side of the ±180° boundary:

| Subject | Original Yaw | After Processing | IK Result |
|---------|--------------|------------------|-----------|
| box2_p0 | -87.2° | **-177.2°** | FAIL (error=6.76) |
| box3_p0 | -96.1° | **+173.8°** | OK (error=0.83) |

These two subjects differ by only **~9°** in original orientation, but after processing:
- box2_p0 ends up at -177.2° (negative side of ±180°)
- box3_p0 ends up at +173.8° (positive side of ±180°)

### Why This Causes IK Failure

The IK solver uses rotation vector (rotvec) representation to compute orientation error. When the target yaw crosses the ±180° boundary:

1. **box2_p0**: Target yaw = -177.2° → rotvec Z component = **-3.09 rad**
2. **box3_p0**: Target yaw = +173.8° → rotvec Z component = **+3.03 rad**

The **sign difference** in rotvec causes the IK solver to choose **opposite rotation directions**:
- box2_p0: IK rotates in the **negative** direction (0° → -11° → ...)
- box3_p0: IK rotates in the **positive** direction (0° → +11° → +95° → ...)

The positive direction converges successfully to ~174°, while the negative direction fails to converge.

### Visualization

```
                    +180°
                      |
         box3_p0 --> +173.8°
                      |
    -90° ─────────────┼───────────── +90°
                      |
         box2_p0 --> -177.2°
                      |
                    -180°

From 0° (robot initial state):
  - To +173.8°: Rotate counterclockwise 174° ✓
  - To -177.2°: Rotate clockwise 177° ✗ (IK fails)
```

## Solution

### Pre-rotate Robot Root (Minimal Fix)

The fix is implemented in `retarget()` function in `general_motion_retargeting/motion_retarget.py`.

**Key idea**: Before running IK, check if the target pelvis yaw is far from the current robot yaw (>90°). If so, pre-rotate the robot's root to the target yaw. This gives IK a better starting point.

```python
def retarget(self, human_data, offset_to_ground=False):
    self.update_targets(human_data, offset_to_ground)

    # Fix ±180° boundary issue
    target_yaw = get_target_pelvis_yaw()
    current_yaw = get_robot_root_yaw()
    yaw_diff = normalize_angle(target_yaw - current_yaw)

    if abs(yaw_diff) > 90°:
        # Pre-rotate robot root to target yaw
        set_robot_root_yaw(target_yaw)

    # Then run IK...
```

### Why This Works

- **Preserves relative orientation**: Input data is unchanged, only robot's starting position changes
- **IK starts closer to target**: Reduces rotation needed, avoids wrong direction choice
- **Minimal change**: Only affects the robot's initial root orientation, not the input data

### Before vs After

| Subject | Before Fix | After Fix |
|---------|------------|-----------|
| box2_p0 | IK_error=6.76 ❌ | IK_error=0.73 ✓ |
| Relative orientation (p0 vs p1) | 180.5° | 182.4° (preserved) |

## Technical Details

### Why Only Yaw (Z-axis)?

- The robot stands upright on the ground
- Roll (X) and Pitch (Y) rotations are constrained by the robot's body structure
- Only Yaw (Z) rotation is "free" and can take any value
- The ±180° boundary issue only affects the yaw angle

### Why Pre-rotate Instead of Modifying Input?

Pre-rotating the robot root:
1. **Preserves relative motion**: All subjects keep their original orientations relative to each other
2. **No data modification**: Input data stays intact
3. **Per-frame adaptive**: Each frame gets optimal starting point

## Related Files

- `general_motion_retargeting/motion_retarget.py`: Contains the fix in `retarget()` function
