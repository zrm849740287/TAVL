import torch
import torch.nn.functional as F


def self_correction_ramp(epoch, warmup_epochs, ramp_epochs):
    if epoch <= warmup_epochs:
        return 0.0
    return min(1.0, (epoch - warmup_epochs) / ramp_epochs)


def self_corrective_rollout(
        model,
        t,
        x_t,
        target,
        condition,
        predicted_velocity,
        target_velocity,
        min_step_ratio,
        max_step_ratio,
        max_start_time,
        correction_fraction,
        sc_generator=None,
):
    if not 0 < min_step_ratio <= max_step_ratio < 1:
        raise ValueError("Expected 0 < min_step_ratio <= max_step_ratio < 1")
    if not 0 < max_start_time < 1 or not 0 < correction_fraction <= 1:
        raise ValueError("Invalid correction parameters")
    dtype = torch.float64 if x_t.dtype == torch.float64 else torch.float32
    time_values = t.to(device=x_t.device, dtype=dtype).reshape(-1).expand(x_t.size(0))
    eligible_indices = torch.nonzero(
        time_values <= max_start_time, as_tuple=False
    ).flatten()
    if eligible_indices.numel() == 0:
        return None

    start_time = time_values.index_select(0, eligible_indices)
    random_values = torch.rand(
        start_time.shape,
        generator=sc_generator,
        device=sc_generator.device if sc_generator is not None else "cpu",
        dtype=torch.float32,
    ).to(device=start_time.device, dtype=start_time.dtype)
    step_ratio = min_step_ratio + (
        max_step_ratio - min_step_ratio
    ) * random_values
    next_time = start_time + step_ratio * (1.0 - start_time)
    time_delta = (next_time - start_time).view(-1, 1, 1, 1)
    remaining_time = (1.0 - next_time).view(-1, 1, 1, 1)

    selected_x_t = x_t.index_select(0, eligible_indices)
    selected_target = target.index_select(0, eligible_indices)
    selected_condition = condition.index_select(0, eligible_indices)
    selected_velocity = predicted_velocity.detach().index_select(
        0, eligible_indices
    )
    selected_target_velocity = target_velocity.index_select(
        0, eligible_indices
    )

    with torch.no_grad():
        rollout_state = selected_x_t + time_delta * selected_velocity
        ideal_next_state = selected_x_t + time_delta * selected_target_velocity
        rollout_deviation = rollout_state - ideal_next_state
        rollout_offset_rmse = rollout_deviation.square().mean().sqrt()

    correction_velocity = model(
        next_time,
        rollout_state,
        selected_condition,
    )
    correction_residual = (
        remaining_time * (correction_velocity - selected_target_velocity)
        + correction_fraction * rollout_deviation
    )
    horizon_normalizer = remaining_time.square().expand_as(
        correction_residual
    ).sum().clamp_min(1e-8)
    correction_loss = correction_residual.square().sum() / horizon_normalizer

    with torch.no_grad():
        endpoint_projection = (
            rollout_state + remaining_time * correction_velocity.detach()
        )
        desired_endpoint = selected_target + (
            1.0 - correction_fraction
        ) * rollout_deviation
        endpoint_rmse = (
            endpoint_projection - selected_target
        ).square().mean().sqrt()
        damped_endpoint_rmse = (
            endpoint_projection - desired_endpoint
        ).square().mean().sqrt()

    return {
        "loss": correction_loss,
        "rollout_offset_rmse": rollout_offset_rmse,
        "endpoint_rmse": endpoint_rmse,
        "damped_endpoint_rmse": damped_endpoint_rmse,
        "step_ratio": step_ratio.mean().detach(),
        "next_time": next_time.mean().detach(),
        "sample_count": int(eligible_indices.numel()),
    }


def dsc_loss(
        model, target, condition, t, noise, epoch, batch_index, sc_generator=None,
        loss_weight=0.1, warmup_epochs=20, ramp_epochs=20, update_interval=4,
        min_step_ratio=0.1, max_step_ratio=0.3, max_start_time=0.8,
        correction_fraction=0.25,
):
    if ramp_epochs < 1 or warmup_epochs < 0 or update_interval < 1 or loss_weight < 0:
        raise ValueError("Invalid self-correction schedule")
    if target.shape != noise.shape or target.shape != condition.shape or target.ndim != 4:
        raise ValueError("Expected matching BCHW tensors")
    t = t.to(device=target.device).reshape(-1).expand(target.size(0))
    time = t.reshape(-1, 1, 1, 1)
    x_t = time * target + (1.0 - time) * noise
    velocity = target - noise
    prediction = model(t, x_t, condition)
    loss = F.mse_loss(prediction, velocity)
    weight = loss_weight * self_correction_ramp(epoch, warmup_epochs, ramp_epochs)
    if weight > 0 and (batch_index + 1) % update_interval == 0:
        correction = self_corrective_rollout(
            model, t, x_t, target, condition, prediction, velocity,
            min_step_ratio, max_step_ratio, max_start_time, correction_fraction, sc_generator,
        )
        if correction is not None:
            loss = loss + weight * correction["loss"]
    return loss
