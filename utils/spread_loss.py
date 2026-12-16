import torch


# Hyperparameters
SPREAD_WEIGHT = 0.05
CONTRAST_THRESHOLD = 0.05
SPREAD_SCALE = 0.05


def spread_loss(
    image,
    gt_image,
    threshold=CONTRAST_THRESHOLD,
    scale=SPREAD_SCALE,
):
    """
    Detect bilateral spreading around thin local structures.

    Inputs:
        image: rendered RGB image [3, H, W]
        gt_image: ground-truth RGB image [3, H, W]

    Returns:
        loss: differentiable spread loss
        active_ratio: detected fraction of GT candidates
    """

    gt = gt_image.detach()

    # Signed rendering residual
    error = image - gt

    # Exclude the outermost pixels
    center_gt = gt[:, 1:-1, 1:-1]
    center_error = error[:, 1:-1, 1:-1]

    # Horizontal, vertical and two diagonal directions
    directions = [
        (
            (slice(1, -1), slice(None, -2)),
            (slice(1, -1), slice(2, None)),
        ),
        (
            (slice(None, -2), slice(1, -1)),
            (slice(2, None), slice(1, -1)),
        ),
        (
            (slice(None, -2), slice(None, -2)),
            (slice(2, None), slice(2, None)),
        ),
        (
            (slice(None, -2), slice(2, None)),
            (slice(2, None), slice(None, -2)),
        ),
    ]

    loss_sum = image.new_zeros(())
    candidate_count = image.new_zeros(())
    active_count = image.new_zeros(())

    for left, right in directions:

        left_gt = gt[:, left[0], left[1]]
        right_gt = gt[:, right[0], right[1]]

        left_error = error[:, left[0], left[1]]
        right_error = error[:, right[0], right[1]]

        # Detection and weighting are detached
        # from the optimization graph.
        with torch.no_grad():

            bright = (
                (center_gt - left_gt > threshold)
                & (center_gt - right_gt > threshold)
            )

            dark = (
                (left_gt - center_gt > threshold)
                & (right_gt - center_gt > threshold)
            )

            candidate = bright | dark

            # Bright center: (-, +, +)
            bright_score = torch.minimum(
                -center_error,
                torch.minimum(left_error, right_error)
            ).clamp_min(0.0)

            # Dark center: (+, -, -)
            dark_score = torch.minimum(
                center_error,
                torch.minimum(-left_error, -right_error)
            ).clamp_min(0.0)

            score = (
                bright.float() * bright_score
                + dark.float() * dark_score
            )

            weight = score / (score + scale)

            candidate_count = (
                candidate_count
                + candidate.sum(dtype=torch.float32)
            )

            active_count = (
                active_count
                + (score > 0).sum(dtype=torch.float32)
            )

        # Gradients reach all three pixels
        local_error = (
            center_error.abs()
            + left_error.abs()
            + right_error.abs()
        ) / 3.0

        loss_sum = loss_sum + (
            weight * local_error
        ).sum()

    denominator = candidate_count.clamp_min(1.0)

    loss = loss_sum / denominator

    active_ratio = active_count / denominator

    return loss, active_ratio