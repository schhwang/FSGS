import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


SIGMA = 1.0
STRENGTH = 0.5
DEPTH_THRESHOLD = 0.03
MIN_ALPHA = 0.8
DETAIL_EPS = 1.0 / 255.0


def high_pass(image):

    blurred = gaussian_filter(
        image,
        sigma=SIGMA,
        mode="reflect",
        truncate=2.0
    )

    return image - blurred


def grayscale(rgb):

    weights = np.array(
        [0.299, 0.587, 0.114],
        dtype=np.float32
    )

    return np.tensordot(weights, rgb, axes=(0, 0))


def normalized_depth(pkg):

    alpha = (
        pkg["alpha"][0]
        .detach().cpu().numpy()
    )

    depth = (
        pkg["depth"][0]
        .detach().cpu().numpy()
    )

    depth = depth / np.maximum(alpha, 1e-6)

    return depth, alpha


def camera_parameters(view):

    w = view.image_width
    h = view.image_height

    fx = w / (2 * np.tan(view.FoVx / 2))
    fy = h / (2 * np.tan(view.FoVy / 2))

    K = np.array([
        [fx, 0, (w - 1) / 2],
        [0, fy, (h - 1) / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    world_to_camera = (
        view.world_view_transform
        .detach().cpu().numpy().T
    )

    return K, world_to_camera


def prepare_source(view, pkg):

    depth, alpha = normalized_depth(pkg)

    rgb = (
        view.original_image[:3]
        .detach().cpu().numpy()
    )

    detail = high_pass(grayscale(rgb))

    K, T = camera_parameters(view)

    return K, T, depth, alpha, detail


def recover_detail(view, pkg, sources):

    assert len(sources) == 3

    depth, alpha = normalized_depth(pkg)

    rgb = (
        pkg["render"]
        .detach().cpu().numpy()
        .clip(0, 1)
    )

    render_detail = high_pass(grayscale(rgb))

    K, T = camera_parameters(view)

    # 1. Target pixel coordinates

    y, x = np.indices(depth.shape)

    pixels = np.stack([
        x, y, np.ones_like(x)
    ]).reshape(3, -1)

    # 2. Target pixels -> camera coordinates

    xyz = (
        np.linalg.inv(K) @ pixels
    ) * depth.ravel()

    # 3. Camera coordinates -> world coordinates

    world = np.linalg.inv(T) @ np.vstack([
        xyz,
        np.ones(x.size)
    ])

    warped_details = []

    for Ks, Ts, ds, source_alpha, detail in sources:

        # 4. World coordinates -> source pixels

        q = Ks @ (Ts[:3] @ world)

        z = q[2].reshape(depth.shape)

        u, v = (
            q[:2] / np.maximum(q[2], 1e-6)
        ).reshape(2, *depth.shape)

        def sample(image):

            return map_coordinates(
                image,
                [v, u],
                order=1,
                mode="constant",
                cval=0
            )

        # 5. Visibility and depth consistency

        valid = (
            (alpha >= MIN_ALPHA)
            & (depth > 0)
            & (z > 0)
            & (sample(source_alpha) >= MIN_ALPHA)
        )

        valid &= (
            np.abs(sample(ds) - z)
            <= DEPTH_THRESHOLD * z
        )

        warped_details.append(
            np.where(valid, sample(detail), 0)
        )

    # 6. Multi-view agreement

    source_detail = np.median(
        np.stack(warped_details),
        axis=0
    )

    # 7. Missing-detail selection

    same_sign = (
        source_detail * render_detail >= 0
    )

    insufficient = (
        np.abs(source_detail)
        > np.abs(render_detail) + DETAIL_EPS
    )

    mask = same_sign & insufficient

    # 8. Residual correction

    delta = np.where(
        mask,
        STRENGTH * (source_detail - render_detail),
        0
    )

    corrected = np.clip(
        rgb + delta[None],
        0, 1
    ).astype(np.float32)

    stats = {
        "corrected_ratio": float(mask.mean()),
        "mean_abs_correction": float(
            np.abs(delta).mean()
        ),
        "max_abs_correction": float(
            np.abs(delta).max()
        )
    }

    return corrected, mask, stats