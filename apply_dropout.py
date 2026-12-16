from pathlib import Path

files = {}


def edit(name, old, new):

    p = Path(name)

    s = files.get(
        p,
        p.read_text(encoding="utf-8")
    )

    if s.count(old) != 1:
        raise RuntimeError((name, old))

    files[p] = s.replace(old, new, 1)


# ==================================================
# 1. arguments/__init__.py
# ==================================================

edit(
    "arguments/__init__.py",

    # 수정 전
    "        self.n_views = 0",

    # 수정 후
    '''        self.n_views = 0
        self.gd_mode = "off"'''
)


# ==================================================
# 2. scene/gaussian_model.py
# ==================================================

g = "scene/gaussian_model.py"

# Gaussian 삭제 시 생성 시점 정보도 동일하게 삭제

edit(
    g,

    # 수정 전
    "    def _prune_optimizer(self, mask):",

    # 수정 후
    '''    def _prune_optimizer(self, mask):
        if hasattr(self, "gd_birth"):
            self.gd_birth = self.gd_birth[mask]'''
)


# Gaussian 추가 시 생성 시점 기록

edit(
    g,

    # 수정 전
    "        optimizable_tensors = self.cat_tensors_to_optimizer(d)",

    # 수정 후
    '''        if hasattr(self, "gd_birth"):
            born = self.gd_birth.new_full(
                (new_xyz.shape[0], 1),
                self.gd_step
            )

            self.gd_birth = torch.cat(
                (self.gd_birth, born),
                dim=0
            )

        optimizable_tensors = self.cat_tensors_to_optimizer(d)'''
)


# ==================================================
# 3. gaussian_renderer/__init__.py
# ==================================================

r = "gaussian_renderer/__init__.py"


edit(
    r,

    # 수정 전
    "override_color = None, white_bg = False):",

    # 수정 후
    "override_color = None, white_bg = False, gd_train=False):"
)


edit(
    r,

    # 수정 전
    "    opacity = pc.get_opacity",

    # 수정 후
    '''    opacity = pc.get_opacity

    factor = (
        pc.gd_mask
        if gd_train
        else getattr(pc, "gd_keep", None)
    )

    if factor is not None:

        assert factor.shape == opacity.shape

        opacity = opacity * factor'''
)


# Dropout된 Gaussian은 densification 통계에서 제외

edit(
    r,

    # 수정 전
    '"visibility_filter" : radii > 0,',

    # 수정 후
    '''"visibility_filter": (
                (radii > 0) & factor[:, 0].bool()
                if gd_train else radii > 0
            ),'''
)


# ==================================================
# 4. train.py
# ==================================================

t = "train.py"


# Dropout 및 로그 초기화

edit(
    t,

    # 수정 전
    "    gaussians.training_setup(opt)",

    # 수정 후
    '''    gaussians.training_setup(opt)

    import csv
    import time
    from pathlib import Path

    mode = args.gd_mode

    assert mode in ("off", "drop", "a", "ab")

    if checkpoint:
        raise ValueError(
            "Use fresh training for this experiment"
        )

    root = Path(args.model_path)

    rng = torch.Generator(
        device="cuda"
    ).manual_seed(2026)

    if mode == "ab":

        gaussians.gd_birth = torch.full_like(
            gaussians.get_opacity,
            -500,
            dtype=torch.int32
        )

    fp = (
        root / "training_iterations.csv"
    ).open("w", newline="")

    writer = csv.writer(fp)

    writer.writerow([
        "iter",
        "sec",
        "camera",
        "loss",
        "l1",
        "real_depth",
        "pseudo_depth",
        "count",
        "p_mean",
        "dropped",
        "young",
        "alloc_MiB",
        "peak_MiB",
        "reserved_peak_MiB"
    ])

    start = time.perf_counter()'''
)


# 실제 시점 Dropout
# B에서는 Gaussian의 생성 시점에 따라 확률 변경

edit(
    t,

    # 수정 전
    "        render_pkg = render(viewpoint_cam, gaussians, pipe, background)",

    # 수정 후
    '''        gaussians.gd_step = iteration

        n = gaussians.get_xyz.shape[0]

        depth_loss_pseudo = None

        p = None

        young = 0

        if mode != "off":

            p = torch.full(
                (n, 1),
                0.2,
                device="cuda"
            )

            if mode == "ab":

                assert gaussians.gd_birth.shape == p.shape

                age = (
                    iteration
                    - gaussians.gd_birth
                    - 1
                )

                p *= (
                    age.float() / 500
                ).clamp(0, 1)

                young = (age < 500).sum().item()

            gaussians.gd_keep = 1 - p

            gaussians.gd_mask = torch.rand(
                p.shape,
                device=p.device,
                generator=rng
            ) >= p

        render_pkg = render(
            viewpoint_cam,
            gaussians,
            pipe,
            background,
            gd_train=mode != "off"
        )'''
)


# 가상 시점
# drop에서만 확률적 Dropout 적용
# a, ab에서는 기대 불투명도 사용

edit(
    t,

    # 수정 전
    "render_pkg_pseudo = render(pseudo_cam, gaussians, pipe, background)",

    # 수정 후
    '''render_pkg_pseudo = render(
                pseudo_cam,
                gaussians,
                pipe,
                background,
                gd_train=mode == "drop"
            )'''
)


# 학습 로그 기록

edit(
    t,

    # 수정 전
    "        loss.backward()",

    # 수정 후
    '''        if not torch.isfinite(loss).item():
            raise FloatingPointError(iteration)

        loss.backward()

        writer.writerow([
            iteration,
            time.perf_counter() - start,
            viewpoint_cam.image_name,
            loss.item(),
            Ll1.item(),
            depth_loss.item(),

            "" if depth_loss_pseudo is None
            else depth_loss_pseudo.item(),

            n,

            0 if p is None
            else p.mean().item(),

            0 if p is None
            else (
                ~gaussians.gd_mask
            ).float().mean().item(),

            young,

            torch.cuda.memory_allocated() / 2**20,

            torch.cuda.max_memory_allocated() / 2**20,

            torch.cuda.max_memory_reserved() / 2**20
        ])

        if iteration % 50 == 0 or iteration == opt.iterations:
            fp.flush()'''
)


# 평가용 Gaussian별 불투명도 보정값 저장

edit(
    t,

    # 수정 전
    "                scene.save(iteration)",

    # 수정 후
    '''                scene.save(iteration)

                if mode != "off":

                    folder = (
                        root
                        / "point_cloud"
                        / f"iteration_{iteration}"
                    )

                    np.save(
                        folder / "gd_keep.npy",
                        gaussians.gd_keep.cpu().numpy()
                    )

                    if mode == "ab":

                        np.save(
                            folder / "gd_birth.npy",
                            gaussians.gd_birth.cpu().numpy()
                        )'''
)


edit(
    t,

    # 수정 전
    "def prepare_output_and_logger(args):",

    # 수정 후
    '''    fp.close()


def prepare_output_and_logger(args):'''
)


# ==================================================
# 5. render.py
# ==================================================

edit(
    "render.py",

    # 수정 전
    "        if args.video:",

    # 수정 후
    '''        if getattr(args, "gd_mode", "off") != "off":

            f = os.path.join(
                args.model_path,
                "point_cloud",
                f"iteration_{scene.loaded_iter}",
                "gd_keep.npy"
            )

            gaussians.gd_keep = torch.from_numpy(
                np.load(f)
            ).cuda()

            assert (
                gaussians.gd_keep.shape
                == gaussians.get_opacity.shape
            )

            print(
                "GD evaluation",
                args.gd_mode,
                gaussians.gd_keep.mean().item()
            )

        if args.video:'''
)


# ==================================================
# 6. 코드 검사 후 저장
# ==================================================

for path, src in files.items():

    compile(
        src,
        str(path),
        "exec"
    )


for path, src in files.items():

    path.write_text(
        src,
        encoding="utf-8"
    )

    print("OK", path)


print("Gaussian Dropout modification completed")