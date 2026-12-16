#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import copy
import matplotlib.pyplot as plt
import torch
from scene import Scene
import os
from tqdm import tqdm
import numpy as np
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import cv2
import time
from tqdm import tqdm

from utils.graphics_utils import getWorld2View2
from utils.pose_utils import generate_ellipse_path, generate_spiral_path
from utils.general_utils import vis_depth

import json

from utils.detail_recovery import (
    prepare_source,
    recover_detail
)


def render_set(
    model_path,
    name,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
    args,
    sources=None
):

    render_path = os.path.join(
        model_path, name,
        f"ours_{iteration}", "renders"
    )

    gts_path = os.path.join(
        model_path, name,
        f"ours_{iteration}", "gt"
    )

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    stats_all = {}

    if sources is not None:

        mdr_root = os.path.join(
            model_path, name,
            f"mdr_{iteration}"
        )

        mdr_render = os.path.join(
            mdr_root, "renders"
        )

        mdr_gt = os.path.join(
            mdr_root, "gt"
        )

        mdr_masks = os.path.join(
            mdr_root, "masks"
        )

        for folder in (mdr_render, mdr_gt, mdr_masks):
            makedirs(folder, exist_ok=True)

    for view in tqdm(views, desc="Rendering progress"):

        rendering = render(
            view, gaussians, pipeline, background
        )

        filename = view.image_name + ".png"

        # Original NeighborFix rendering

        torchvision.utils.save_image(
            rendering["render"],
            os.path.join(render_path, filename)
        )

        # MDR uses only rendered data and train sources

        if sources is not None:

            corrected, mask, stats = recover_detail(
                view,
                rendering,
                sources
            )

            assert np.isfinite(corrected).all()

            torchvision.utils.save_image(
                torch.from_numpy(corrected),
                os.path.join(mdr_render, filename)
            )

            cv2.imwrite(
                os.path.join(mdr_masks, filename),
                mask.astype(np.uint8) * 255
            )

            stats_all[view.image_name] = stats

            print(
                f"[MDR] {view.image_name} "
                f"corrected: "
                f"{stats['corrected_ratio'] * 100:.2f}%"
            )

        # Save GT for evaluation only

        gt = view.original_image[:3, :, :]

        torchvision.utils.save_image(
            gt,
            os.path.join(gts_path, filename)
        )

        if sources is not None:

            torchvision.utils.save_image(
                gt,
                os.path.join(mdr_gt, filename)
            )

        if args.render_depth:

            raw_depth = (
                rendering["depth"][0]
                .detach().cpu().numpy()
            )

            np.save(
                os.path.join(
                    render_path,
                    view.image_name + "_depth.npy"
                ),
                raw_depth
            )

            cv2.imwrite(
                os.path.join(
                    render_path,
                    view.image_name + "_depth.png"
                ),
                vis_depth(raw_depth)
            )

    if sources is not None:

        with open(
            os.path.join(mdr_root, "mdr_stats.json"),
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(stats_all, f, indent=2)


def render_video(source_path, model_path, iteration, views, gaussians, pipeline, background, fps=30):
    render_path = os.path.join(model_path, 'video', "ours_{}".format(iteration))
    makedirs(render_path, exist_ok=True)
    view = copy.deepcopy(views[0])

    if source_path.find('llff') != -1:
        render_poses = generate_spiral_path(np.load(source_path + '/poses_bounds.npy'))
    elif source_path.find('360') != -1:
        render_poses = generate_ellipse_path(views)

    size = (view.original_image.shape[2], view.original_image.shape[1])
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    final_video = cv2.VideoWriter(os.path.join(render_path, 'final_video.mp4'), fourcc, fps, size)
    # final_video = cv2.VideoWriter(os.path.join('/ssd1/zehao/gs_release/video/', str(iteration), model_path.split('/')[-1] + '.mp4'), fourcc, fps, size)

    for idx, pose in enumerate(tqdm(render_poses, desc="Rendering progress")):
        view.world_view_transform = torch.tensor(getWorld2View2(pose[:3, :3].T, pose[:3, 3], view.trans, view.scale)).transpose(0, 1).cuda()
        view.full_proj_transform = (view.world_view_transform.unsqueeze(0).bmm(view.projection_matrix.unsqueeze(0))).squeeze(0)
        view.camera_center = view.world_view_transform.inverse()[3, :3]
        rendering = render(view, gaussians, pipeline, background)

        img = torch.clamp(rendering["render"], min=0., max=1.)
        torchvision.utils.save_image(img, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        video_img = (img.permute(1, 2, 0).detach().cpu().numpy() * 255.).astype(np.uint8)[..., ::-1]
        final_video.write(video_img)

    final_video.release()



def render_sets(dataset : ModelParams, pipeline : PipelineParams, args):

    with torch.no_grad():
        gaussians = GaussianModel(args)
        scene = Scene(args, gaussians, load_iteration=args.iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if args.video:
            render_video(dataset.source_path, dataset.model_path, scene.loaded_iter, scene.getTestCameras(),
                         gaussians, pipeline, background, args.fps)

        if not args.skip_train:
            render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, args)
        if not args.skip_test:

            sources = None

            if args.mdr:

                train_views = scene.getTrainCameras()

                assert len(train_views) == 3

                print(
                    "MDR source images:",
                    [v.image_name for v in train_views]
                )

                sources = []

                for v in train_views:

                    pkg = render(
                        v,
                        gaussians,
                        pipeline,
                        background
                    )

                    sources.append(
                        prepare_source(v, pkg)
                    )

                print("MDR source preparation completed")

            render_set(
                dataset.model_path,
                "test",
                scene.loaded_iter,
                scene.getTestCameras(),
                gaussians,
                pipeline,
                background,
                args,
                sources=sources
            )


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--fps", default=30, type=int)
    parser.add_argument("--render_depth", action="store_true")
    parser.add_argument("--mdr", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), pipeline.extract(args), args)
