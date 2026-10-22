# Third-party assets

This is a local research repository, not the paper authors' official release.

`assets/manifest.json` records copied files, original absolute source paths, commits,
and SHA-256 hashes. Runtime meshes/XML are local snapshots, not symlinks.

- UR description, original DAE visuals, derived material-separated OBJ visuals, and collision meshes come from Universal_Robots_ROS2_Description
  through CanonDex. The supplied license is retained at
  `assets/sources/Universal_Robots_LICENSE`.
- Boya V3.2 hand XML and STL meshes come from the local ros2_botyard workspace.
  Its `dexhand_description/package.xml` currently says `TODO: License declaration`.
  This repository does not grant a new license over these vendor assets.
- The combined URDF and mounting/home references come from local CanonDex assets;
  their exact files and provenance are included in the manifest.
- Paper PDF and full DexYCB/YCB/GraspXL datasets are not redistributed here.

No upstream robot model is represented as physically calibrated for the real hand.

- The authors' public interactive simulation replay is an optional download, excluded
  from Git. Its URL and audited hashes remain in `references/paper/environment_audit.json`;
  see `docs/paper_environment.md` for download instructions. It is a visual reference,
  not a released training environment.

## External object and posture datasets

Dataset payloads remain outside Git under the user-authorized shared dataset directory.
`references/datasets/` contains source URLs, download/selection metadata and hashes only.

- [YCB](https://ycb-benchmarks.s3.amazonaws.com/index.html): official Google 16k models;
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution when using the meshes.
- [GraspXL object dataset](https://huggingface.co/datasets/ethHuiZhang/GraspXL):
  CC BY-NC 4.0 as declared in the upstream dataset card. Source asset notices still apply.
  The downloaded archive is checked against its upstream SHA-256; a fixed subset is independently selected,
  not represented as the blind-grasp paper authors' unpublished exact evaluation list.
- [DexYCB](https://dex-ycb.github.io/): CC BY-NC 4.0. Official download sources are recorded;
  a mirrored subject 07–10 annotation subset is available locally; full 01–06 labels remain missing.
  The retargeting tool reads real right-hand 3D labels
  following the [official toolkit](https://github.com/NVlabs/dex-ycb-toolkit) skeleton convention;
  it does not redistribute the toolkit, MANO models or dataset labels.

## Optional offline retargeting software

- [dex-retargeting](https://github.com/dexsuite/dex-retargeting), version 0.5.0,
  MIT License, copyright (c) 2023 Yuzhe Qin. Used as an installed optional dependency;
  upstream source/license are retained in the ignored local checkout. The adapter
  and source hashes are documented in `docs/retargeting_validation_2026-10-22.md`.
