# Third-party assets

This is a local research repository, not the paper authors' official release.

`assets/manifest.json` records copied files, original absolute source paths, commits,
and SHA-256 hashes. Runtime meshes/XML are local snapshots, not symlinks.

- UR description and collision meshes come from Universal_Robots_ROS2_Description
  through CanonDex. The supplied license is retained at
  `assets/sources/Universal_Robots_LICENSE`.
- Boya V3.2 hand XML and STL meshes come from the local ros2_botyard workspace.
  Its `dexhand_description/package.xml` currently says `TODO: License declaration`.
  This repository does not grant a new license over these vendor assets.
- The combined URDF and mounting/home references come from local CanonDex assets;
  their exact files and provenance are included in the manifest.
- Paper PDF and full DexYCB/YCB/GraspXL datasets are not redistributed here.

No upstream robot model is represented as physically calibrated for the real hand.
