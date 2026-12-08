from apertus_amd.runtime import inherited_environment


def test_only_inherited_cache_dirs_on_absent_mounts_are_dropped(tmp_path):
    (tmp_path / "ritom").mkdir()  # A visible top-level directory is not a mount.
    (tmp_path / "dev/shm").mkdir(parents=True)
    (tmp_path / "scratch disk").mkdir()
    (tmp_path / "image/cache").mkdir(parents=True)
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "1 0 0:1 / / rw - overlay overlay rw\n"
        "2 1 0:2 / /dev/shm rw - tmpfs tmpfs rw\n"
        r"3 1 0:3 / /scratch\040disk rw - tmpfs tmpfs rw" "\n"
    )
    environ = {
        "TORCH_HOME": "/ritom/scratch/cscs/user/cache/torch",
        "HF_HOME": "/absent/cache/hf",
        "HF_HUB_CACHE": "/scratch disk/new/hub",
        "HF_ASSETS_CACHE": "/image/cache",
        "HF_DATASETS_CACHE": "relative-cache",
        "CUDA_CACHE_PATH": "/dev/shm/user/cuda_cache",
        "BASH_ENV": "/absent/image/env.sh",
        "PATH": "/ritom/bin:/usr/bin",
        "LD_LIBRARY_PATH": "/ritom/lib:/usr/lib",
        "LD_PRELOAD": "/absent/lib/libfoo.so",
        "HOME": "/users/user",
        "TMPDIR": "/absent/tmp",
        "XDG_CACHE_HOME": "/absent/xdg",
        "FI_PROVIDER_PATH": "/absent/lib/fi",
        "NCCL_DEBUG": "INFO",
    }
    kept, dropped = inherited_environment(environ, root=tmp_path, mountinfo=mountinfo)
    assert dropped == ["HF_HOME", "TORCH_HOME"]
    assert kept == {k: v for k, v in environ.items() if k not in dropped}


def test_explicit_cache_setting_is_not_filtered(tmp_path):
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("1 0 0:1 / / rw - overlay overlay rw\n")
    environ = {"TORCH_HOME": "/explicit/path", "HF_HOME": "/absent/hf"}
    assert inherited_environment(
        environ, root=tmp_path, mountinfo=mountinfo, explicit={"TORCH_HOME"}
    ) == ({"TORCH_HOME": "/explicit/path"}, ["HF_HOME"])


def test_no_mount_view_leaves_environment_alone(tmp_path):
    environ = {"HF_HOME": "/absent/hf"}
    assert inherited_environment(
        environ, root=tmp_path, mountinfo=tmp_path / "missing"
    ) == (environ, [])


def test_mount_boundary_and_existing_non_directory(tmp_path):
    (tmp_path / "mnt/cache").mkdir(parents=True)
    (tmp_path / "mnt/cache/file").touch()
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text("1 0 0:1 / / rw - overlay overlay rw\n2 1 0:2 / /mnt/cache rw - tmpfs tmpfs rw\n")
    environ = {
        "HF_HOME": "/mnt/cache2/hf",
        "HF_HUB_CACHE": "/mnt/cache/file/hub",
        "TORCH_HOME": "/mnt/cache/new/torch",
    }
    assert inherited_environment(environ, root=tmp_path, mountinfo=mountinfo) == (
        {"TORCH_HOME": "/mnt/cache/new/torch"}, ["HF_HOME", "HF_HUB_CACHE"]
    )
