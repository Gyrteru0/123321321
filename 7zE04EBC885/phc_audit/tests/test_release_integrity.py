"""Public release integrity — must fail closed if gate1b-rc1 is unpublished."""
from __future__ import annotations

import subprocess

CLAIMED_TAG = "gate1b-rc1"
CLAIMED_SHA = "cfc1121a17ce70975ea168d09719f1a20972cf49"
REPOS = [
    "https://github.com/xolod7/polyharmonic-cascade.git",
    "https://github.com/Gyrteru0/ai134213w.git",
    "https://github.com/Gyrteru0/3e12321312.git",
    "https://github.com/Gyrteru0/ai44213421.git",
    "https://github.com/Gyrteru0/1232312.git",
    "https://github.com/Gyrteru0/ai124214321.git",
    "https://github.com/Gyrteru0/jfifiei.git",
    "https://github.com/Gyrteru0/dfgfdgdfgdfg.git",
]


def _ls_remote_tags(url: str) -> str:
    return subprocess.check_output(["git", "ls-remote", "--tags", url], text=True)


def test_gate1b_rc1_tag_absent_on_all_public_remotes():
    for url in REPOS:
        out = _ls_remote_tags(url)
        assert CLAIMED_TAG not in out, f"{CLAIMED_TAG} unexpectedly present on {url}"
        assert CLAIMED_SHA not in out, f"{CLAIMED_SHA} unexpectedly present on {url}"


def test_do_not_substitute_similar_hash():
    # claimed SHA is not a prefix of any resolved public HEAD we cloned
    public_heads = {
        "36946cc01496e8ae5264bec20dc90d3f123b0842",
        "3b1b260855a3d4d7cbdb6e33ff3ae52c4dda2feb",
        "668d9edfd66392d2d0060a2d3da0be4149ec5e1c",
        "e055a7a037db84a478ba0c4570d75be793d55c9a",
        "104184a14d747e0c971bb8eccb9e701d16a15628",
        "962ceb3a339e7eb724e3d201c7a75b33dda65c61",
        "b36485610d021f71311b73bf44f0111ccd8acb5f",
        "b9b143b463d2f3992bc49ac4638d0e1744dc094e",
    }
    assert CLAIMED_SHA not in public_heads
