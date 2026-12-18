"""kernel_opt_v1 without a GPU: building an instance, the bench's source check, the env_bridge manifest."""
import json
import os
import subprocess
import tempfile
import sys
from pathlib import Path

from kernelopt import task as kernel_task

TOOLS = kernel_task.TOOLS_DIR


def fake_env(root):
    """A directory shaped like the kernel environment (python, CUTLASS headers) and a CUDA toolkit with nvcc."""
    env_dir, cuda = root / "kernel_env", root / "cuda"
    python = env_dir / "sol" / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (env_dir / "cutlass" / "include").mkdir(parents=True)
    (cuda / "bin").mkdir(parents=True)
    (cuda / "bin" / "nvcc").write_text("")
    return env_dir, cuda


def build_instance(tmp_path):
    env_dir, cuda = fake_env(root=tmp_path)
    model = tmp_path / "model.py"
    model.write_text("import torch\n\nclass Model(torch.nn.Module):\n    def forward(self, x):\n        return x\n")
    return kernel_task.build(bank=tmp_path / "bank", instance_id="toy", title="Toy", model_file=model,
                             model_class="Model", batch=2, input_shape=[4], output_shape=[4], dtype="bfloat16",
                             env_dir=env_dir, cuda_dir=cuda, grade_gpu="1", command_timeout=600)


def test_build_writes_an_instance(tmp_path):
    inst = build_instance(tmp_path=tmp_path)
    meta = json.loads((inst / "instance.json").read_text())
    assert meta["version"] == kernel_task.VERSION
    assert meta["rules"]["grade_gpu"] == "1"
    cfg = json.loads((inst / "task" / "task.json").read_text())
    assert cfg["batch"] == 2 and cfg["input_shape"] == [4] and cfg["output_shape"] == [4]
    assert (inst / "workspace" / "solution.py").read_text() == kernel_task.SOLUTION_START
    assert (inst / "workspace" / "model_ref.py").read_text() == (inst / "task" / "model_ref.py").read_text()
    task_md = (inst / "TASK.md").read_text()
    assert "bfloat16" in task_md and "(2, 4)" in task_md
    manifest = json.loads((tmp_path / "bank" / "manifest.json").read_text())
    assert [e["instance_id"] for e in manifest] == ["toy"]


def test_bench_rejects_forbidden_constructs_before_touching_the_gpu(tmp_path):
    inst = build_instance(tmp_path=tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "solution.py").write_text("import torch\nf = torch.compile(lambda x: x)\n")
    out = tmp_path / "result.json"
    p = subprocess.run([sys.executable, str(TOOLS / "bench.py"), "--workspace", str(ws), "--task-dir",
                        str(inst / "task"), "--json", str(out)], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert p.returncode == 0
    result = json.loads(out.read_text())
    assert result["pass"] is False and result["speedup"] == 0.0
    assert "solution.py: contains 'torch.compile'" in result["error"]


def test_bench_wrapper_is_executable():
    assert os.access(TOOLS / "bench", os.X_OK)


def test_env_bridge_manifest_offers_bench_as_the_test_command():
    from syncode_scenarios.env_bridge.scenario import env_manifest

    values, triggers, capabilities = env_manifest(instance_version=kernel_task.VERSION)
    assert values["test_cmd"] == "bench" and values["kind"] == "coding"
    pattern = dict(triggers)["test"]
    assert pattern.search("cd /workspace/repo && bench --profile")
    assert not pattern.search("python benchmark.py")
    assert capabilities == frozenset()


def test_built_and_shipped_command_timeouts_fit_the_env_bridge_knobs():
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs

    limit = EnvBridgeKnobs.model_fields["command_timeout"].metadata
    upper = min(m.le for m in limit if getattr(m, "le", None) is not None)
    built = json.loads((build_instance(tmp_path=Path(tempfile.mkdtemp())) / "instance.json").read_text())
    shipped = json.loads((Path(kernel_task.__file__).parents[1] / "banks" / "kernel_pack_v1" / "kbgpt2_bf16" / "instance.json")
                         .read_text())
    assert built["command_timeout"] <= upper and shipped["command_timeout"] <= upper


def test_packed_banks_list_problems_with_files_solutions_and_task_text():
    banks = Path(kernel_task.__file__).parents[1] / "banks"
    for task_json in banks.glob("*/*/task/task.json"):
        cfg = json.loads(task_json.read_text())
        if "problems" not in cfg:
            continue
        inst = task_json.parents[1]
        task_md = (inst / "TASK.md").read_text()
        for p in cfg["problems"]:
            assert (inst / "task" / p["file"]).is_file()
            assert (inst / "workspace" / "solutions" / f"{p['name']}.py").is_file()
            assert f"`{p['name']}`" in task_md
        assert cfg["precision"] in ("float32", "bfloat16") and cfg["atol"] > 0 and cfg["fail_speedup"] > 0


def test_env_and_cuda_dirs_can_be_moved_by_environment(monkeypatch):
    rules = {"env_dir": "/a/env", "cuda_dir": "/a/cuda", "python": "/a/env/sol/.venv/bin/python",
             "cutlass_dir": "/a/env/cutlass", "extra_env": {"PYTHONPATH": "/a/env/hf_site2", "X": "/a/envy"},
             "extra_read_only": ["/a/env/hf_home"]}
    monkeypatch.setenv("KERNEL_ENV_DIR", "/b/kenv")
    monkeypatch.setenv("KERNEL_CUDA_DIR", "/b/cuda")
    r = kernel_task.resolved(rules=rules)
    assert r["python"] == "/b/kenv/sol/.venv/bin/python" and r["cutlass_dir"] == "/b/kenv/cutlass"
    assert r["cuda_dir"] == "/b/cuda" and r["extra_env"]["PYTHONPATH"] == "/b/kenv/hf_site2"
    assert r["extra_env"]["X"] == "/a/envy" and r["extra_read_only"] == ["/b/kenv/hf_home"]


def test_sandbox_gets_only_its_own_gpu(tmp_path, monkeypatch):
    """The sandbox sees its GPU as device 0 and holds no other GPU's device node; bench locks the physical GPU."""
    instance = build_instance(tmp_path=tmp_path)
    rules = json.loads((instance / "instance.json").read_text())["rules"]
    monkeypatch.setenv("KERNEL_LOCK_DIR", str(tmp_path / "locks"))
    layout = kernel_task.sandbox_layout(instance_dir=instance, rules=rules, gpu="2")
    assert layout.env["CUDA_VISIBLE_DEVICES"] == "0" and layout.env["KERNEL_GPU"] == "2"
    numbered = {d for d in layout.devices if d.startswith("/dev/nvidia") and d[len("/dev/nvidia"):].isdigit()}
    assert numbered <= {"/dev/nvidia2"}
