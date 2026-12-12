import yaml

from open_badger.launch import sim_job
from open_badger.launch.sagemaker import SIM_ENTRYPOINT_SCRIPT, build_sim_job_request, job_s3_uris, sim_input_files

JOB = "sim-test"
EVAL = {
    "tasks": {"OpenDrawer": {"dataset": "datasets/x/OpenDrawer/lerobot_old", "horizon": 750}},
    "scenes": {"manifest": "outputs/sim/scenes.json"},
    "rollout": {"workers": 4},
    "policies": {"pretrain_all": {"checkpoint": None}, "sl": {"checkpoint": "s3://b/ob/jobs/g/checkpoints/sl/checkpoint-500"}},
    "output_dir": "outputs/sim",
    "training_config": "configs/training/vla/groot.yaml",
}


def launch_config(**sim):
    return {
        "region": "us-east-1", "role_arn": "arn:aws:iam::123456789012:role/Role",
        "image_uri": "123456789012.dkr.ecr.us-east-1.amazonaws.com/open-badger:sim", "instance_type": "ml.g6e.2xlarge",
        "s3": {"bucket": "b", "prefix": "ob", "dataset_uri": "s3://b/ob/groot/datasets/"},
        "sim": {"config": "configs/evaluation/sim.yaml", **sim}, "wandb": {"enabled": False},
    }


def repository(tmp_path):
    (tmp_path / "configs/evaluation").mkdir(parents=True)
    (tmp_path / "configs/evaluation/sim.yaml").write_text(yaml.safe_dump(EVAL))
    return tmp_path


def channels(request):
    return {c["ChannelName"]: c["DataSource"]["S3DataSource"]["S3Uri"] for c in request["InputDataConfig"]}


def test_eval_request_mounts_the_manifest_and_one_channel_per_trained_policy(tmp_path):
    root = repository(tmp_path)
    request = build_sim_job_request(launch_config(mode="eval"), job_name=JOB, root=root, extra_args=["--limit", "1"])

    spec = request["AlgorithmSpecification"]
    assert spec["ContainerEntrypoint"] == ["bash", "-c", SIM_ENTRYPOINT_SCRIPT, "sim"]
    assert spec["ContainerArguments"] == ["--config", "configs/evaluation/sim.yaml", "--mode", "eval",
                                          "--policies", "pretrain_all", "sl", "--limit", "1"]
    assert channels(request) == {
        "dataset": "s3://b/ob/groot/datasets/", "code": job_s3_uris(launch_config(), JOB)["code"],
        "inputs": job_s3_uris(launch_config(), JOB)["inputs"] + "/", "sl": "s3://b/ob/jobs/g/checkpoints/sl/checkpoint-500/",
    }
    assert sim_input_files(launch_config(mode="eval"), root) == {"scenes.json": root / "outputs/sim/scenes.json"}


def test_gate_request_has_no_policies_or_manifest(tmp_path):
    root = repository(tmp_path)
    request = build_sim_job_request(launch_config(mode="gate"), job_name=JOB, root=root)

    assert request["AlgorithmSpecification"]["ContainerArguments"] == ["--config", "configs/evaluation/sim.yaml", "--mode", "gate"]
    assert set(channels(request)) == {"dataset", "code"}
    assert sim_input_files(launch_config(mode="gate"), root) == {}


def test_policies_can_be_chosen_in_the_launch_config(tmp_path):
    request = build_sim_job_request(launch_config(mode="eval", policies=["sl"]), job_name=JOB, root=repository(tmp_path))
    assert request["AlgorithmSpecification"]["ContainerArguments"][-2:] == ["--policies", "sl"]


def test_resolved_config_points_at_the_job_inputs(tmp_path):
    resolved = sim_job.resolve_config(EVAL, tmp_path / "ds", tmp_path / "in", tmp_path / "out")

    assert resolved["tasks"]["OpenDrawer"]["dataset"] == str(tmp_path / "ds/OpenDrawer")
    assert resolved["scenes"]["manifest"] == str(tmp_path / "in/scenes.json")
    assert resolved["output_dir"] == str(tmp_path / "out")
    assert EVAL["output_dir"] == "outputs/sim"


def test_workers_split_the_scenes_of_one_policy(tmp_path):
    commands = sim_job.worker_commands("sl", tmp_path / "ckpt", tmp_path / "c.yaml", 3, limit=2)

    assert len(commands) == 3
    assert commands[1][-4:] == ["--shard", "1", "--limit", "2"]
    assert commands[0][commands[0].index("--shards") + 1] == "3"
    assert commands[0][commands[0].index("--checkpoint") + 1] == str(tmp_path / "ckpt")


def test_trained_policy_checkpoint_comes_from_its_channel(tmp_path):
    (tmp_path / "sl").mkdir()
    (tmp_path / "sl/config.json").write_text("{}")
    assert sim_job.policy_checkpoint("sl", EVAL["policies"]["sl"], tmp_path, tmp_path / "t.yaml") == tmp_path / "sl"
