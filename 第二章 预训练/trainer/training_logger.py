"""Experiment logging for the MiniMind 8-3 training scripts."""

import os
from pathlib import Path


def add_logging_args(parser):
    trackers = parser.add_mutually_exclusive_group()
    trackers.add_argument("--use_wandb", action="store_true")
    trackers.add_argument("--use_swanlab", action="store_true")


def init_training_logger(args, run_name, *, is_main_process):
    if not is_main_process:
        return None

    if args.use_wandb:
        import wandb

        return wandb.init(project=args.wandb_project, name=run_name)

    if not args.use_swanlab:
        return None

    import swanlab

    mode = os.environ.get("SWANLAB_MODE", "online")
    if mode == "online":
        api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "SwanLab 在线日志需要设置环境变量 SWANLAB_API_KEY；"
                "如需离线记录，请设置 SWANLAB_MODE=offline。"
            )
        swanlab.login(api_key=api_key, save=False)

    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "max_seq_len": args.max_seq_len,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers,
        "use_moe": args.use_moe,
        "learning_rate": args.learning_rate,
    }
    if hasattr(args, "learning_rate_muon"):
        config["learning_rate_muon"] = args.learning_rate_muon

    return swanlab.init(
        project=os.environ.get("SWANLAB_PROJ_NAME", "minimind-8-3"),
        experiment_name=os.environ.get("SWANLAB_EXP_NAME", run_name),
        config=config,
        logdir=str(Path(args.out_dir) / "swanlog"),
        mode=mode,
        public=False,
        on_online_error="raise",
        settings=swanlab.Settings(
            interactive=False,
            terminal={"proxy_type": "none"},
            probe={
                "hardware": False,
                "runtime": False,
                "requirements": False,
                "git": False,
                "swanlab": False,
                "monitor": False,
            },
        ),
    )
