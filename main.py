import argparse
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
import sys
import traceback

from yacs.config import CfgNode as CN
from utils.util import set_gpu, set_seed


class TrainingLog:
    """Mirror training output to the terminal and a line-buffered log."""

    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, message):
        self.log.write(message)
        return self.terminal.write(message)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def print_args(cfg):
    print("************")
    print("** Config **")
    print("************")
    print(cfg)
    print("************")

def extend_cfg(cfg):
    cfg.DEVICE = CN()
    cfg.DEVICE.DEVICE_NAME = ''
    cfg.DEVICE.GPU_ID = ''
    cfg.SEED = -1

    cfg.DATASET = CN()
    cfg.DATASET.NAME = ''
    cfg.DATASET.ROOT = ''
    cfg.DATASET.GPT_PATH = ''
    cfg.DATASET.NUM_CLASSES   = -1
    cfg.DATASET.NUM_INIT_CLS  = -1
    cfg.DATASET.NUM_INC_CLS   = -1
    cfg.DATASET.NUM_BASE_SHOT = -1
    cfg.DATASET.NUM_INC_SHOT  = -1
    cfg.DATASET.BETA = -1.0
    # Session support examples are sampled once by DatasetManager. An empty
    # path auto-saves a dataset/seed-specific manifest; set an explicit path
    # to share it between variants. -1 derives the private manifest RNG seed
    # from SEED.
    cfg.DATASET.SUPPORT_MANIFEST_PATH = ''
    cfg.DATASET.SUPPORT_MANIFEST_SEED = -1
    cfg.DATASET.SUPPORT_MANIFEST_AUTO_SAVE = True
    
    cfg.DATALOADER = CN()
    cfg.DATALOADER.TRAIN = CN()
    cfg.DATALOADER.TRAIN.BATCH_SIZE_BASE = -1
    cfg.DATALOADER.TRAIN.BATCH_SIZE_INC = -1
    cfg.DATALOADER.TEST = CN()
    cfg.DATALOADER.TEST.BATCH_SIZE = -1
    cfg.DATALOADER.NUM_WORKERS = -1

    cfg.MODEL = CN()
    cfg.MODEL.BACKBONE = CN()
    cfg.MODEL.BACKBONE.NAME = ''

    cfg.TRAINER = CN()
    cfg.TRAINER.BiMC = CN()
    cfg.TRAINER.BiMC.PREC = ''

    cfg.TRAINER.BiMC.FREEZE_TEXT_ENCODER = True
    cfg.TRAINER.BiMC.FREEZE_VISUAL_BACKBONE = True

    cfg.TRAINER.BiMC.VISUAL_MOE = CN()
    cfg.TRAINER.BiMC.VISUAL_MOE.ENABLE = False
    cfg.TRAINER.BiMC.VISUAL_MOE.INSERT_BLOCKS = [-4, -3, -2, -1]
    cfg.TRAINER.BiMC.VISUAL_MOE.NUM_BASE_EXPERTS = 4
    cfg.TRAINER.BiMC.VISUAL_MOE.BASE_REDUCTION = 4
    cfg.TRAINER.BiMC.VISUAL_MOE.BASE_SCALE_INIT = 0.5
    cfg.TRAINER.BiMC.VISUAL_MOE.DESCRIPTOR_DIM = 64
    cfg.TRAINER.BiMC.VISUAL_MOE.DESCRIPTOR_EPS = 1.0e-4
    cfg.TRAINER.BiMC.VISUAL_MOE.DESCRIPTOR_BUFFER_SIZE = 500
    cfg.TRAINER.BiMC.VISUAL_MOE.DESCRIPTOR_RESIDUAL_RANK = 16
    cfg.TRAINER.BiMC.VISUAL_MOE.DESCRIPTOR_DENOISE_SCALE = 0.05
    cfg.TRAINER.BiMC.VISUAL_MOE.DESCRIPTOR_RESIDUAL_WEIGHT = 1.0e-3
    cfg.TRAINER.BiMC.VISUAL_MOE.INCREMENTAL_DROPOUT = 0.1
    cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_TEMPERATURE = 0.07
    cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_RETRIEVAL_TOP_K = 5
    cfg.TRAINER.BiMC.VISUAL_MOE.NOVEL_DEPLOYMENT_PRIOR_WEIGHT = -1.0
    cfg.TRAINER.BiMC.VISUAL_MOE.BILEVEL_CALIBRATION = True
    cfg.TRAINER.BiMC.VISUAL_MOE.BILEVEL_VISUAL_WEIGHT = 0.1
    cfg.TRAINER.BiMC.VISUAL_MOE.BILEVEL_TEXT_WEIGHT = 0.5
    cfg.TRAINER.BiMC.VISUAL_MOE.BILEVEL_SIMILARITY_SCALE = 16.0
    cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_MAX_ALPHA = 0.5
    cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_SUPPORT_SHOT = 5
    cfg.TRAINER.BiMC.VISUAL_MOE.SEMANTIC_CALIBRATION_QUERY_SHOT = 5
    cfg.TRAINER.BiMC.VISUAL_MOE.INCREMENTAL_GATE_BIAS_INIT = -4.0
    # Final-embedding feature-space acceptance and fixed-anchor protocol.
    cfg.TRAINER.BiMC.VISUAL_MOE.FEATURE_SPACE_MIN_COSINE = 0.98
    cfg.TRAINER.BiMC.VISUAL_MOE.FEATURE_SPACE_HARD_ADMISSION = False
    cfg.TRAINER.BiMC.VISUAL_MOE.FEATURE_SPACE_MAX_ACCURACY_DROP = 0.0
    cfg.TRAINER.BiMC.VISUAL_MOE.FEATURE_SPACE_ANCHORS_PER_CLASS = 2
    cfg.TRAINER.BiMC.VISUAL_MOE.FEATURE_SPACE_ANCHOR_BATCH_SIZE = 16

    cfg.TRAINER.BiMC.INCREMENTAL = CN()
    cfg.TRAINER.BiMC.INCREMENTAL.EPOCHS = 6
    cfg.TRAINER.BiMC.INCREMENTAL.LOGIT_SCALE = 100.0
    # New experts optimize current-class CE, migration L2-SP, and historical
    # final-feature replay; RD fitting remains a separate reconstruction stage.
    cfg.TRAINER.BiMC.INCREMENTAL.L2SP_WEIGHT = 1.0e-4
    cfg.TRAINER.BiMC.INCREMENTAL.FEATURE_SPACE_PRESERVATION_WEIGHT = 1.0
    cfg.TRAINER.BiMC.INCREMENTAL.ROUTING_PRESERVATION_WEIGHT = 1.0
    cfg.TRAINER.BiMC.INCREMENTAL.LAYER_FEATURE_PRESERVATION_WEIGHT = 1.0
    cfg.TRAINER.BiMC.INCREMENTAL.HISTORICAL_CE_WEIGHT = 0.0

    cfg.TRAINER.BiMC.PCDMOE = CN()
    cfg.TRAINER.BiMC.PCDMOE.ROBUST_RD = False
    cfg.TRAINER.BiMC.PCDMOE.RD_QUANTILE = 0.95
    cfg.TRAINER.BiMC.PCDMOE.ACTIVATION_WEIGHT = 0.05
    cfg.TRAINER.BiMC.PCDMOE.ACTIVATION_TARGET_MASS = 0.1
    cfg.TRAINER.BiMC.PCDMOE.META_EPISODES = 0
    cfg.TRAINER.BiMC.PCDMOE.META_INNER_LR = 0.1
    cfg.TRAINER.BiMC.PCDMOE.META_OUTER_LR = 0.0003
    cfg.TRAINER.BiMC.PCDMOE.META_INNER_STEPS = 1
    # Kept for serialized legacy policy equality only. Unused in v11.
    cfg.TRAINER.BiMC.PCDMOE.META_OLD_QUERY_WEIGHT = 1.0
    cfg.TRAINER.BiMC.PCDMOE.RD_CALIBRATION_FOLDS = 0
    cfg.TRAINER.BiMC.PCDMOE.RD_MAX_FALSE_TRIGGER_RATE = 0.1
    cfg.TRAINER.BiMC.PCDMOE.BIRTH_ANCHORS = False
    cfg.TRAINER.BiMC.PCDMOE.SEMANTIC_EPISODES = False
    cfg.TRAINER.BiMC.PCDMOE.BASE_BANK_REFINEMENT = False
    cfg.TRAINER.BiMC.PCDMOE.PURE_VISUAL_BANK = False
    cfg.TRAINER.BiMC.PCDMOE.CLASS_HELDOUT_RECIPE = ''
    cfg.TRAINER.BiMC.PCDMOE.PROTOTYPE_VIEWS = 1
    cfg.TRAINER.BiMC.PCDMOE.BASE_TRANSFER_ENABLE = False
    cfg.TRAINER.BiMC.PCDMOE.BASE_TRANSFER_TEXT_WEIGHT = 0.5
    cfg.TRAINER.BiMC.PCDMOE.BASE_TRANSFER_KD_WEIGHT = 0.5
    cfg.TRAINER.BiMC.PCDMOE.BASE_VISUAL_GEOMETRY_WEIGHT = 0.0
    cfg.TRAINER.BiMC.PCDMOE.SEMANTIC_RELATION_TRANSFER = False
    cfg.TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES = False
    cfg.TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC = False
    cfg.TRAINER.BiMC.PCDMOE.CONDITIONAL_PROTOTYPES = False
    cfg.TRAINER.BiMC.PCDMOE.PROMPT_TANGENT = False
    cfg.TRAINER.BiMC.PCDMOE.VISUAL_READOUT = "legacy"
    cfg.TRAINER.BiMC.PCDMOE.BASE_SEMANTIC_CE_WEIGHT = 0.5
    cfg.TRAINER.BiMC.PCDMOE.RELATION_EPOCHS = 10
    cfg.TRAINER.BiMC.PCDMOE.RELATION_LR = 1e-3
    cfg.TRAINER.BiMC.PCDMOE.BASE_TRANSFER_ROUTING_WEIGHT = 0.1
    cfg.TRAINER.BiMC.PCDMOE.BASE_TRANSFER_SCHEDULE_EPOCHS = 50
    cfg.TRAINER.BiMC.PCDMOE.BASE_FINAL_REFIT_FULL_SUPPORT = False
    cfg.TRAINER.BiMC.PCDMOE.BASE_SPECIALIZATION_EPOCHS = 0
    cfg.TRAINER.BiMC.PCDMOE.BASE_SPECIALIZATION_LR = 3e-5
    cfg.TRAINER.BiMC.PCDMOE.BASE_GROUP_ROUTING_WEIGHT = 0.1
    cfg.TRAINER.BiMC.PCDMOE.RD_RESPONSIBILITY_TEMPERATURE = 1.0

    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE = CN()
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.ENABLE = False
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.CHECK_FINAL_PD = True
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.ALLOW_EQUAL = False
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.TASK_BASELINE = []
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.SESSION_BASELINE = []
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.MAX_FINAL_PD = 8.0
    cfg.TRAINER.BiMC.PERFORMANCE_ACCEPTANCE.MIN_FINAL_AA = 0.0

    cfg.TRAINER.BiMC.CHECKPOINT = CN()
    cfg.TRAINER.BiMC.CHECKPOINT.ENABLE = True
    cfg.TRAINER.BiMC.CHECKPOINT.DIR = 'checkpoints/fscil_moe'
    cfg.TRAINER.BiMC.CHECKPOINT.RESUME = ''
    cfg.TRAINER.BiMC.CHECKPOINT.NEXT_SESSION_LOSS_OVERRIDE = ''
    cfg.TRAINER.BiMC.CHECKPOINT.BASE_INIT = ''
    cfg.TRAINER.BiMC.CHECKPOINT.BASE_ADAPTER_INIT = ''
    cfg.TRAINER.BiMC.CHECKPOINT.BASE_ADAPTER_REFIT = False
    cfg.TRAINER.BiMC.CHECKPOINT.SAVE_EVERY_SESSION = True

    cfg.TRAINER.BiMC.OPTIM = CN()
    cfg.TRAINER.BiMC.OPTIM.BASE_EPOCHS = 50
    cfg.TRAINER.BiMC.OPTIM.BASE_DESCRIPTOR_EPOCHS = 8
    cfg.TRAINER.BiMC.OPTIM.INCREMENTAL_DESCRIPTOR_EPOCHS = 8
    cfg.TRAINER.BiMC.OPTIM.LR_BASE_MOE = 1e-4
    cfg.TRAINER.BiMC.OPTIM.LR_INCREMENTAL_EXPERT = 3e-4
    cfg.TRAINER.BiMC.OPTIM.LR_INCREMENTAL_ROUTER = 3e-4
    cfg.TRAINER.BiMC.OPTIM.LR_DESCRIPTOR = 1e-3
    cfg.TRAINER.BiMC.OPTIM.WEIGHT_DECAY = 1e-4
    cfg.TRAINER.BiMC.OPTIM.BETAS = (0.9, 0.999)

    cfg.TRAINER.BiMC.LOSS = CN()
    cfg.TRAINER.BiMC.LOSS.CE_WEIGHT = 1.0
    cfg.TRAINER.BiMC.LOSS.LB_WEIGHT = 0.01

    cfg.TRAINER.BiMC.END_SESSION = -1

def setup_cfg(dataset_cfg_file, method_cfg_file, opts=None):
    cfg = CN()
    extend_cfg(cfg)
    # YACS opens paths with the platform default encoding.  Trainer files carry
    # Chinese comments and are UTF-8, so explicitly load them to keep Windows
    # runs reproducible instead of depending on the active code page.
    def read_yaml(path):
        with open(path, "r", encoding="utf-8") as file:
            return CN.load_cfg(file)

    cfg.merge_from_other_cfg(read_yaml(dataset_cfg_file))
    trainer = read_yaml(method_cfg_file)
    parent = trainer.pop("_BASE_", None)
    if parent is not None:
        if not isinstance(parent, str) or Path(parent).name != parent or not parent.endswith(".yaml"):
            raise ValueError("_BASE_ must name a sibling YAML profile.")
        common = read_yaml(Path(method_cfg_file).with_name(parent))
        if "_BASE_" in common:
            raise ValueError("Only one shared trainer profile is supported.")
        cfg.merge_from_other_cfg(common)
    cfg.merge_from_other_cfg(trainer)
    if opts:
        cfg.merge_from_list(opts)
    cfg.freeze()
    return cfg

def main():
    parser = argparse.ArgumentParser(description="Run the pipeline")
    parser.add_argument('--data_cfg', type=str, required=True, help="Path to the data configuration file")
    parser.add_argument('--train_cfg', type=str, required=True, help="Path to the training configuration file")
    parser.add_argument('--resume', type=str, default='', help='Session checkpoint to resume from')
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument('--replay_v12', metavar='DIR',
                        help='Compare frozen v12 with prompt calibration on the same encoders')
    replay.add_argument('--replay_v11', metavar='DIR',
                        help='Compare frozen v11 with v12 prototype calibration on the same encoders')
    replay.add_argument('--replay_v9', metavar='DIR',
                        help='Fit the shared visual metric and compare with frozen v9, without retraining')
    replay.add_argument('--replay_v7', metavar='DIR',
                        help='Compare v10, v9, v8 and unified v7 on the frozen checkpoints in DIR')
    parser.add_argument('--replay_v5', metavar='DIR',
                        help='Re-evaluate frozen v5 sessions from DIR, starting with --resume session_00.pth')
    parser.add_argument('--score_v3', action='store_true',
                        help='Compare visual centers on a frozen v3 --resume checkpoint without training')
    parser.add_argument('--support_manifest', type=str, default='', help='Optional fixed support manifest JSON')
    parser.add_argument('--end_session', type=int, default=-1, help='Stop after this FSCIL session')
    parser.add_argument('opts', nargs=argparse.REMAINDER, help='Additional KEY VALUE YACS overrides')
    args = parser.parse_args()
    if args.score_v3 and (not args.resume or args.end_session >= 0):
        parser.error("--score_v3 requires --resume and evaluates only its saved session")
    if args.replay_v5 and (not args.resume or args.score_v3):
        parser.error("--replay_v5 requires --resume session_00.pth and excludes --score_v3")
    replay_dir = args.replay_v7 or args.replay_v9 or args.replay_v11 or args.replay_v12
    if replay_dir:
        if args.replay_v5 or args.score_v3 or args.resume:
            parser.error("Replay reads session_00.pth from DIR and excludes other resume options")
        args.resume = str(Path(replay_dir) / "session_00.pth")
    overrides = list(args.opts)
    if args.resume:
        overrides += ['TRAINER.BiMC.CHECKPOINT.RESUME', args.resume]
    if args.support_manifest:
        overrides += ['DATASET.SUPPORT_MANIFEST_PATH', args.support_manifest]
    if args.end_session >= 0:
        overrides += ['TRAINER.BiMC.END_SESSION', str(args.end_session)]
    cfg = setup_cfg(args.data_cfg, args.train_cfg, overrides)
    options = dict(score_v3=args.score_v3, replay_v5=args.replay_v5, replay_v7=args.replay_v7,
                   replay_v9=args.replay_v9, replay_v11=args.replay_v11, replay_v12=args.replay_v12)
    if not cfg.TRAINER.BiMC.CHECKPOINT.ENABLE:
        run_training(cfg, **options)
        return
    directory = Path(cfg.TRAINER.BiMC.CHECKPOINT.DIR)
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / datetime.now().strftime("train_%Y%m%d_%H%M%S_%f.log")
    with log_path.open("x", encoding="utf-8", buffering=1) as log, redirect_stdout(TrainingLog(sys.stdout, log)):
        print(f"=> Log: {log_path.resolve()}")
        print(f"=> Data: {Path(args.data_cfg).resolve()} Trainer: {Path(args.train_cfg).resolve()}")
        print(f"=> DATASET.ROOT: {Path(cfg.DATASET.ROOT).resolve()}")
        print_args(cfg)
        try:
            run_training(cfg, **options)
        except Exception:
            traceback.print_exc(file=log)
            raise


def run_training(cfg, *, score_v3=False, replay_v5=None, replay_v7=None, replay_v9=None,
                 replay_v11=None, replay_v12=None):
    set_seed(cfg.SEED)
    set_gpu(cfg.DEVICE.GPU_ID)
    
    from engine.engine import Runner
    if replay_v7 or replay_v9 or replay_v11 or replay_v12:
        directory = Path(replay_v7 or replay_v9 or replay_v11 or replay_v12)
        version = 12 if replay_v12 else 11 if replay_v11 else 9 if replay_v9 else 7
        option = cfg.TRAINER.BiMC.PCDMOE
        if (version == 12 and not option.PROMPT_TANGENT) or (version < 11 and option.PROMPT_TANGENT):
            raise ValueError("Use PROMPT_TANGENT=True with v11 or v12 replay only.")
        if not (option.SEMANTIC_RELATION_TRANSFER and option.CONDITIONAL_PROTOTYPES
                and option.VISUAL_READOUT == "multiscale"):
            raise ValueError("Replay requires the unified conditional prototype profile.")
        original = cfg.clone()
        original.defrost()
        original.TRAINER.BiMC.PCDMOE.CONDITIONAL_PROTOTYPES = version in (9, 11, 12)
        original.TRAINER.BiMC.PCDMOE.PROMPT_TANGENT = False
        original.TRAINER.BiMC.CHECKPOINT.ENABLE = False
        original.DATASET.SUPPORT_MANIFEST_AUTO_SAVE = False
        original.freeze()
        print(f"=> Read-only v{version} replay from {directory.resolve()}")
        runner = Runner(original, replay_v9=version == 9, replay_v11=version == 11)
        return runner.replay_checkpoints(directory, cfg, source_version=version)
    if replay_v5:
        option = cfg.TRAINER.BiMC.PCDMOE
        if not (option.SEMANTIC_RELATION_TRANSFER and option.SHOT_AWARE_PROTOTYPES
                and cfg.TRAINER.BiMC.CHECKPOINT.RESUME):
            raise ValueError("--replay_v5 requires a shot-aware configuration and a Base checkpoint.")
        if option.VISUAL_READOUT == "legacy" and not option.BASE_DIRECTION_METRIC:
            cfg = cfg.clone()
            cfg.defrost()
            cfg.TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC = True
            cfg.freeze()
        original = cfg.clone()
        original.defrost()
        original.TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC = False
        original.TRAINER.BiMC.PCDMOE.VISUAL_READOUT = "legacy"
        original.TRAINER.BiMC.CHECKPOINT.ENABLE = False
        original.DATASET.SUPPORT_MANIFEST_AUTO_SAVE = False
        original.freeze()
        print(f"=> Read-only v5 replay from {Path(replay_v5).resolve()}")
        return Runner(original).replay_v5(Path(replay_v5), cfg)
    if score_v3:
        if not (cfg.TRAINER.BiMC.PCDMOE.SEMANTIC_RELATION_TRANSFER
                and cfg.TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES):
            raise ValueError("--score_v3 requires a shot-aware PC-MoE configuration.")
        # Restore with the original training policy. The read-only comparison
        # must never resume optimization or write a new session checkpoint.
        original = cfg.clone()
        original.defrost()
        original.TRAINER.BiMC.PCDMOE.SHOT_AWARE_PROTOTYPES = False
        original.TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC = False
        original.TRAINER.BiMC.PCDMOE.VISUAL_READOUT = "legacy"
        original.DATASET.SUPPORT_MANIFEST_AUTO_SAVE = False
        original.freeze()
        engine = Runner(original)
        session = engine._resume_completed_session
        if session < 1:
            raise ValueError("--score_v3 requires an incremental v3 checkpoint.")
        engine.model.eval()
        engine.cfg = cfg.clone()
        engine.cfg.defrost()
        engine.cfg.TRAINER.BiMC.PCDMOE.BASE_DIRECTION_METRIC = False
        engine.cfg.TRAINER.BiMC.PCDMOE.VISUAL_READOUT = "legacy"
        engine.cfg.freeze()
        bank = engine._semantic_relation_classifier(engine._resume_state_dict_list)
        result = engine.inference_task_bilevel(session, bank)
        print(f"=> [Frozen-v3][S{session}] saved={engine.acc_list[-1]:.2f} "
              f"graph={result['relation_diagnostics']['graph_acc']:.2f} "
              f"shot_aware={result['mean_acc']:.2f}")
        return
    engine = Runner(cfg)
    engine.run()

if __name__ == '__main__':
    main()
