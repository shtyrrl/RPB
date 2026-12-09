import os
import logging
from pathlib import Path
from functools import reduce, partial
from operator import getitem
from datetime import datetime
from utils.logger import setup_logging
from utils import read_json, write_json

PROJECT_ROOT = Path(__file__).resolve().parent
PATH_KEYS = {"data_dir", "train_dir", "val_dir", "root", "file_path", "path"}


class ConfigParser:
    def __init__(self, config, resume=None, modification=None, load_crt=None, run_id=None, train=True):
        """
        class to parse configuration json file. Handles hyperparameters for training, initializations of modules, checkpoint saving
        and logging module.
        :param config: Dict containing configurations, hyperparameters for training. contents of `config.json` file for example.
        :param resume: String, path to the checkpoint being loaded.
        :param modification: Dict keychain:value, specifying position values to be replaced from config dict.
        :param run_id: Unique Identifier for training processes. Used to save checkpoints and training log. Timestamp is being used as default
        """
        # load config file and apply modification
        self._config = _update_config(config, modification)
        self.resume = resume

        self.load_crt = load_crt

        # decide run_id
        if run_id is None: # use timestamp as default run-id
            run_id = datetime.now().strftime(r'%m%d_%H%M%S')
        if train:
            run_id = "train_"+run_id
        else:
            run_id = "test_"+run_id
            
        # Calculate imbalance ratio
        if self.config["dataset"] == "imagenet":
            ir = 256
        elif self.config["dataset"] == "inature":
            ir = 1000
        else:
            ir = int(1 / self.config['data_loader']['args']['imb_factor'])

        exp_name = Path(self.config['name'])
        dataset_name = Path(self.config['dataset'])
        self.whole_name = "{}_{}_{}".format(
            self.config['name'], 
            self.config['dataset'], 
            "ir" + str(ir))
        if train:
            self._save_dir = PROJECT_ROOT / "out" / exp_name / dataset_name / ("ir" + str(ir)) / run_id
        else:
            self._save_dir = Path(os.environ.get("RPB_TEST_ROOT", resume.parent / "test")) / run_id
        self._log_dir = self._save_dir

        # make directory for saving checkpoints and log.
        exist_ok = run_id == ''
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # save updated config file to the checkpoint dir
        write_json(self.config, self.save_dir / 'config.json')

        # configure logging module
        setup_logging(self.log_dir)
        self.log_levels = {
            0: logging.WARNING,
            1: logging.INFO,
            2: logging.DEBUG
        }

    @classmethod
    def from_args(cls, args, options='', train=True):
        """
        Initialize this class from some cli arguments. Used in train, test.
        """
        for opt in options:
            args.add_argument(*opt.flags, default=None, type=opt.type)
        if not isinstance(args, tuple):
            args = args.parse_args()

        if args.device is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)

        if hasattr(args, "load_crt"):
            load_crt = args.load_crt
        else:
            load_crt = None
        
        if args.resume is not None: # 在加载backbone时自动获取backbone的对应的config文件
            resume = Path(args.resume).expanduser().resolve()
            cfg_fname = resume.parent / 'config.json'
        else:
            msg_no_cfg = "Configuration file need to be specified. Add '-c config.json', for example."
            assert args.config is not None, msg_no_cfg
            resume = None
            cfg_fname = Path(args.config).expanduser().resolve()
        
        config = read_json(cfg_fname)
        config = _resolve_config_relative_paths(config, cfg_fname)
        if args.config and resume:
            # update new config for fine-tuning
            override_cfg_fname = Path(args.config).expanduser().resolve()
            override_config = read_json(override_cfg_fname)
            override_config = _resolve_config_relative_paths(override_config, override_cfg_fname)
            config.update(override_config)

        # parse custom cli options into dictionary
        modification = {opt.target : getattr(args, _get_opt_name(opt.flags)) for opt in options}
        return cls(config, resume, modification, load_crt=load_crt, run_id=args.run_id, train=train)

    def init_obj(self, name, module, *args, allow_override=False, **kwargs):
        """
        Finds a function handle with the name given as 'type' in config, and returns the
        instance initialized with corresponding arguments given.

        `object = config.init_obj('name', module, a, b=1)`
        is equivalent to
        `object = module.name(a, b=1)`
        """
        module_name = self[name]['type']
        module_args = dict(self[name]['args']) if 'args' in self[name] else dict()
        if not allow_override:
            assert all([k not in module_args for k in kwargs]), \
                'Overwriting kwargs given in config file is not allowed'
        module_args.update(kwargs)
        return getattr(module, module_name)(*args, **module_args)

    def init_ftn(self, name, module, *args, **kwargs):
        """
        Finds a function handle with the name given as 'type' in config, and returns the
        function with given arguments fixed with functools.partial.

        `function = config.init_ftn('name', module, a, b=1)`
        is equivalent to
        `function = lambda *args, **kwargs: module.name(a, *args, b=1, **kwargs)`.
        """
        module_name = self[name]['type']
        module_args = dict(self[name]['args'])
        assert all([k not in module_args for k in kwargs]), 'Overwriting kwargs given in config file is not allowed'
        module_args.update(kwargs)
        return partial(getattr(module, module_name), *args, **module_args)

    def __getitem__(self, name):
        """Access items like ordinary dict."""
        return self.config[name]

    def get_logger(self, name, verbosity=2):
        msg_verbosity = 'verbosity option {} is invalid. Valid options are {}.'.format(verbosity, self.log_levels.keys())
        assert verbosity in self.log_levels, msg_verbosity
        logger = logging.getLogger(name)
        logger.setLevel(self.log_levels[verbosity])
        return logger

    # setting read-only attributes
    @property
    def config(self):
        return self._config

    @property
    def save_dir(self):
        return self._save_dir

    @property
    def log_dir(self):
        return self._log_dir

# helper functions to update config dict with custom cli options
def _update_config(config, modification):
    if modification is None:
        return config

    for k, v in modification.items():
        if v is not None:
            _set_by_path(config, k, v)
    return config

def _get_opt_name(flags):
    for flg in flags:
        if flg.startswith('--'):
            return flg.replace('--', '')
    return flags[0].replace('--', '')

def _set_by_path(tree, keys, value):
    """Set a value in a nested object in tree by sequence of keys."""
    keys = keys.split(';')
    _get_by_path(tree, keys[:-1])[keys[-1]] = value

def _get_by_path(tree, keys):
    """Access a nested object in tree by sequence of keys."""
    return reduce(getitem, keys, tree)


def _resolve_config_relative_paths(config, cfg_file):
    """
    Resolve known path-like keys relative to project root.
    """
    return _resolve_paths_in_node(config)


def _resolve_paths_in_node(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in PATH_KEYS and isinstance(value, str):
                node[key] = _resolve_path_str(value)
            else:
                node[key] = _resolve_paths_in_node(value)
        return node
    if isinstance(node, list):
        return [_resolve_paths_in_node(item) for item in node]
    return node


def _resolve_path_str(path_str):
    if path_str.startswith(("http://", "https://")):
        return path_str

    path = Path(path_str).expanduser()
    if path.is_absolute():
        return str(path)
    return str((PROJECT_ROOT / path).resolve())
