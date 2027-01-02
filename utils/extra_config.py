import os
import sys
import yaml
import folder_paths
import logging

def config_error_detail(error):
    problem = getattr(error, "problem", None)
    mark = getattr(error, "problem_mark", None)
    if problem and mark is not None:
        return f"{problem} (line {mark.line + 1}, column {mark.column + 1})"
    return str(error).splitlines()[0] if str(error) else error.__class__.__name__


def load_config_or_exit(description, config_path, loader):
    """Load a config file, exiting cleanly (code 1, one log line, no traceback) on error."""
    try:
        return loader(config_path)
    except (OSError, ValueError, yaml.YAMLError) as e:
        logging.error(f"Failed to load {description} '{config_path}': {config_error_detail(e)}")
        sys.exit(1)


def load_extra_path_config(yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if config is None:
        logging.warning("Extra model paths config is empty, ignoring: {}".format(yaml_path))
        return
    if not isinstance(config, dict):
        raise ValueError("extra model paths config must be a mapping: {}".format(yaml_path))
    yaml_dir = os.path.dirname(os.path.abspath(yaml_path))
    for c in config:
        conf = config[c]
        if conf is None:
            continue
        if not isinstance(conf, dict):
            raise ValueError("extra model paths config entry '{}' must be a mapping: {}".format(c, yaml_path))
        base_path = None
        if "base_path" in conf:
            base_path = conf.pop("base_path")
            if not isinstance(base_path, str):
                raise ValueError("extra model paths config entry '{}.base_path' must be a string: {}".format(c, yaml_path))
            base_path = os.path.expandvars(os.path.expanduser(base_path))
            if not os.path.isabs(base_path):
                base_path = os.path.abspath(os.path.join(yaml_dir, base_path))
        is_default = False
        if "is_default" in conf:
            is_default = conf.pop("is_default")
        for x in conf:
            if not isinstance(conf[x], str):
                raise ValueError("extra model paths config entry '{}.{}' must be a string: {}".format(c, x, yaml_path))
            for y in conf[x].split("\n"):
                if len(y) == 0:
                    continue
                full_path = y
                if base_path:
                    full_path = os.path.join(base_path, full_path)
                elif not os.path.isabs(full_path):
                    full_path = os.path.abspath(os.path.join(yaml_dir, y))
                normalized_path = os.path.normpath(full_path)
                logging.info("Adding extra search path {} {}".format(x, normalized_path))
                folder_paths.add_model_folder_path(x, normalized_path, is_default)
