import os
from argparse import Namespace

import yaml


def namespace_to_dict(args, exclude=None):
    exclude = set(exclude or [])
    if isinstance(args, Namespace):
        data = vars(args).copy()
    else:
        data = dict(args)

    for key in exclude:
        data.pop(key, None)
    return data


def load_yaml_config(path):
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}


def save_args_yaml(args, path, exclude=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            namespace_to_dict(args, exclude=exclude),
            file,
            sort_keys=True,
            allow_unicode=True,
        )
