import unittest
from pathlib import Path

import yaml

from main import build_parser
from main import parse_args
from main import parse_run_args
from trainer.trainer import apply_model_config
from trainer.trainer import configure_model_arch


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"
SWEEP_KEYS = {"base", "experiments", "runs", "matrix"}


class ConfigFileTest(unittest.TestCase):
    def test_all_configs_parse(self):
        for path in sorted(CONFIG_ROOT.rglob("*.yaml")):
            config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            with self.subTest(path=path.relative_to(CONFIG_ROOT)):
                self.assertIsInstance(config, dict)
                if SWEEP_KEYS.intersection(config):
                    runs = parse_run_args(["--sweep_config", str(path)])
                else:
                    runs = [parse_args(["--config", str(path)])]
                self.assertTrue(runs)
                for args in runs:
                    apply_model_config(args)
                    configure_model_arch(args)

    def test_all_config_keys_are_registered(self):
        valid = {action.dest for action in build_parser()._actions}
        for path in sorted(CONFIG_ROOT.rglob("*.yaml")):
            config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for location, values in self._argument_mappings(config):
                with self.subTest(path=path.relative_to(CONFIG_ROOT), location=location):
                    self.assertEqual(set(values).difference(valid), set())

    def test_configs_do_not_contain_personal_absolute_paths(self):
        for path in sorted(CONFIG_ROOT.rglob("*.yaml")):
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.relative_to(CONFIG_ROOT)):
                self.assertNotIn("/home/", text)
                self.assertNotIn("/data1/", text)

    @staticmethod
    def _argument_mappings(config):
        if not SWEEP_KEYS.intersection(config):
            yield "top", {
                key: value for key, value in config.items() if key != "base_config"
            }
            return

        if isinstance(config.get("base"), dict):
            yield "base", config["base"]
        if isinstance(config.get("matrix"), dict):
            yield "matrix", config["matrix"]
        for section in ("experiments", "runs"):
            for index, experiment in enumerate(config.get(section, [])):
                if "overrides" in experiment:
                    yield "%s[%d]" % (section, index), experiment["overrides"]
                else:
                    yield "%s[%d]" % (section, index), {
                        key: value
                        for key, value in experiment.items()
                        if key != "name"
                    }


if __name__ == "__main__":
    unittest.main()
