"""Dory2.0 HF checkpoint conversion: the released checkpoint uses the ``model.`` root prefix."""

from pathlib import Path

from ._streaming import generic_plan_param


class Dory2Converter:
    name = "dory2"

    def detect_hf(self, load_path: Path) -> bool:
        config_path = Path(load_path, "config.json")
        if not config_path.exists():
            return False
        import json

        return json.loads(config_path.read_text()).get("model_type") == "dory2"

    def detect_dcp(self, metadata) -> bool:
        return False

    def postprocess_canonical(self, canonical: dict, stdout):
        return canonical

    def plan_param(self, local_fqn, param, weight_map, named_modules):
        def remap(canon: str) -> str:
            if canon in weight_map:
                return canon
            stripped = canon.removeprefix("model.")
            return stripped if stripped in weight_map else canon

        return generic_plan_param(local_fqn, param, weight_map, named_modules, remap=remap)
