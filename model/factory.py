import copy

from model.frequency_moe import FrequencyMoEBackbone
from model.mae import MaskedAutoencoderTimeSeries
from model.model_unifault import Transformer_bkbone
from model.time_frequency_moe import TimeFrequencyBackbone


def build_model(args, num_classes=None, for_pretraining=False):
    model_args = copy.copy(args)
    if num_classes is not None:
        model_args.num_classes = int(num_classes)

    if getattr(model_args, "model_arch", "unifault") == "freq_moe":
        if for_pretraining and model_args.pretrain_method == "mae":
            raise ValueError("freq_moe does not support MAE pretraining in this first version")
        return FrequencyMoEBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "timefreq_moe":
        if for_pretraining and model_args.pretrain_method == "mae":
            raise ValueError("timefreq_moe does not support MAE pretraining")
        return TimeFrequencyBackbone(model_args)

    if for_pretraining and model_args.pretrain_method == "mae":
        return MaskedAutoencoderTimeSeries(model_args)
    return Transformer_bkbone(model_args)
