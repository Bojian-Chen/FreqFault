import copy

from model.mae import MaskedAutoencoderTimeSeries
from model.mae import MaskedAutoencoderFrequencyOnly
from model.mae import MaskedAutoencoderSTFTViT
from model.mae import MaskedAutoencoderTimeOnly
from model.model_unifault import Transformer_bkbone
from model.stft_vit import STFTViTBackbone
from model.tf_profm import TFProFMBackbone
from model.time_frequency import FrequencyOnlyBackbone
from model.time_frequency import TimeFrequencyBackbone
from model.time_frequency import TimeFFTReconstructionBackbone
from model.time_frequency import TimeOnlyBackbone


def build_model(args, num_classes=None, for_pretraining=False):
    model_args = copy.copy(args)
    if num_classes is not None:
        model_args.num_classes = int(num_classes)

    if getattr(model_args, "model_arch", "unifault") == "time_only":
        if for_pretraining and model_args.pretrain_method == "mae":
            return MaskedAutoencoderTimeOnly(model_args)
        if for_pretraining and model_args.pretrain_method == "time_fft_recon":
            return TimeFFTReconstructionBackbone(model_args)
        return TimeOnlyBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "freq_only":
        if for_pretraining and model_args.pretrain_method == "mae":
            return MaskedAutoencoderFrequencyOnly(model_args)
        return FrequencyOnlyBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "timefreq":
        if for_pretraining and model_args.pretrain_method == "mae":
            raise ValueError(
                "timefreq uses cross-modal contrastive pretraining; "
                "use time_only/freq_only for MAE ablations."
            )
        return TimeFrequencyBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "stft_vit":
        if for_pretraining and model_args.pretrain_method == "mae":
            return MaskedAutoencoderSTFTViT(model_args)
        return STFTViTBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "unifault":
        if for_pretraining and model_args.pretrain_method == "mae":
            return MaskedAutoencoderTimeSeries(model_args)
        return Transformer_bkbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "TF-ProFM":
        if for_pretraining and model_args.pretrain_method != "contrastcluster":
            raise ValueError("TF-ProFM pretraining requires --pretrain_method contrastcluster")
        return TFProFMBackbone(model_args)

    raise ValueError("Unsupported model_arch: %s" % model_args.model_arch)
