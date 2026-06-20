import copy

from model.c_transformer import CTransformerBackbone
from model.cnn_baselines import QCNNBackbone
from model.cnn_baselines import SimpleCNNBackbone
from model.cnn_baselines import WDCNNBackbone
from model.hse import HSEBackbone
from model.gpt4ts import GPT4TSBackbone
from model.lstm_baseline import LSTMBaselineBackbone
from model.moment_baseline import MOMENTBackbone
from model.official_fisher import OfficialFISHERBackbone
from model.short_window_adapted_fisher import MaskedShortWindowAdaptedFISHER
from model.short_window_adapted_fisher import ShortWindowAdaptedFISHER
from model.simple_transformer import SimpleTransformerBackbone
from model.mae import MaskedAutoencoderTimeSeries
from model.mae import MaskedAutoencoderFrequencyOnly
from model.mae import MaskedAutoencoderSTFTViT
from model.mae import MaskedAutoencoderTimeOnly
from model.model_unifault import Transformer_bkbone
from model.stft_vit import STFTViTBackbone
from model.tf_profm import TFProFMBackbone
from model.freq_only import FrequencyOnlyBackbone
from model.time_only import TimeFFTReconstructionBackbone
from model.time_only import TimeOnlyBackbone
from model.timefreq import TimeFrequencyBackbone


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

    if getattr(model_args, "model_arch", "unifault") == "WDCNN":
        if for_pretraining:
            raise ValueError("WDCNN is a supervised fine-tuning baseline")
        return WDCNNBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "QCNN":
        if for_pretraining:
            raise ValueError("QCNN is a supervised fine-tuning baseline")
        return QCNNBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "SimpleCNN":
        if for_pretraining:
            raise ValueError("SimpleCNN is a supervised fine-tuning baseline")
        return SimpleCNNBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "LSTM":
        if for_pretraining:
            raise ValueError("LSTM is a supervised fine-tuning baseline")
        return LSTMBaselineBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "MOMENT":
        if for_pretraining:
            raise ValueError(
                "MOMENT uses its Hugging Face pretrained checkpoint and "
                "supports framework stage=finetune only"
            )
        return MOMENTBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "GPT4TS":
        if for_pretraining:
            raise ValueError(
                "GPT4TS uses pretrained GPT-2 and supports "
                "framework stage=finetune only"
            )
        return GPT4TSBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "C-Transformer":
        if for_pretraining:
            raise ValueError(
                "C-Transformer is a supervised fine-tuning baseline"
            )
        return CTransformerBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "SimpleTransformer":
        if for_pretraining:
            raise ValueError(
                "SimpleTransformer is a supervised fine-tuning baseline"
            )
        return SimpleTransformerBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "HSE":
        return HSEBackbone(model_args)

    if getattr(model_args, "model_arch", "unifault") == "FISHER":
        if for_pretraining:
            raise ValueError(
                "Official FISHER loads pretrained checkpoints and supports "
                "framework stage=finetune only"
            )
        return OfficialFISHERBackbone(model_args)

    if (
        getattr(model_args, "model_arch", "unifault")
        == "short_window_adapted_fisher"
    ):
        if for_pretraining and model_args.pretrain_method == "mae":
            return MaskedShortWindowAdaptedFISHER(model_args)
        return ShortWindowAdaptedFISHER(model_args)

    raise ValueError("Unsupported model_arch: %s" % model_args.model_arch)
