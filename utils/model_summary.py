def count_parameters(model):
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    buffer_params = sum(buffer.numel() for buffer in model.buffers())

    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    buffer_bytes = sum(
        buffer.numel() * buffer.element_size()
        for buffer in model.buffers()
    )

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "buffer_params": buffer_params,
        "parameter_mb": parameter_bytes / 1024 / 1024,
        "buffer_mb": buffer_bytes / 1024 / 1024,
        "total_mb": (parameter_bytes + buffer_bytes) / 1024 / 1024,
    }


def format_model_summary(model, name="model"):
    summary = count_parameters(model)
    lines = [
        "Model size [%s]" % name,
        "  total parameters:    %s" % f"{summary['total_params']:,}",
        "  trainable parameters:%s" % f"{summary['trainable_params']:,}".rjust(12),
        "  buffers:             %s" % f"{summary['buffer_params']:,}",
        "  parameter size:      %.2f MB" % summary["parameter_mb"],
        "  buffer size:         %.2f MB" % summary["buffer_mb"],
        "  estimated total:     %.2f MB" % summary["total_mb"],
    ]
    return "\n".join(lines)


def print_model_summary(model, name="model", save_path=None):
    text = format_model_summary(model, name=name)
    print(text)

    if save_path is not None:
        with open(save_path, "w", encoding="utf-8") as file:
            file.write(text)
            file.write("\n")

    return count_parameters(model)
