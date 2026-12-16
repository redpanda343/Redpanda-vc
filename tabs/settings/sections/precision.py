import os
import sys
import json

now_dir = os.getcwd()
sys.path.append(now_dir)

import gradio as gr
from assets.i18n.i18n import I18nAuto
from rvc.configs.config import is_tpu_host

i18n = I18nAuto()


def set_precision(precision: str):
    with open(
        os.path.join(now_dir, "assets", "config.json"), "r", encoding="utf-8"
    ) as f:
        config = json.load(f)

    config["precision"] = precision

    with open(
        os.path.join(now_dir, "assets", "config.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print(f"Precision set to {precision}.")
    return f"Precision set to {precision}."


def get_precision():
    with open(
        os.path.join(now_dir, "assets", "config.json"), "r", encoding="utf-8"
    ) as f:
        config = json.load(f)

    return config["precision"] if "precision" in config else None


def precision_tab():
    tpu_host = is_tpu_host()
    current_precision = get_precision()
    if tpu_host:
        choices = ["bf16", "fp32"]
        value = current_precision if current_precision in choices else "bf16"
        info = i18n(
            "Select the precision to use for training. TorchTPU trains natively in BF16 (recommended) or FP32."
        )
    else:
        choices = ["fp32", "fp16", "bf16"]
        value = current_precision
        info = i18n("Select the precision you want to use for training and inference.")

    precision = gr.Radio(
        label=i18n("Precision"),
        info=info,
        value=value,
        choices=choices,
        interactive=True,
    )
    precision_info = gr.Textbox(
        label=i18n("Output Information"),
        info=i18n("The output information will be displayed here."),
        value="",
        max_lines=1,
    )
    button = gr.Button(i18n("Update precision"))

    button.click(
        fn=set_precision,
        inputs=[precision],
        outputs=[precision_info],
    )
