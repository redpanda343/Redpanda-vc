import os
import sys
import json

now_dir = os.getcwd()
sys.path.append(now_dir)

import gradio as gr
from assets.i18n.i18n import I18nAuto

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

    return config.get("precision", "fp16_bf16")


def precision_tab():
    precision = gr.Radio(
        label=i18n("Precision"),
        info=i18n(
            "Select the default precision for training. FP16 G + BF16 D is fastest with FP32-matching mel quality on Ampere+ GPUs (falls back to guarded FP16 on older CUDA GPUs, FP32 on GTX 16-series/CPU)."
        ),
        value=get_precision(),
        choices=[
            (i18n("FP16 G + BF16 D (Fastest, Default)"), "fp16_bf16"),
            (i18n("FP32 G + BF16 D (No Scaler)"), "fp32_bf16"),
            ("FP16", "fp16"),
            ("BF16", "bf16"),
            ("FP32", "fp32"),
        ],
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
