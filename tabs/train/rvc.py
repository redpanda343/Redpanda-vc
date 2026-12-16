import os
import shutil
import sys
import zipfile
from multiprocessing import cpu_count

import gradio as gr

from assets.i18n.i18n import I18nAuto
from core import (
    run_extract_script,
    run_index_script,
    run_preprocess_script,
    start_train_script,
)
from rvc.configs.config import (
    get_gpu_info,
    get_number_of_gpus,
    get_tpu_chip_count,
    is_tpu_host,
    max_vram_gpu,
)
from shared.preprocess.constants import NORMALIZATION_MODES
from shared.tpu import DEFAULT_TPU_PAD_TO_FRAMES, is_tpu_spec
from shared.utils import format_title
from tabs.settings.sections.restart import (
    get_train_state,
    pause_train,
    resume_train,
    stop_train,
)

i18n = I18nAuto()
now_dir = os.getcwd()
sys.path.append(now_dir)


sup_audioext = {
    "wav",
    "mp3",
    "flac",
    "ogg",
    "opus",
    "m4a",
    "mp4",
    "aac",
    "alac",
    "wma",
    "aiff",
    "webm",
    "ac3",
}

# Custom Pretraineds
pretraineds_custom_path = os.path.join(
    now_dir, "models", "pretraineds", "custom"
)

pretraineds_custom_path_relative = os.path.relpath(pretraineds_custom_path, now_dir)

os.makedirs(pretraineds_custom_path_relative, exist_ok=True)


def get_pretrained_list(suffix):
    return [
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(pretraineds_custom_path_relative)
        for filename in filenames
        if filename.endswith(".pth") and suffix in filename
    ]


pretraineds_list_d = get_pretrained_list("D")
pretraineds_list_g = get_pretrained_list("G")


def refresh_custom_pretraineds():
    return (
        {"choices": sorted(get_pretrained_list("G")), "__type__": "update"},
        {"choices": sorted(get_pretrained_list("D")), "__type__": "update"},
    )


# Dataset Creator
datasets_path = os.path.join(now_dir, "assets", "datasets")

if not os.path.exists(datasets_path):
    os.makedirs(datasets_path)

datasets_path_relative = os.path.relpath(datasets_path, now_dir)


def get_datasets_list():
    return [
        dirpath
        for dirpath, _, filenames in os.walk(datasets_path_relative)
        if any(filename.endswith(tuple(sup_audioext)) for filename in filenames)
    ]


def refresh_datasets():
    return {"choices": sorted(get_datasets_list()), "__type__": "update"}


# Model Names
models_path = os.path.join(now_dir, "logs")
os.makedirs(models_path, exist_ok=True)


def get_models_list():
    return [
        os.path.basename(dirpath)
        for dirpath in os.listdir(models_path)
        if os.path.isdir(os.path.join(models_path, dirpath))
        and all(excluded not in dirpath for excluded in ["zips", "mute", "reference"])
    ]


def refresh_models():
    return {"choices": sorted(get_models_list()), "__type__": "update"}


# Refresh Models and Datasets
def refresh_models_and_datasets():
    return (
        {"choices": sorted(get_models_list()), "__type__": "update"},
        {"choices": sorted(get_datasets_list()), "__type__": "update"},
    )


# Drop Model
def save_drop_model(dropbox):
    if ".pth" not in dropbox:
        gr.Info(
            i18n(
                "The file you dropped is not a valid pretrained file. Please try again."
            )
        )
    else:
        file_name = os.path.basename(dropbox)
        pretrained_path = os.path.join(pretraineds_custom_path_relative, file_name)
        if os.path.exists(pretrained_path):
            os.remove(pretrained_path)
        shutil.copy(dropbox, pretrained_path)
        gr.Info(
            i18n(
                "Click the refresh button to see the pretrained file in the dropdown menu."
            )
        )
    return None


# Drop Dataset
def save_drop_dataset_audio(dropbox, dataset_name):
    if not dataset_name:
        gr.Info("Please enter a valid dataset name. Please try again.")
        return None, None
    else:
        file_extension = os.path.splitext(dropbox)[1][1:].lower()
        if file_extension not in sup_audioext:
            gr.Info("The file you dropped is not a valid audio file. Please try again.")
        else:
            dataset_name = format_title(dataset_name)
            audio_file = format_title(os.path.basename(dropbox))
            dataset_path = os.path.join(now_dir, "assets", "datasets", dataset_name)
            if not os.path.exists(dataset_path):
                os.makedirs(dataset_path)
            destination_path = os.path.join(dataset_path, audio_file)
            if os.path.exists(destination_path):
                os.remove(destination_path)
            shutil.copy(dropbox, destination_path)
            gr.Info(
                i18n(
                    "The audio file has been successfully added to the dataset. Please click the preprocess button."
                )
            )
            dataset_path = os.path.dirname(destination_path)
            relative_dataset_path = os.path.relpath(dataset_path, now_dir)

            return None, relative_dataset_path


# Export
def get_pth_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".pth")
    ]


def get_index_list():
    return [
        os.path.relpath(os.path.join(dirpath, filename), now_dir)
        for dirpath, _, filenames in os.walk(models_path)
        for filename in filenames
        if filename.endswith(".index") and not filename.startswith("trained_")
    ]


def refresh_pth_and_index_list():
    return (
        {"choices": sorted(get_pth_list()), "__type__": "update"},
        {"choices": sorted(get_index_list()), "__type__": "update"},
    )


# Export Pth and Index Files
def export_pth(pth_path):
    allowed_paths = get_pth_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_pth_path = os.path.abspath(os.path.join(now_dir, pth_path))

    if normalized_pth_path in normalized_allowed_paths:
        return pth_path
    else:
        print(f"Attempted to export invalid pth path: {pth_path}")
        return None


def export_index(index_path):
    allowed_paths = get_index_list()
    normalized_allowed_paths = [
        os.path.abspath(os.path.join(now_dir, p)) for p in allowed_paths
    ]
    normalized_index_path = os.path.abspath(os.path.join(now_dir, index_path))

    if normalized_index_path in normalized_allowed_paths:
        return index_path
    else:
        print(f"Attempted to export invalid index path: {index_path}")
        return None


# Upload to Google Drive
def upload_to_google_drive(pth_path, index_path, model_name):
    if not os.path.exists(os.path.join(models_path, model_name)):
        return gr.Info("Model folder not found.")
    if not pth_path or not os.path.exists(pth_path):
        return gr.Info(".pth not found.")
    try:
        zip_path = f"{model_name}.zip"
        gr.Info("Uploading...")
        with zipfile.ZipFile(zip_path, "w") as zipf:
            zipf.write(pth_path, os.path.basename(pth_path))
            if index_path and os.path.exists(index_path):
                zipf.write(index_path, os.path.basename(index_path))
        drive_folder = "/content/drive/MyDrive/ApplioExported"
        os.makedirs(drive_folder, exist_ok=True)
        dest = os.path.join(drive_folder, zip_path)
        if os.path.exists(dest):
            os.remove(dest)
        shutil.move(zip_path, dest)
        gr.Info("Uploaded.")
    except Exception as error:
        print(f"An error occurred uploading to Google Drive: {error}")
        gr.Info("Upload failed.")


def auto_enable_checkpointing():
    try:
        return max_vram_gpu(0) < 6
    except:
        return False


# Train Tab
def rvc_train_tab():
    tpu_host = is_tpu_host()
    detected_tpu_chips = get_tpu_chip_count() if tpu_host else 0
    tpu_chip_choices = (
        sorted({1, detected_tpu_chips}) if detected_tpu_chips > 1 else [1]
    )

    def _targets_tpu(selected_device):
        return is_tpu_spec(selected_device)

    def _preprocess_with_toast(
        model_name,
        dataset_path,
        sample_rate,
        cpu_cores,
        cut_preprocess,
        noise_reduction,
        clean_strength,
        chunk_len,
        overlap_len,
        normalization_mode,
        dataset_format,
        truncate_silence_enabled,
        truncate_silence_threshold_db,
        truncate_silence_to_seconds,
        truncate_silence_minimum_seconds,
        model_version,
    ):
        gr.Info(i18n("Preprocessing dataset..."))
        result = run_preprocess_script(
            model_name=model_name,
            dataset_path=dataset_path,
            sample_rate=sample_rate,
            cpu_cores=cpu_cores,
            cut_preprocess=cut_preprocess,
            noise_reduction=noise_reduction,
            clean_strength=clean_strength,
            chunk_len=chunk_len,
            overlap_len=overlap_len,
            normalization_mode=normalization_mode,
            dataset_format=dataset_format,
            truncate_silence_enabled=truncate_silence_enabled,
            truncate_silence_threshold_db=truncate_silence_threshold_db,
            truncate_silence_to_seconds=truncate_silence_to_seconds,
            truncate_silence_minimum_seconds=truncate_silence_minimum_seconds,
            version=model_version,
        )
        if isinstance(result, str):
            if "error" in result.lower() or "failed" in result.lower():
                gr.Warning(result)
            else:
                gr.Info(result)
        return result

    def _extract_with_toast(*args):
        gr.Info(i18n("Extracting features..."))
        result = run_extract_script(*args)
        if isinstance(result, str):
            if "error" in result.lower() or "failed" in result.lower():
                gr.Warning(result)
            else:
                gr.Info(result)
        return result

    def _index_with_toast(*args):
        gr.Info(i18n("Generating index..."))
        result = run_index_script(*args)
        if isinstance(result, str):
            if "error" in result.lower() or "failed" in result.lower():
                gr.Warning(result)
            else:
                gr.Info(result)

    # Model settings section
    with gr.Accordion(i18n("Model Settings")):
        with gr.Row():
            with gr.Column():
                model_name = gr.Dropdown(
                    label=i18n("Model Name"),
                    info=i18n("Name of the new model."),
                    choices=get_models_list(),
                    value="my-project",
                    interactive=True,
                    allow_custom_value=True,
                )
                model_version = gr.Radio(
                    label=i18n("RVC Version"),
                    choices=["v1", "v2"],
                    value="v2",
                    interactive=True,
                )
            with gr.Column():
                sampling_rate = gr.Radio(
                    label=i18n("Sampling Rate"),
                    info=i18n("The sampling rate of the audio files."),
                    choices=["22000", "32000", "40000", "48000"],
                    value="32000",
                    interactive=True,
                )
                vocoder = gr.Radio(
                    label=i18n("Vocoder"),
                    info=i18n(
                        "Choose the vocoder for audio synthesis. RVC v1 uses HiFi-GAN at 40 kHz."
                    ),
                    choices=["HiFi-GAN", "RefineGAN"],
                    value="HiFi-GAN",
                    interactive=True,
                    visible=True,
                )
        with gr.Accordion(
            i18n("Advanced Settings"),
            open=False,
        ):
            with gr.Row():
                with gr.Column():
                    cpu_cores = gr.Slider(
                        1,
                        min(cpu_count(), 32),  # max 32 parallel processes
                        max(1, min(cpu_count() // 2, 32)),
                        step=1,
                        label=i18n("CPU Cores"),
                        info=i18n(
                            "The number of CPU cores to use in the extraction process."
                        ),
                        interactive=True,
                    )

                with gr.Column():
                    gpu = gr.Textbox(
                        label=i18n("Device (GPU / TPU)"),
                        info=i18n(
                            "Device for feature extraction and training. Enter 0 for one GPU, 0-1 for two GPUs, tpu (or tpu:0) for TorchTPU, or cpu."
                        ),
                        placeholder=i18n("0, 0-1, tpu, or cpu"),
                        value=str(get_number_of_gpus()),
                        interactive=True,
                    )
                    tpu_chips = gr.Dropdown(
                        label=i18n("TPU Chips"),
                        info=i18n(
                            "1 runs single-chip TorchTPU training directly; selecting all chips launches multi-chip DDP via torchrun and torch.tpu.distributed."
                        ),
                        choices=tpu_chip_choices,
                        value=1,
                        visible=tpu_host and detected_tpu_chips > 1,
                        interactive=True,
                    )
                    gr.Textbox(
                        label=i18n("Accelerator Information"),
                        info=i18n(
                            "Detected GPU or TPU devices available for extraction and training."
                        ),
                        value=get_gpu_info(),
                        interactive=False,
                    )
    # Preprocess section
    with gr.Accordion(i18n("Preprocess")):
        dataset_path = gr.Dropdown(
            label=i18n("Dataset Path"),
            info=i18n("Path to the dataset folder."),
            # placeholder=i18n("Enter dataset path"),
            choices=get_datasets_list(),
            allow_custom_value=True,
            interactive=True,
        )
        with gr.Row():
            dataset_creator = gr.Checkbox(
                label=i18n("Dataset Creator"),
                value=False,
                interactive=True,
                visible=True,
            )
        with gr.Column(visible=False) as dataset_creator_settings:
            with gr.Accordion(i18n("Dataset Creator")):
                dataset_name = gr.Textbox(
                    label=i18n("Dataset Name"),
                    info=i18n("Name of the new dataset."),
                    placeholder=i18n("Enter dataset name"),
                    interactive=True,
                )
                upload_audio_dataset = gr.File(
                    label=i18n("Upload Audio Dataset"),
                    type="filepath",
                    interactive=True,
                )
        refresh = gr.Button(i18n("Refresh"))

        with gr.Accordion(i18n("Advanced Settings"), open=False):
            dataset_format = gr.Radio(
                label=i18n("Dataset format"),
                info=i18n(
                    "Format used for processed training slices."
                ),
                choices=["WAV 16-bit", "WAV 32-bit float", "FLAC"],
                value="WAV 32-bit float",
                interactive=True,
            )
            cut_preprocess = gr.Radio(
                label=i18n("Audio cutting"),
                info=i18n(
                    "Audio file slicing method: Select 'Skip' if the files are "
                    "already pre-sliced, 'Simple' for fixed-length slicing when "
                    "excessive silence has already been removed, or 'Automatic' "
                    "for RMS-based silence detection and slicing."
                ),
                choices=["Skip", "Simple", "Automatic"],
                value="Automatic",
                interactive=True,
            )
            truncate_silence_enabled = gr.Checkbox(
                label=i18n("Truncate silence"),
                info=i18n(
                    "For Simple slicing only. Shortens qualifying silent regions "
                    "using the settings below."
                ),
                value=False,
                interactive=True,
                visible=False,
            )
            truncate_silence_threshold_db = gr.Slider(
                minimum=-80,
                maximum=-20,
                value=-45,
                step=1,
                label=i18n("Silence threshold (dB)"),
                info=i18n(
                    "For Simple slicing only. Audio below this level is treated "
                    "as silence when truncation is enabled."
                ),
                interactive=True,
                visible=False,
            )
            truncate_silence_minimum_seconds = gr.Slider(
                minimum=0.001,
                maximum=5.0,
                value=0.3,
                step=0.001,
                label=i18n("Minimum silence (sec)"),
                info=i18n(
                    "For Simple slicing only. A silent region must be at least "
                    "this long before it can be truncated."
                ),
                interactive=True,
                visible=False,
            )
            truncate_silence_to_seconds = gr.Slider(
                minimum=0.0,
                maximum=0.5,
                value=0.3,
                step=0.001,
                label=i18n("Truncate to (sec)"),
                info=i18n(
                    "For Simple slicing only. Sets how much of each qualifying "
                    "silent region remains after truncation."
                ),
                interactive=True,
                visible=False,
            )
            with gr.Row():
                chunk_len = gr.Slider(
                    0.5,
                    5.0,
                    3.0,
                    step=0.1,
                    label=i18n("Chunk length (sec)"),
                    info=i18n("Length of the audio slice for 'Simple' method."),
                    interactive=True,
                )
                overlap_len = gr.Slider(
                    0.0,
                    0.4,
                    0.3,
                    step=0.1,
                    label=i18n("Overlap length (sec)"),
                    info=i18n(
                        "Length of the overlap between slices for 'Simple' method."
                    ),
                    interactive=True,
                )

            with gr.Row():
                normalization_mode = gr.Radio(
                    label=i18n("Normalization mode"),
                    info=i18n(
                        "Use 'chunk' for RVC normalization or 'bigvgan' to scale each slice "
                        "to a peak of 0.95. Choose 'none' for already normalized files, "
                        "'pre' to normalize the whole input file, or 'post' to set the "
                        "gain from the loudest voiced sample."
                    ),
                    choices=list(NORMALIZATION_MODES),
                    value="chunk",
                    interactive=True,
                    visible=True,
                )

                noise_reduction = gr.Checkbox(
                    label=i18n("Noise Reduction"),
                    info=i18n(
                        "It's recommended keep deactivate this option if your dataset has already been processed."
                    ),
                    value=False,
                    interactive=True,
                    visible=False,
                )
            clean_strength = gr.Slider(
                minimum=0,
                maximum=1,
                label=i18n("Noise Reduction Strength"),
                info=i18n(
                    "Set the clean-up level to the audio you want, the more you increase it the more it will clean up, but it is possible that the audio will be more compressed."
                ),
                visible=False,
                value=0.5,
                interactive=True,
            )
        preprocess_output_info = gr.Textbox(
            label=i18n("Output Information"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )

        with gr.Row():
            preprocess_button = gr.Button(i18n("Preprocess Dataset"))
            preprocess_button.click(
                fn=_preprocess_with_toast,
                inputs=[
                    model_name,
                    dataset_path,
                    sampling_rate,
                    cpu_cores,
                    cut_preprocess,
                    noise_reduction,
                    clean_strength,
                    chunk_len,
                    overlap_len,
                    normalization_mode,
                    dataset_format,
                    truncate_silence_enabled,
                    truncate_silence_threshold_db,
                    truncate_silence_to_seconds,
                    truncate_silence_minimum_seconds,
                    model_version,
                ],
                outputs=[preprocess_output_info],
            )

    # Extract section
    with gr.Accordion(i18n("Extract")):
        with gr.Row():
            f0_method = gr.Radio(
                label=i18n("Pitch extraction algorithm"),
                info=i18n(
                    "Pitch extraction algorithm to use for training. The default is rmvpe (required on TorchTPU)."
                ),
                choices=(
                    ["rmvpe"]
                    if tpu_host
                    else [
                        "swift",
                        "rmvpe",
                    ]
                ),
                value="rmvpe",
                interactive=True,
            )

            embedder_model = gr.Radio(
                label=i18n("Embedder Model"),
                info=i18n(
                    "Model used for learning speaker embedding. TorchTPU supports ContentVec."
                ),
                choices=(
                    ["contentvec"]
                    if tpu_host
                    else [
                        "contentvec",
                        "spin-v2",
                    ]
                ),
                value="contentvec",
                interactive=not tpu_host,
            )
        include_mutes = gr.Slider(
            0,
            10,
            2,
            step=1,
            label=i18n("Silent training files"),
            info=i18n(
                "Adding several silent files to the training set enables the model to handle pure silence in inferred audio files. 2 is fine for 5-10 minute datasets"
            ),
            value=True,
            interactive=True,
        )
        extract_output_info = gr.Textbox(
            label=i18n("Output Information"),
            info=i18n("The output information will be displayed here."),
            value="",
            max_lines=8,
            interactive=False,
        )
        extract_button = gr.Button(i18n("Extract Features"))
        extract_button.click(
            fn=_extract_with_toast,
            inputs=[
                model_name,
                f0_method,
                cpu_cores,
                gpu,
                sampling_rate,
                embedder_model,
                include_mutes,
                model_version,
            ],
            outputs=[extract_output_info],
        )

    # Training section
    with gr.Accordion(i18n("Training")):
        with gr.Row():
            batch_size = gr.Slider(
                1,
                512,
                4,
                step=1,
                label=i18n("Batch Size"),
                info=i18n(
                    "Clips per device (GPU or TPU chip). For the same number of clips per step, divide by the number of devices."
                ),
                interactive=True,
            )
            save_every_steps = gr.Slider(
                1,
                100000,
                1000,
                step=1,
                label=i18n("Save Every X Steps"),
                info=i18n(
                    "Saves the G and D checkpoints, and an inference model when Save Every Weights is on, every X training steps. Training resumes from the latest G and D checkpoints."
                ),
                interactive=True,
            )
            total_steps = gr.Slider(
                1,
                1000000,
                10000,
                step=1,
                label=i18n("Total Steps"),
                info=i18n(
                    "Stops training after this many training steps. The last step always saves the G and D checkpoints and an inference model."
                ),
                interactive=True,
            )
        with gr.Accordion(i18n("Advanced Settings"), open=False):
            with gr.Row():
                with gr.Column():
                    save_only_latest = gr.Checkbox(
                        label=i18n("Save Only Latest"),
                        info=i18n(
                            "Enabling this setting will result in the G and D files saving only their most recent versions, effectively conserving storage space."
                        ),
                        value=True,
                        interactive=True,
                    )
                    save_every_weights = gr.Checkbox(
                        label=i18n("Save Every Weights"),
                        info=i18n(
                            "Saves an inference model with every G and D checkpoint. When off, only the last step saves one."
                        ),
                        value=True,
                        interactive=True,
                    )
                    pretrained = gr.Checkbox(
                        label=i18n("Pretrained"),
                        info=i18n(
                            "Utilize pretrained models when training your own. This approach reduces training duration and enhances overall quality."
                        ),
                        value=True,
                        interactive=True,
                    )
                    reset_optimizer = gr.Checkbox(
                        label=i18n("Reset Optimizer State"),
                        info=i18n(
                            "When resuming from the G and D checkpoints in the logs folder, starts the optimizer without its saved state. The weights, step count and learning rate schedule carry over. Pretrained models, including custom ones, always start with a fresh optimizer."
                        ),
                        value=False,
                        interactive=True,
                    )
                    v3_discriminator = gr.Checkbox(
                        label=i18n("V3 Discriminator"),
                        info=i18n(
                            "Use the v3 discriminator (DiscriminatorS + 5 period + 3 multi-resolution STFT discriminators) instead of the default version discriminator. If default pretrained D does not match v3, D starts from scratch."
                        ),
                        value=False,
                        interactive=True,
                    )
                with gr.Column():
                    cleanup = gr.Checkbox(
                        label=i18n("Fresh Training"),
                        info=i18n(
                            "Deletes all previously generated G_ and D_ checkpoints, spec.pt files, and tensorboard logs."
                        ),
                        value=False,
                        interactive=True,
                    )
                    cache_dataset_in_gpu = gr.Checkbox(
                        label=i18n("Cache Dataset in GPU"),
                        info=i18n(
                            "Cache the dataset in GPU memory to speed up the training process."
                        ),
                        value=False,
                        visible=not tpu_host,
                        interactive=True,
                    )
                    checkpointing = gr.Checkbox(
                        label=i18n("Checkpointing"),
                        info=i18n(
                            "Enables memory-efficient training. Reduces accelerator memory usage at the cost of slower training speed. Useful when memory is limited or when training with larger batch sizes."
                        ),
                        value=auto_enable_checkpointing(),
                        interactive=True,
                    )
                    shutdown_check = gr.Checkbox(
                        label=i18n("Shutdown after finishing"),
                        info=i18n(
                            "Automatically shut down computer when training is finished."
                        ),
                        value=False,
                        interactive=True,
                    )
                    multiscale_mel_loss = gr.Checkbox(
                        label=i18n("Multi-Scale Mel Loss"),
                        info=i18n(
                            "Use multi-resolution mel spectrogram loss (windows 32 to 2048) instead of single-scale mel L1 loss."
                        ),
                        value=False,
                        interactive=True,
                    )
            with gr.Row():
                lr_schedule = gr.Radio(
                    label=i18n("Learning Rate Schedule"),
                    info=i18n(
                        "Exponential applies the learning rate decay every epoch or every X steps. Cosine lowers the learning rate smoothly to the final learning rate at the last step. Raising the total steps later continues from the current learning rate."
                    ),
                    choices=["Exponential", "Cosine"],
                    value="Exponential",
                    interactive=True,
                )
            with gr.Row():
                warmup_steps = gr.Slider(
                    0,
                    10000,
                    0,
                    step=1,
                    label=i18n("Warmup Steps"),
                    info=i18n(
                        "Ramps the learning rate up linearly over the first X steps. 0 disables warmup."
                    ),
                    interactive=True,
                )
                lr_decay_steps = gr.Slider(
                    0,
                    10000,
                    0,
                    step=1,
                    label=i18n("Learning Rate Decay Every X Steps"),
                    info=i18n(
                        "Applies the learning rate decay every X steps, so it no longer depends on the dataset size. 0 uses the default RVC decay, applied once per epoch."
                    ),
                    interactive=True,
                )
                lr_final_ratio = gr.Slider(
                    0.01,
                    1,
                    0.1,
                    step=0.01,
                    label=i18n("Final Learning Rate"),
                    info=i18n(
                        "Fraction of the starting learning rate that the cosine schedule reaches at the last step."
                    ),
                    visible=False,
                    interactive=True,
                )
                max_batch_seconds = gr.Slider(
                    0,
                    600,
                    0,
                    step=1,
                    label=i18n("Max Audio per Batch (sec)"),
                    info=i18n(
                        "Uses fewer clips per batch for long clips, so the batch size times the longest clip stays under this length. 0 keeps the batch size fixed."
                    ),
                    interactive=True,
                )
                ema_decay = gr.Slider(
                    0,
                    0.9999,
                    0.0,
                    step=0.0001,
                    label=i18n("Generator EMA Decay"),
                    info=i18n(
                        "Saves inference models from a running average of the generator weights, so quality changes less between epochs. Higher values average over more steps. 0 saves the raw weights."
                    ),
                    interactive=True,
                )
            with gr.Row():
                learning_rate = gr.Number(
                    value=0.0,
                    minimum=0.0,
                    label=i18n("Learning Rate Override"),
                    info=i18n(
                        "Starting learning rate for the generator (e.g. 0.0002). 0 uses the config default."
                    ),
                    interactive=True,
                )
                d_lr_ratio = gr.Slider(
                    0.1,
                    2.0,
                    1.0,
                    step=0.05,
                    label=i18n("Discriminator LR Ratio"),
                    info=i18n(
                        "Discriminator learning rate relative to the generator. Lower values (e.g. 0.5) help prevent discriminator overpowering at large batch sizes."
                    ),
                    interactive=True,
                )
                grad_clip_norm = gr.Number(
                    value=0.0,
                    minimum=0.0,
                    label=i18n("Gradient Clip Norm"),
                    info=i18n(
                        "Clips generator and discriminator global gradient norms to prevent spikes and NaN updates. 0 disables clipping."
                    ),
                    interactive=True,
                )
            with gr.Row():
                grad_accum_steps = gr.Slider(
                    1,
                    64,
                    1,
                    step=1,
                    label=i18n("Gradient Accumulation Steps"),
                    info=i18n(
                        "Accumulates this many micro-batches per optimizer step, skipping intermediate DDP gradient syncs to improve multi-device scaling."
                    ),
                    interactive=True,
                )
                ddp_reduce_dtype = gr.Radio(
                    label=i18n("DDP Gradient Precision"),
                    info=i18n(
                        "Gradient communication precision for multi-device training. Auto uses BF16 on TPU and Ampere+ GPUs during mixed-precision runs."
                    ),
                    choices=(
                        ["auto", "bf16", "fp32"]
                        if tpu_host
                        else ["auto", "bf16", "fp16", "fp32"]
                    ),
                    value="auto",
                    interactive=True,
                )
            with gr.Accordion(
                i18n("Linux CUDA / TPU performance"), open=False, visible=sys.platform.startswith("linux")
            ):
                torch_compile = gr.Radio(
                    label=i18n("Selective torch.compile"),
                    choices=[
                        (i18n("Off"), "off"),
                        (i18n("Vocoder decoder"), "decoder"),
                        (i18n("Discriminator"), "discriminator"),
                        (i18n("Both"), "both"),
                    ],
                    value="off",
                    info=i18n(
                        "Compiles fixed-length audio operations (TorchInductor on Linux CUDA, TorchTPU on Linux TPU). The first steps can take several minutes."
                    ),
                )
                cuda_graphs = gr.Checkbox(
                    label=i18n("CUDA Graphs"),
                    value=False,
                    visible=not tpu_host,
                    interactive=False,
                    info=i18n("Requests lower launch overhead for compiled modules. Can increase VRAM usage."),
                )
                torch_compile.change(
                    fn=lambda target, selected_device: gr.Checkbox(
                        interactive=(target != "off" and not _targets_tpu(selected_device)),
                        value=False,
                        visible=not _targets_tpu(selected_device),
                    ),
                    inputs=[torch_compile, gpu],
                    outputs=cuda_graphs,
                    queue=False,
                )
                with gr.Row():
                    pad_to_frames = gr.Dropdown(
                        label=i18n("Pad to a multiple of frames"),
                        choices=[0, 8, 16, 32, 64, 128],
                        value=DEFAULT_TPU_PAD_TO_FRAMES if tpu_host else 0,
                        info=i18n("Use fewer input shapes at the cost of extra padding. 0 disables padding alignment on GPU (TPU defaults to 128)."),
                    )
                    cudnn_benchmark = gr.Checkbox(
                        label=i18n("cuDNN autotuning"),
                        value=False,
                        visible=not tpu_host,
                        info=i18n("Tests convolution algorithms for each new shape. Works best with repeated shapes."),
                    )
                    allow_tf32 = gr.Checkbox(
                        label=i18n("Allow TF32"),
                        value=False,
                        visible=not tpu_host,
                        info=i18n("Uses reduced precision for eligible FP32 operations on Ampere and newer GPUs."),
                    )
                with gr.Row():
                    ddp_autotune = gr.Checkbox(
                        label=i18n("Tune DDP bucket size"),
                        value=False,
                        visible=not tpu_host,
                        info=i18n("Runs short multi-GPU trials before training and uses the fastest bucket size."),
                    )
                    nccl_diagnostics = gr.Checkbox(
                        label=i18n("NCCL diagnostics"),
                        value=False,
                        visible=not tpu_host,
                        info=i18n("Prints GPU topology and communication details to the training console."),
                    )
            with gr.Row():
                custom_pretrained = gr.Checkbox(
                    label=i18n("Custom Pretrained"),
                    info=i18n(
                        "Utilizing custom pretrained models can lead to superior results, as selecting the most suitable pretrained models tailored to the specific use case can significantly enhance performance."
                    ),
                    value=False,
                    interactive=True,
                )
            with gr.Row():
                with gr.Column(visible=False) as pretrained_custom_settings:
                    with gr.Accordion(i18n("Pretrained Custom Settings")):
                        upload_pretrained = gr.File(
                            label=i18n("Upload Pretrained Model"),
                            type="filepath",
                            interactive=True,
                        )
                        refresh_custom_pretaineds_button = gr.Button(
                            i18n("Refresh Custom Pretraineds")
                        )
                        g_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained G"),
                            info=i18n(
                                "Select the custom pretrained model for the generator, or leave empty to initialize a fresh generator."
                            ),
                            choices=sorted(pretraineds_list_g),
                            value=None,
                            interactive=True,
                            allow_custom_value=True,
                        )
                        d_pretrained_path = gr.Dropdown(
                            label=i18n("Custom Pretrained D"),
                            info=i18n(
                                "Select the custom pretrained model for the discriminator, or leave empty to initialize a fresh discriminator."
                            ),
                            choices=sorted(pretraineds_list_d),
                            value=None,
                            interactive=True,
                            allow_custom_value=True,
                        )

            index_algorithm = gr.Radio(
                label=i18n("Index Algorithm"),
                info=i18n(
                    "KMeans is a clustering algorithm that divides the dataset into K clusters. This setting is particularly useful for large datasets."
                ),
                choices=["Auto", "Faiss", "KMeans"],
                value="Auto",
                interactive=True,
            )

        def start_training(*args):
            (
                *arguments,
                warmup,
                decay_steps,
                batch_seconds,
                ema,
                schedule,
                final_ratio,
                reset,
                lr_override,
                d_ratio,
                clip_norm,
                grad_accum,
                reduce_dtype,
                compile_target,
                use_graphs,
                tf32,
                tune_cudnn,
                padding,
                tune_ddp,
                diagnostics,
                use_v3_disc,
                use_multiscale_mel,
                chips,
            ) = args
            message = start_train_script(
                *arguments,
                warmup_steps=warmup,
                lr_decay_steps=decay_steps,
                max_batch_seconds=batch_seconds,
                ema_decay=ema,
                lr_schedule=schedule,
                lr_final_ratio=final_ratio,
                reset_optimizer=reset,
                ddp_reduce_dtype=reduce_dtype,
                grad_accum_steps=grad_accum,
                torch_compile=compile_target,
                cuda_graphs=use_graphs and compile_target != "off",
                allow_tf32=tf32,
                cudnn_benchmark=tune_cudnn,
                pad_to_frames=padding,
                ddp_autotune=tune_ddp,
                nccl_diagnostics=diagnostics,
                learning_rate=lr_override if lr_override and lr_override > 0 else None,
                d_lr_ratio=None if d_ratio == 1.0 else d_ratio,
                grad_clip_norm=clip_norm if clip_norm is not None else 0.0,
                v3_discriminator=use_v3_disc,
                multiscale_mel_loss=use_multiscale_mel,
                tpu_chips=int(chips or 1),
            )
            gr.Info(message)
            return training_ui_state(args[0])

        def training_ui_state(selected_model):
            state = get_train_state(selected_model)
            status = state.get("status", "idle")
            message = state.get("message", "Training is idle.")
            is_running = status == "running"
            is_paused = status == "paused"
            is_active = status in {"running", "paused", "stopping", "finalizing"}
            can_stop = status in {"running", "paused", "stopping"}

            if status == "idle":
                display_message = "Training is idle"
            elif status == "running":
                display_message = "Training is running"
            elif status == "paused":
                display_message = "Training paused"
            elif status == "stopped":
                display_message = "Training stopped"
            else:
                display_message = message

            return (
                gr.update(visible=not is_active),
                gr.update(visible=is_running),
                gr.update(visible=is_paused),
                gr.update(visible=can_stop),
                display_message,
            )

        def training_tick(selected_model):
            status = get_train_state(selected_model).get("status", "idle")
            active = status in {"running", "paused", "stopping", "finalizing"}
            return (*training_ui_state(selected_model), gr.Timer(active=active))

        def control_training(action, selected_model):
            message = action(selected_model)
            gr.Info(message)
            return training_ui_state(selected_model)

        training_status_info = gr.Textbox(
            label=i18n("Training Status"),
            value=i18n("Training is idle"),
            max_lines=2,
            interactive=False,
        )

        with gr.Row():
            train_button = gr.Button(i18n("Start Training"), variant="primary")

            pause_train_button = gr.Button(i18n("Pause Training"), visible=False)
            resume_train_button = gr.Button(
                i18n("Resume Training"), visible=False, variant="primary"
            )
            stop_train_button = gr.Button(
                i18n("Stop Training"), visible=False, variant="stop"
            )

            index_button = gr.Button(i18n("Generate Index"))
            index_button.click(
                fn=_index_with_toast,
                inputs=[model_name, index_algorithm],
                outputs=[],
            )

    training_status_timer = gr.Timer(value=2.0, active=True)

    # Export Model section
    with gr.Accordion(i18n("Export Model"), open=False):
        if os.getenv("COLAB_RELEASE_TAG"):
            gr.Markdown(
                i18n(
                    "The 'Upload' button packages the model into a .zip file and saves it to the ApplioExported folder in your Google Drive."
                )
            )
        with gr.Row():
            with gr.Column():
                pth_file_export = gr.File(
                    label=i18n("Exported Pth file"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                pth_dropdown_export = gr.Dropdown(
                    label=i18n("Pth file"),
                    info=i18n("Select the pth file to be exported"),
                    choices=get_pth_list(),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
            with gr.Column():
                index_file_export = gr.File(
                    label=i18n("Exported Index File"),
                    type="filepath",
                    value=None,
                    interactive=False,
                )
                index_dropdown_export = gr.Dropdown(
                    label=i18n("Index File"),
                    info=i18n("Select the index file to be exported"),
                    choices=get_index_list(),
                    value=None,
                    interactive=True,
                    allow_custom_value=True,
                )
        with gr.Row():
            with gr.Column():
                refresh_export = gr.Button(i18n("Refresh"))
                if os.getenv("COLAB_RELEASE_TAG"):
                    upload_exported = gr.Button(i18n("Upload"))
                    upload_exported.click(
                        fn=upload_to_google_drive,
                        inputs=[pth_dropdown_export, index_dropdown_export, model_name],
                        outputs=[],
                    )

            def toggle_visible(checkbox):
                return gr.update(visible=checkbox)

            def toggle_pretrained(pretrained, custom_pretrained):
                if not custom_pretrained:
                    return gr.update(visible=pretrained), gr.update(visible=False)
                else:
                    return gr.update(visible=pretrained), gr.update(visible=pretrained)

            def toggle_version(version, selected_device):
                use_tpu = _targets_tpu(selected_device)
                if version == "v1":
                    return (
                        gr.update(
                            choices=["40000"], value="40000", visible=False
                        ),
                        gr.update(
                            choices=["HiFi-GAN"],
                            value="HiFi-GAN",
                            interactive=False,
                            visible=False,
                        ),
                        gr.update(
                            choices=["contentvec"],
                            value="contentvec",
                            interactive=False,
                        ),
                    )
                return (
                    gr.update(
                        choices=["22000", "32000", "40000", "48000"],
                        value="40000",
                        visible=True,
                    ),
                    gr.update(
                        choices=["HiFi-GAN", "RefineGAN"],
                        value="HiFi-GAN",
                        interactive=True,
                        visible=True,
                    ),
                    gr.update(
                        choices=["contentvec"] if use_tpu else ["contentvec", "spin-v2"],
                        value="contentvec",
                        interactive=not use_tpu,
                    ),
                )

            def toggle_device(selected_device, version, compile_target):
                use_tpu = _targets_tpu(selected_device)
                return (
                    gr.update(
                        visible=use_tpu and detected_tpu_chips > 1,
                        value=1,
                    ),
                    gr.update(
                        choices=["rmvpe"] if use_tpu else ["swift", "rmvpe"],
                        value="rmvpe",
                    ),
                    gr.update(
                        choices=(
                            ["contentvec"]
                            if (use_tpu or version == "v1")
                            else ["contentvec", "spin-v2"]
                        ),
                        value="contentvec",
                        interactive=not (use_tpu or version == "v1"),
                    ),
                    gr.update(visible=not use_tpu, value=False),
                    gr.update(
                        choices=(
                            ["auto", "bf16", "fp32"]
                            if use_tpu
                            else ["auto", "bf16", "fp16", "fp32"]
                        ),
                        value="auto",
                    ),
                    gr.update(
                        visible=not use_tpu,
                        interactive=(not use_tpu and compile_target != "off"),
                        value=False,
                    ),
                    gr.update(
                        value=DEFAULT_TPU_PAD_TO_FRAMES if use_tpu else 0,
                    ),
                    gr.update(visible=not use_tpu, value=False),
                    gr.update(visible=not use_tpu, value=False),
                    gr.update(visible=not use_tpu, value=False),
                    gr.update(visible=not use_tpu, value=False),
                )

            def toggle_vocoder(vocoder):
                if vocoder == "HiFi-GAN":
                    return (
                        {
                            "choices": ["22000", "32000", "40000", "48000"],
                            "__type__": "update",
                            "value": "40000",
                        },
                        gr.update(value=False),
                        gr.update(value=False),
                    )
                else:
                    return (
                        {
                            "choices": ["22000", "24000", "32000"],
                            "__type__": "update",
                            "value": "32000",
                        },
                        gr.update(value=True),
                        gr.update(value=True),
                    )

            def update_slider_visibility(noise_reduction):
                return gr.update(visible=noise_reduction)

            def toggle_lr_schedule(schedule):
                cosine = schedule == "Cosine"
                return gr.update(visible=not cosine), gr.update(visible=cosine)

            def update_truncate_silence_visibility(
                cut_method, truncate_enabled
            ):
                simple_selected = cut_method == "Simple"
                settings_visible = simple_selected and truncate_enabled
                return (
                    gr.update(visible=simple_selected),
                    gr.update(visible=settings_visible),
                    gr.update(visible=settings_visible),
                    gr.update(visible=settings_visible),
                )

            def update_truncate_controls_visibility(
                truncate_enabled, cut_method
            ):
                visible = truncate_enabled and cut_method == "Simple"
                return (
                    gr.update(visible=visible),
                    gr.update(visible=visible),
                    gr.update(visible=visible),
                )

            noise_reduction.change(
                fn=update_slider_visibility,
                inputs=noise_reduction,
                outputs=clean_strength,
            )
            lr_schedule.change(
                fn=toggle_lr_schedule,
                inputs=[lr_schedule],
                outputs=[lr_decay_steps, lr_final_ratio],
            )
            cut_preprocess.change(
                fn=update_truncate_silence_visibility,
                inputs=[
                    cut_preprocess,
                    truncate_silence_enabled,
                ],
                outputs=[
                    truncate_silence_enabled,
                    truncate_silence_threshold_db,
                    truncate_silence_minimum_seconds,
                    truncate_silence_to_seconds,
                ],
            )
            truncate_silence_enabled.change(
                fn=update_truncate_controls_visibility,
                inputs=[
                    truncate_silence_enabled,
                    cut_preprocess,
                ],
                outputs=[
                    truncate_silence_threshold_db,
                    truncate_silence_minimum_seconds,
                    truncate_silence_to_seconds,
                ],
            )
            model_version.change(
                fn=toggle_version,
                inputs=[model_version, gpu],
                outputs=[sampling_rate, vocoder, embedder_model],
            )
            gpu.change(
                fn=toggle_device,
                inputs=[gpu, model_version, torch_compile],
                outputs=[
                    tpu_chips,
                    f0_method,
                    embedder_model,
                    cache_dataset_in_gpu,
                    ddp_reduce_dtype,
                    cuda_graphs,
                    pad_to_frames,
                    cudnn_benchmark,
                    allow_tf32,
                    ddp_autotune,
                    nccl_diagnostics,
                ],
                queue=False,
            )
            vocoder.change(
                fn=toggle_vocoder,
                inputs=[vocoder],
                outputs=[sampling_rate, v3_discriminator, multiscale_mel_loss],
            )
            refresh.click(
                fn=refresh_models_and_datasets,
                inputs=[],
                outputs=[model_name, dataset_path],
            )
            dataset_creator.change(
                fn=toggle_visible,
                inputs=[dataset_creator],
                outputs=[dataset_creator_settings],
            )
            upload_audio_dataset.upload(
                fn=save_drop_dataset_audio,
                inputs=[upload_audio_dataset, dataset_name],
                outputs=[upload_audio_dataset, dataset_path],
            )
            pretrained.change(
                fn=toggle_pretrained,
                inputs=[pretrained, custom_pretrained],
                outputs=[custom_pretrained, pretrained_custom_settings],
            )
            custom_pretrained.change(
                fn=toggle_visible,
                inputs=[custom_pretrained],
                outputs=[pretrained_custom_settings],
            )
            refresh_custom_pretaineds_button.click(
                fn=refresh_custom_pretraineds,
                inputs=[],
                outputs=[g_pretrained_path, d_pretrained_path],
            )
            upload_pretrained.upload(
                fn=save_drop_model,
                inputs=[upload_pretrained],
                outputs=[upload_pretrained],
            )
            training_outputs = [
                train_button,
                pause_train_button,
                resume_train_button,
                stop_train_button,
                training_status_info,
            ]

            wake_training_timer = dict(
                fn=lambda: gr.Timer(active=True),
                outputs=[training_status_timer],
                queue=False,
                show_progress="hidden",
            )
            train_button.click(
                fn=start_training,
                inputs=[
                    model_name,
                    save_only_latest,
                    save_every_weights,
                    total_steps,
                    sampling_rate,
                    batch_size,
                    gpu,
                    pretrained,
                    cleanup,
                    index_algorithm,
                    cache_dataset_in_gpu,
                    custom_pretrained,
                    g_pretrained_path,
                    d_pretrained_path,
                    vocoder,
                    checkpointing,
                    shutdown_check,
                    save_every_steps,
                    model_version,
                    warmup_steps,
                    lr_decay_steps,
                    max_batch_seconds,
                    ema_decay,
                    lr_schedule,
                    lr_final_ratio,
                    reset_optimizer,
                    learning_rate,
                    d_lr_ratio,
                    grad_clip_norm,
                    grad_accum_steps,
                    ddp_reduce_dtype,
                    torch_compile,
                    cuda_graphs,
                    allow_tf32,
                    cudnn_benchmark,
                    pad_to_frames,
                    ddp_autotune,
                    nccl_diagnostics,
                    v3_discriminator,
                    multiscale_mel_loss,
                    tpu_chips,
                ],
                outputs=training_outputs,
            ).then(**wake_training_timer)

            pause_train_button.click(
                fn=lambda selected_model: control_training(pause_train, selected_model),
                inputs=[model_name],
                outputs=training_outputs,
            ).then(**wake_training_timer)
            resume_train_button.click(
                fn=lambda selected_model: control_training(resume_train, selected_model),
                inputs=[model_name],
                outputs=training_outputs,
            ).then(**wake_training_timer)
            stop_train_button.click(
                fn=lambda selected_model: control_training(stop_train, selected_model),
                inputs=[model_name],
                outputs=training_outputs,
            ).then(**wake_training_timer)

            training_status_timer.tick(
                fn=training_tick,
                inputs=[model_name],
                outputs=[*training_outputs, training_status_timer],
                queue=False,
                show_progress="hidden",
            )
            model_name.change(**wake_training_timer)
            pth_dropdown_export.change(
                fn=export_pth,
                inputs=[pth_dropdown_export],
                outputs=[pth_file_export],
            )
            index_dropdown_export.change(
                fn=export_index,
                inputs=[index_dropdown_export],
                outputs=[index_file_export],
            )
            refresh_export.click(
                fn=refresh_pth_and_index_list,
                inputs=[],
                outputs=[pth_dropdown_export, index_dropdown_export],
            )
