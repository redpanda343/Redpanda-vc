# Make sure the config file exists
import os
import shutil
import sys


if __name__ == "__main__":
    from shared.updater import update_and_restart

    update_and_restart(__file__, "WebUI")


# We need the CWD for finding the config file, but while we're at it, add it to sys.path
now_dir = os.getcwd()
sys.path.append(now_dir)

from shared.platform import migrate_models_folder

migrate_models_folder(now_dir)

# TODO: This path is regenerated all over the place in Applio
# should probably be in a static module for everything to reference
CONFIG_PATH = os.path.join(now_dir, "assets", "config.json")

# The base config file to start from
CONFIG_TEMPLATE_PATH = os.path.join(now_dir, "assets", "config_template.json")

if not os.path.exists(CONFIG_PATH):
    print("Config file not found. Creating fresh from template.")
    shutil.copy(CONFIG_TEMPLATE_PATH, CONFIG_PATH)

# Plataform config
from shared.platform import platform_config

platform_config()

import argparse
import logging

import gradio as gr

DEFAULT_SERVER_NAME = "127.0.0.1"
DEFAULT_PORT = 6969
MAX_PORT_ATTEMPTS = 10

_ARG_PARSER = argparse.ArgumentParser(
    description="Applio Web UI",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)
_ARG_PARSER.add_argument(
    "--port", type=int, default=DEFAULT_PORT, help="Server port (default: %(default)s)"
)
_ARG_PARSER.add_argument(
    "--server-name",
    type=str,
    default=DEFAULT_SERVER_NAME,
    help="Server hostname (default: %(default)s)",
)
_ARG_PARSER.add_argument(
    "--share", action="store_true", help="Create a public Gradio share link"
)
_ARG_PARSER.add_argument(
    "--open", action="store_true", help="Open the browser automatically"
)
_args, _ = _ARG_PARSER.parse_known_args()
_has_share = _args.share
_has_open = _args.open

# Set up logging
logging.getLogger("httpx").setLevel(logging.WARNING)

# Suppress ConnectionResetError on Windows when a remote peer forcibly closes the
# connection during asyncio shutdown (WinError 10054 / ProactorBasePipeTransport).
if sys.platform == "win32":
    import asyncio.proactor_events as _pe

    _orig_ccl = _pe._ProactorBasePipeTransport._call_connection_lost

    def _ccl_patched(self, exc):
        try:
            _orig_ccl(self, exc)
        except ConnectionResetError:
            pass

    _pe._ProactorBasePipeTransport._call_connection_lost = _ccl_patched

# Fix Gradio NoneType error when entering an invalid value
gr.Number.preprocess = lambda self, payload: (
    None
    if payload is None
    or (self.minimum is not None and payload < self.minimum)
    or (self.maximum is not None and payload > self.maximum)
    else self.round_to_precision(payload, self.precision)
)

# detect gradio
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6

# Zluda hijack
import shared.zluda

# Import Tabs
from tabs.inference.inference import inference_tab
from tabs.train.train import train_tab
from tabs.settings.settings import settings_tab
from tabs.tensorboard.tensorboard import tensorboard_tab

# Run prerequisites
from core import run_prerequisites_script

run_prerequisites_script(
    pretraineds_hifigan=True,
    models=True,
    exe=True,
)

# Initialize i18n
from assets.i18n.i18n import I18nAuto

i18n = I18nAuto()

# Check installation
import assets.installation_checker as installation_checker

installation_checker.check_installation()

# Load theme
import assets.themes.loadThemes as loadThemes

my_applio = loadThemes.load_theme()

APP_CSS = """
footer { display: none !important; }
body {
    background: #181114 !important;
}
.gradio-container {
    width: 100% !important;
    max-width: 1420px !important;
    margin: 0 auto !important;
    padding: 0 28px 44px !important;
    box-sizing: border-box;
    background: transparent !important;
}
gradio-app > .gradio-container {
    width: 100% !important;
    max-width: 1420px !important;
    margin: 0 auto !important;
}
#applio-header {
    position: relative;
    overflow: hidden;
    align-items: center;
    min-height: 250px;
    margin: 26px 0 20px;
    padding: 28px 38px 24px 42px;
    border: 1px solid rgba(203, 161, 116, 0.28);
    border-radius: 20px;
    background: #291a1e;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.24);
}
#applio-header::before {
    display: none;
}
#applio-intro {
    z-index: 1;
    gap: 10px;
}
#applio-title h2 {
    margin: 0 !important;
    color: #fff3df !important;
    font-size: clamp(2.4rem, 5vw, 4rem) !important;
    font-weight: 800 !important;
    letter-spacing: -0.06em;
}
#applio-title h2::after {
    content: "";
    display: block;
    width: 48px;
    height: 3px;
    margin-top: 12px;
    border-radius: 2px;
    background: #c96f45;
}
#applio-description {
    max-width: 620px;
}
#applio-description p {
    margin: 0 !important;
    color: #eadcca !important;
    font-size: 1.03rem !important;
    line-height: 1.65 !important;
}
#applio-support {
    margin-top: 6px;
}
#applio-support .rp-header-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
}
#applio-support .rp-header-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 15px;
    border-radius: 9px;
    font-size: 0.94rem;
    font-weight: 600;
    line-height: 1.2;
    text-decoration: none !important;
    transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
}
#applio-support .rp-header-btn svg {
    width: 17px;
    height: 17px;
    flex-shrink: 0;
}
#applio-support .rp-kofi-btn {
    border: 1px solid #e6a16d;
    color: #fffaf3 !important;
    background: #c96f45;
    box-shadow: 0 4px 14px rgba(201, 111, 69, 0.26);
}
#applio-support .rp-kofi-btn:hover {
    border-color: #f4be91;
    background: #d88458;
    transform: translateY(-1px);
}
#applio-support .rp-github-btn {
    border: 1px solid rgba(199, 134, 134, 0.36);
    color: #e0aaa2 !important;
    background: rgba(31, 18, 21, 0.62);
}
#applio-support .rp-github-btn:hover {
    border-color: rgba(232, 184, 173, 0.72);
    background: rgba(199, 134, 134, 0.12);
    transform: translateY(-1px);
}
#applio-support .rp-kofi-note {
    max-width: 640px;
    margin: 12px 0 0 !important;
    padding: 10px 14px;
    border: 1px solid rgba(203, 161, 116, 0.22);
    border-left: 3px solid #c96f45;
    border-radius: 10px;
    background: rgba(201, 111, 69, 0.09);
    color: #e8d8c5 !important;
    font-size: 0.9rem !important;
    line-height: 1.55 !important;
}
#applio-support .rp-kofi-note strong {
    color: #fff3df !important;
}
#applio-support .rp-kofi-note a {
    color: #f2b487 !important;
    font-weight: 600;
    text-decoration: underline;
    text-underline-offset: 2px;
}
#applio-support .rp-kofi-note a:hover {
    color: #ffd5b3 !important;
}
#applio-mascot {
    z-index: 1;
    align-self: stretch;
    min-width: 190px !important;
    max-width: 260px !important;
    margin: -12px 12px -16px 0;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
#applio-mascot > div,
#applio-mascot .image-container {
    height: 100% !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
#applio-mascot img {
    width: 100% !important;
    height: 250px !important;
    object-fit: contain !important;
    filter: drop-shadow(0 10px 12px rgba(0, 0, 0, 0.28));
}
#main-tabs > .tab-nav {
    gap: 7px;
    padding: 7px;
    border: 1px solid rgba(196, 174, 150, 0.14);
    border-radius: 12px;
    background: rgba(34, 23, 27, 0.94);
}
#main-tabs > .tab-nav button {
    border: 0 !important;
    border-radius: 8px !important;
    color: #e0d1c0 !important;
    font-weight: 600 !important;
}
#main-tabs > .tab-nav button:hover {
    color: #f7ead7 !important;
    background: rgba(199, 134, 134, 0.1) !important;
}
#main-tabs > .tab-nav button.selected {
    color: #ffffff !important;
    background: #8f4650 !important;
}
#main-tabs > .tabitem {
    padding-top: 24px;
}
#main-tabs .gr-panel,
#main-tabs .gr-form {
    border-color: #66434a !important;
    background: #291b1f !important;
}
#main-tabs .gr-box {
    background: transparent !important;
    border-color: #5f3d44 !important;
}
#main-tabs .block-label,
#main-tabs .block-title {
    border-color: rgba(201, 121, 77, 0.4) !important;
    border-radius: 6px !important;
    color: #f7ead7 !important;
    background: #3d282e !important;
}
#main-tabs input,
#main-tabs textarea,
#main-tabs select {
    color: #fff4e8 !important;
    background: #211619 !important;
    border-color: #76505a !important;
}
#main-tabs input:focus,
#main-tabs textarea:focus,
#main-tabs select:focus {
    border-color: #c9794d !important;
    box-shadow: none !important;
}
#main-tabs .gr-accordion {
    border-color: #66434a !important;
    background: #291b1f !important;
}
#main-tabs .gr-accordion > .label-wrap {
    color: #f1e6d6 !important;
}
#main-tabs .upload-container {
    border-color: rgba(230, 161, 109, 0.68) !important;
    background: #291b1f !important;
}
#main-tabs .upload-container,
#main-tabs .upload-container *,
#main-tabs .gr-file-upload,
#main-tabs .gr-file-upload * {
    color: #fff4e8 !important;
}
#main-tabs .upload-container svg,
#main-tabs .gr-file-upload svg {
    color: #e8b86d !important;
    stroke: #e8b86d !important;
}
#main-tabs .upload-container .block-label,
#main-tabs .upload-container .block-label *,
#main-tabs .gr-file-upload .block-label,
#main-tabs .gr-file-upload .block-label * {
    color: #f7ead7 !important;
}
#main-tabs .upload-container .wrap,
#main-tabs .gr-file-upload .wrap {
    background: transparent !important;
}
#main-tabs .upload-container .or,
#main-tabs .gr-file-upload .or {
    color: #e0d1c0 !important;
}
#main-tabs input[type="range"] {
    accent-color: #c9794d;
}
#main-tabs input[type="checkbox"],
#main-tabs input[type="radio"] {
    width: 18px !important;
    height: 18px !important;
    flex: 0 0 18px !important;
    cursor: pointer;
    background-color: #211619 !important;
    background-position: center !important;
    background-repeat: no-repeat !important;
    background-size: 14px 14px !important;
    border: 1px solid #9a626b !important;
}
#main-tabs input[type="checkbox"] {
    border-radius: 4px !important;
}
#main-tabs input[type="checkbox"]:checked {
    background-color: #c96f45 !important;
    border-color: #e6a16d !important;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 16 16' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M3.5 8.4 6.6 11.3 12.6 4.8' fill='none' stroke='%23fff8ef' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E") !important;
}
#main-tabs input[type="radio"] {
    border-radius: 50% !important;
}
#main-tabs input[type="radio"]:checked {
    background-color: #c96f45 !important;
    border-color: #e6a16d !important;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 16 16' xmlns='http://www.w3.org/2000/svg'%3E%3Ccircle cx='8' cy='8' r='3.25' fill='%23fff8ef'/%3E%3C/svg%3E") !important;
}
#main-tabs input[type="checkbox"]:focus-visible,
#main-tabs input[type="radio"]:focus-visible {
    outline: 2px solid #e6a16d !important;
    outline-offset: 2px;
}
#main-tabs label:has(input[type="checkbox"]:checked) .label-text,
#main-tabs label.selected span {
    color: #fff3df !important;
    font-weight: 600 !important;
}
#main-tabs input[type="checkbox"]:disabled,
#main-tabs input[type="radio"]:disabled {
    cursor: not-allowed;
    opacity: 0.5;
}
#main-tabs .tabitem .tab-nav button {
    color: #e0d1c0 !important;
}
#main-tabs .tabitem .tab-nav button:hover {
    color: #f7ead7 !important;
}
#main-tabs .tabitem .tab-nav button.selected {
    color: #e0aaa2 !important;
    border-bottom-color: #c78686 !important;
}
#normalization-db [data-normalization-off="true"],
#normalization-db-batch [data-normalization-off="true"] {
    position: relative;
}
#normalization-db [data-normalization-off="true"] [data-testid="number-input"],
#normalization-db-batch [data-normalization-off="true"] [data-testid="number-input"] {
    color: transparent !important;
    caret-color: transparent !important;
}
#normalization-db [data-normalization-off="true"]::before,
#normalization-db-batch [data-normalization-off="true"]::before {
    content: "Off";
    position: absolute;
    z-index: 1;
    top: 50%;
    left: 9px;
    color: #fff3df;
    font-size: 0.875rem;
    pointer-events: none;
    transform: translateY(-50%);
}
@media (max-width: 720px) {
    .gradio-container { padding: 0 14px 28px !important; }
    #applio-header { min-height: 0; padding: 24px 20px 22px; }
    #applio-mascot { display: none; }
    #main-tabs > .tab-nav { overflow-x: auto; }
}
"""

APP_JS = """
let favicon = document.querySelector("link[rel~='icon']");
if (!favicon) {
    favicon = document.createElement("link");
    favicon.rel = "icon";
    document.head.appendChild(favicon);
}
favicon.type = "image/x-icon";
favicon.href = "favicon.ico?v=red-panda-ico-1";

const updateNormalizationLabels = () => {
    document.querySelectorAll("#normalization-db, #normalization-db-batch").forEach((root) => {
        const label = root.querySelector("[data-testid='min-value']");
        const range = root.querySelector("[data-testid='range-input']");
        const number = root.querySelector("[data-testid='number-input']");
        const container = number?.parentElement;
        if (label && label.textContent !== "Off") label.textContent = "Off";
        if (!range || !number || !container) return;
        const sync = () => {
            const off = Number(range.value) === Number(range.min);
            container.dataset.normalizationOff = String(off);
            if (off) range.setAttribute("aria-valuetext", "Off");
            else range.removeAttribute("aria-valuetext");
        };
        sync();
        if (range.dataset.normalizationBound !== "true") {
            range.dataset.normalizationBound = "true";
            range.addEventListener("input", () => requestAnimationFrame(sync));
            number.addEventListener("input", () => requestAnimationFrame(sync));
        }
    });
};
updateNormalizationLabels();
new MutationObserver(updateNormalizationLabels).observe(document.body, {
    childList: true,
    subtree: true
});
"""

# Define Gradio interface
with gr.Blocks(
    title="redpanda-vc",
    **(
        {
            "theme": my_applio,
            "css": APP_CSS,
        }
        if not GRADIO_6
        else {}
    ),
) as Applio:
    with gr.Row(elem_id="applio-header"):
        with gr.Column(elem_id="applio-intro", scale=5):
            gr.Markdown("## redpanda-vc", elem_id="applio-title")
            gr.Markdown(
                i18n(
                    "A fork of Applio focused on improving RVC voice quality, powered by a custom pretrained model unique to Redpanda-VC."
                ),
                elem_id="applio-description",
            )
            gr.HTML(
                value=(
                    '<div class="rp-header-actions">'
                    '<a class="rp-header-btn rp-kofi-btn" href="https://ko-fi.com/lyery" '
                    'target="_blank" rel="noopener noreferrer">'
                    '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true">'
                    '<path d="M5 6.5h10.5a1 1 0 0 1 1 1v6.2a5.3 5.3 0 0 1-5.3 5.3H9.3A5.3 5.3 0 0 1 4 13.7V7.5a1 1 0 0 1 1-1Z" '
                    'stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/>'
                    '<path d="M16.5 8.5h1.9a2.6 2.6 0 0 1 0 5.2h-1.9" '
                    'stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>'
                    '<path d="M10.25 15.1c-1.7-1.15-2.85-2.16-2.85-3.44a1.75 1.75 0 0 1 2.85-1.36 1.75 1.75 0 0 1 2.85 1.36c0 1.28-1.15 2.29-2.85 3.44Z" '
                    'fill="currentColor"/>'
                    "</svg>"
                    f'<span>{i18n("Support on Ko-fi")}</span>'
                    "</a>"
                    '<a class="rp-header-btn rp-github-btn" href="https://github.com/redpanda343/Redpanda-vc" '
                    'target="_blank" rel="noopener noreferrer">'
                    '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">'
                    '<path d="M12 2C6.48 2 2 6.58 2 12.23c0 4.52 2.87 8.35 6.84 9.7.5.1.68-.22.68-.49 0-.24-.01-1.04-.01-1.88-2.78.62-3.37-1.21-3.37-1.21-.45-1.18-1.11-1.49-1.11-1.49-.91-.64.07-.63.07-.63 1 .07 1.53 1.05 1.53 1.05.9 1.57 2.35 1.12 2.92.86.09-.66.35-1.12.64-1.38-2.22-.26-4.56-1.14-4.56-5.06 0-1.12.39-2.03 1.03-2.75-.1-.26-.45-1.3.1-2.71 0 0 .84-.27 2.75 1.05a9.35 9.35 0 0 1 5 0c1.91-1.32 2.75-1.05 2.75-1.05.55 1.41.2 2.45.1 2.71.64.72 1.03 1.63 1.03 2.75 0 3.93-2.34 4.8-4.57 5.05.36.32.68.94.68 1.9 0 1.37-.01 2.47-.01 2.81 0 .27.18.6.69.49A10.24 10.24 0 0 0 22 12.23C22 6.58 17.52 2 12 2Z"/>'
                    "</svg>"
                    f'<span>{i18n("GitHub")}</span>'
                    "</a>"
                    "</div>"
                    '<p class="rp-kofi-note">'
                    f'<strong>{i18n("Help fund better free RVC pretrains:")}</strong> '
                    + i18n(
                        "Training a brand-new pretrained model from the ground up takes days of paid GPU compute out of pocket, and Redpanda-VC is shared completely free with no paywalls. Every donation on "
                    )
                    + '<a href="https://ko-fi.com/lyery" target="_blank" rel="noopener noreferrer">ko-fi.com/lyery</a>'
                    + i18n(
                        " goes straight toward GPU hours for stronger future pretrains and ongoing quality improvements."
                    )
                    + "</p>"
                ),
                elem_id="applio-support",
            )
        gr.Image(
            value="assets/applio_mascot.png",
            show_label=False,
            buttons=[],
            interactive=False,
            container=False,
            height=250,
            elem_id="applio-mascot",
            scale=2,
        )

    with gr.Tabs(elem_id="main-tabs"):
        with gr.Tab(i18n("Inference")):
            inference_tab()

        with gr.Tab(i18n("Training")):
            train_tab()

        with gr.Tab(i18n("Settings")):
            settings_tab()

        with gr.Tab(i18n("TensorBoard")):
            tensorboard_tab()



def launch_gradio(server_name: str, server_port: int, auth=None) -> None:
    if auth is None:
        from shared.tools.web_auth import build_launch_auth

        auth = build_launch_auth(server_name, _has_share)
    app, local_url, share_url = Applio.launch(
        favicon_path="assets/red_panda_favicon.ico",
        share=_has_share,
        inbrowser=False,
        server_name=server_name,
        server_port=server_port,
        js=APP_JS,
        auth=auth,
        auth_message="Sign in to access this redpanda-vc instance.",
        prevent_thread_lock=True,
        **(
            {
                "theme": my_applio,
                "css": APP_CSS,
            }
            if GRADIO_6
            else {}
        ),
    )
    from shared.tools.realtime_server import register_realtime_routes
    from shared.tools.tensorboard_proxy import register_tensorboard_proxy

    try:
        register_tensorboard_proxy(app)
        register_realtime_routes(app)
        if _has_open:
            import webbrowser

            webbrowser.open(share_url or local_url)
        Applio.block_thread()
    except Exception:
        Applio.close()
        raise


if __name__ == "__main__":
    from shared.tools.web_auth import build_launch_auth

    port = _args.port
    server = _args.server_name
    launch_credentials = build_launch_auth(server, _has_share)

    for _ in range(MAX_PORT_ATTEMPTS):
        try:
            launch_gradio(server, port, launch_credentials)
            break
        except OSError:
            print(
                f"Failed to launch on port {port}, trying again on port {port - 1}..."
            )
            port -= 1
        except Exception as error:
            print(f"An error occurred launching Gradio: {error}")
            break
