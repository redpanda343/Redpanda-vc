#!/usr/bin/env bash
set -euo pipefail

echo "Welcome to the Redpanda-VC Installer!"
echo

INSTALL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="$INSTALL_DIR/env"
PYTHON_VERSION="3.13"
TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"

start_time=$SECONDS

error() {
    echo
    echo "An error occurred during installation. Please check the output above for details."
    exit 1
}
trap error ERR

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    for candidate in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
        if [ -x "$candidate" ]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

install_uv() {
    if UV_BIN="$(find_uv)"; then
        echo "Using uv at $UV_BIN"
        echo
        return 0
    fi

    echo "uv not found. Installing standalone uv..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        echo "Neither curl nor wget is available. Please install one of them and try again."
        exit 1
    fi

    if ! UV_BIN="$(find_uv)"; then
        echo "uv was installed, but the uv binary could not be located."
        exit 1
    fi
    echo "uv installation complete ($UV_BIN)."
    echo
}

create_venv() {
    if [ -x "$ENV_DIR/bin/python" ] && [ -f "$ENV_DIR/pyvenv.cfg" ]; then
        echo "Existing virtual environment found at $ENV_DIR. Reusing it..."
        echo
        return 0
    fi

    if [ -d "$ENV_DIR" ]; then
        echo "Replacing legacy or incomplete environment at $ENV_DIR..."
        "$UV_BIN" venv --python "$PYTHON_VERSION" --clear "$ENV_DIR"
    else
        echo "Creating Python $PYTHON_VERSION virtual environment at $ENV_DIR..."
        "$UV_BIN" venv --python "$PYTHON_VERSION" "$ENV_DIR"
    fi
    echo "Virtual environment ready."
    echo
}

install_dependencies() {
    echo "Installing dependencies (PyTorch backend: $TORCH_BACKEND)..."
    "$UV_BIN" pip install \
        --python "$ENV_DIR/bin/python" \
        --torch-backend="$TORCH_BACKEND" \
        -r "$INSTALL_DIR/requirements.txt"
    "$UV_BIN" pip install \
        --python "$ENV_DIR/bin/python" \
        --no-deps \
        swift-f0==0.3.0
    echo "Dependencies installation complete."
    echo
}

check_system_deps() {
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo "Warning: ffmpeg was not found in PATH. Install ffmpeg via your system package manager if audio loading fails."
    fi
    if [ "$(uname -s)" = "Linux" ] && command -v ldconfig >/dev/null 2>&1; then
        if ! ldconfig -p 2>/dev/null | grep "libportaudio" >/dev/null; then
            echo "Warning: libportaudio2 was not detected. Realtime voice conversion (sounddevice) requires PortAudio (e.g. 'sudo apt install libportaudio2')."
        fi
    fi
}

install_uv
create_venv
install_dependencies
check_system_deps

elapsed=$((SECONDS - start_time))
printf 'Installation time: %d hours, %d minutes, %d seconds.\n\n' \
    $((elapsed / 3600)) $(((elapsed % 3600) / 60)) $((elapsed % 60))

echo "Redpanda-VC has been installed successfully!"
echo "To start the WebUI, run './run-applio.sh'."
echo
