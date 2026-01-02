from controllers.chat import chat_fn, stop_fn, reset_on_quit
from views.chat import build_gradio_app
from utils import get_config

config = get_config()

SERVER_PORT = config["server_port"]
CSS_PATH = config["css_path"]

app = build_gradio_app(chat_fn, stop_fn, reset_on_quit)

app.launch(
    server_port=SERVER_PORT,
    css_paths=CSS_PATH
)