import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

import dash
from dash import Dash, Input, Output, State, dcc, html
import plotly.graph_objects as go


@dataclass
class TrainingState:
    epoch: int = 0
    timesteps: int = 0
    total_epochs: int = 0

    losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)

    is_training: bool = False
    should_stop: bool = False
    early_stopped: bool = False

    sample_b64: Optional[str] = None
    noising_b64: Optional[str] = None
    status: str = "Idle"

    model: Optional[object] = None
    schedule: Optional[object] = None

    lock: threading.Lock = field(default_factory=threading.Lock)


INPUT_STYLE = {
    "width": "100%",
    "padding": "4px 6px",
    "margin": "2px 0",
}


def make_loss_figure(losses: List[float], val_losses: List[float]):
    fig = go.Figure()
    if losses:
        fig.add_trace(go.Scatter(y=losses, mode="lines+markers", name="Train"))
    if val_losses:
        fig.add_trace(go.Scatter(y=val_losses, mode="lines+markers", name="Val"))

    fig.update_layout(
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Epoch",
        yaxis_title="Loss",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def make_training_tab():
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Epochs"),
                            dcc.Input(
                                id="epochs-input",
                                type="number",
                                value=20,
                                min=1,
                                step=1,
                                style=INPUT_STYLE,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "120px", "paddingRight": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Batch size"),
                            dcc.Input(
                                id="batch-size-input",
                                type="number",
                                value=128,
                                min=1,
                                step=1,
                                style=INPUT_STYLE,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "120px", "paddingRight": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Learning rate"),
                            dcc.Input(
                                id="lr-input",
                                type="number",
                                value=1e-3,
                                min=1e-6,
                                step=1e-4,
                                style=INPUT_STYLE,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "140px", "paddingRight": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Timesteps"),
                            dcc.Input(
                                id="timesteps-input",
                                type="number",
                                value=300,
                                min=10,
                                step=10,
                                style=INPUT_STYLE,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "140px", "paddingRight": "8px"},
                    ),
                    html.Div(
                        [
                            html.Label("Patience (early stop)"),
                            dcc.Input(
                                id="patience-input",
                                type="number",
                                value=10,
                                min=0,
                                step=1,
                                style=INPUT_STYLE,
                            ),
                        ],
                        style={"flex": "1", "minWidth": "160px"},
                    ),
                ],
                style={
                    "display": "flex",
                    "flexWrap": "wrap",
                    "marginBottom": "10px",
                    "gap": "4px",
                },
            ),
            html.Div(
                [
                    html.Button(
                        "Start training",
                        id="start-training-btn",
                        n_clicks=0,
                        style={"marginRight": "8px"},
                    ),
                    html.Button(
                        "Stop",
                        id="stop-training-btn",
                        n_clicks=0,
                        style={"marginRight": "8px"},
                    ),
                    html.Span(id="status-text"),
                ],
                style={"marginBottom": "10px"},
            ),
            dcc.Interval(
                id="status-interval",
                interval=2000,
                n_intervals=0,
            ),
            html.Div(
                [
                    dcc.Graph(
                        id="loss-graph",
                        style={"height": "400px"},
                        figure=make_loss_figure([], []),
                    )
                ],
                style={"marginBottom": "10px"},
            ),
            html.Div(
                [
                    html.Div("Current samples:", style={"marginBottom": "4px"}),
                    html.Img(
                        id="train-sample-img",
                        src="",
                        style={
                            "maxWidth": "500px",
                            "margin": "0 auto",
                            "display": "block",
                        },
                    ),
                ]
            ),
        ],
        style={"padding": "10px"},
    )


def build_app(
    title: str,
    subtitle: str,
    training_tab,
    checkpoint_dir: Path,
) -> Dash:
    app = dash.Dash(__name__)

    app.layout = html.Div(
        [
            html.H1(title),
            html.P(subtitle, style={"color": "#555"}),
            dcc.Tabs(
                id="tabs",
                value="tab-training",
                children=[
                    dcc.Tab(label="Training", value="tab-training", children=training_tab),
                    dcc.Tab(
                        label="Inference",
                        value="tab-inference",
                        children=_make_inference_tab(checkpoint_dir),
                    ),
                ],
            ),
        ],
        style={"maxWidth": "900px", "margin": "0 auto", "padding": "10px"},
    )
    return app


def _make_inference_tab(checkpoint_dir: Path):
    ckpt_files = sorted(checkpoint_dir.glob("*.pt"))
    options = [
        {"label": f.name, "value": str(f)} for f in ckpt_files
    ]
    value = options[0]["value"] if options else None

    return html.Div(
        [
            html.Div(
                [
                    html.Label("Checkpoint"),
                    dcc.Dropdown(
                        id="ckpt-dropdown",
                        options=options,
                        value=value,
                        placeholder="No checkpoints found" if not options else None,
                    ),
                ],
                style={"marginBottom": "10px"},
            ),
            html.Div(
                [
                    html.Label("Number of samples"),
                    dcc.Input(
                        id="n-samples-input",
                        type="number",
                        value=16,
                        min=1,
                        max=64,
                        step=1,
                        style=INPUT_STYLE,
                    ),
                ],
                style={"marginBottom": "10px", "maxWidth": "200px"},
            ),
            html.Button(
                "Generate",
                id="generate-btn",
                n_clicks=0,
                style={"marginBottom": "10px"},
            ),
            html.Div(id="inference-status", style={"marginBottom": "10px"}),
            dcc.Graph(
                id="inference-loss-graph",
                style={"height": "400px"},
                figure=make_loss_figure([], []),
            ),
            html.Div(
                [
                    html.Div("Generated samples:", style={"marginBottom": "4px"}),
                    html.Div(id="inference-img-container"),
                ]
            ),
        ],
        style={"padding": "10px"},
    )


def register_callbacks(
    app: Dash,
    training_state: TrainingState,
    training_loop: Callable[[int, int, float, int, int], None],
    generate_fn: Callable[[str, int], tuple],
    checkpoint_dir: Path,
):
    # Start training (status text is updated by the periodic callback)
    @app.callback(
        Output("start-training-btn", "children"),
        Input("start-training-btn", "n_clicks"),
        State("epochs-input", "value"),
        State("batch-size-input", "value"),
        State("lr-input", "value"),
        State("timesteps-input", "value"),
        State("patience-input", "value"),
        prevent_initial_call=True,
    )
    def _on_start(n_clicks, epochs, batch_size, lr, timesteps, patience):
        if n_clicks is None:
            return dash.no_update

        if training_state.is_training:
            return dash.no_update

        # Reset stop flag
        training_state.should_stop = False

        def _target():
            training_loop(
                int(epochs or 20),
                int(batch_size or 128),
                float(lr or 1e-3),
                int(timesteps or 300),
                int(patience or 0),
            )

        thread = threading.Thread(target=_target, daemon=True)
        thread.start()
        return "Start training"

    # Stop training
    @app.callback(
        Output("stop-training-btn", "children"),
        Input("stop-training-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def _on_stop(n_clicks):
        if n_clicks is None:
            return dash.no_update
        training_state.should_stop = True
        return "Stopping…"

    # Periodic status / plots update
    @app.callback(
        Output("loss-graph", "figure"),
        Output("train-sample-img", "src"),
        Output("status-text", "children"),
        Input("status-interval", "n_intervals"),
    )
    def _update_status(n_intervals):
        with training_state.lock:
            losses = list(training_state.losses)
            val_losses = list(training_state.val_losses)
            sample_b64 = training_state.sample_b64
            status = training_state.status
        fig = make_loss_figure(losses, val_losses)
        return fig, (sample_b64 or ""), status

    # Inference: generate samples from checkpoint
    @app.callback(
        Output("inference-img-container", "children"),
        Output("inference-status", "children"),
        Output("inference-loss-graph", "figure"),
        Input("generate-btn", "n_clicks"),
        State("ckpt-dropdown", "value"),
        State("n-samples-input", "value"),
        prevent_initial_call=True,
    )
    def _on_generate(n_clicks, ckpt_path, n_samples):
        if n_clicks is None:
            return dash.no_update, dash.no_update, dash.no_update
        if not ckpt_path:
            return (
                html.Div("No checkpoint selected."),
                "Please select a checkpoint.",
                make_loss_figure([], []),
            )

        img_el, status, fig = generate_fn(ckpt_path, int(n_samples or 16))
        return img_el, status, fig


