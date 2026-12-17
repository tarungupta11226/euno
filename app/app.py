try:
    import spaces 
    gpu_decorator = spaces.GPU(duration=45)
except ImportError:
    def gpu_decorator(function):
        return function

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euno.chat import EunoChat

ON_SPACE = os.environ.get("SPACE_ID") is not None
print("Loading Euno-1 models...")
chat = EunoChat()
print("Ready.")


@gpu_decorator
def generate_on_gpu(prompt):
    return chat.generate_from_prompt(prompt, max_new_tokens=120)


START_TEXT = "Send a message to see Euno's emotional read."
if ON_SPACE:
    NOTICE = ("Runs on Hugging Face ZeroGPU. Messages are processed on Hugging Face servers, "
              "so please don't share personal information. Research beta, **not a mental-health tool**.")
else:
    NOTICE = "Runs locally on your machine. Research beta, **not a mental-health tool**."

theme = gr.themes.Base(primary_hue="indigo", neutral_hue="slate", font=["system-ui", "sans-serif"]).set(
    body_background_fill_dark="#0f111a", block_background_fill_dark="#171a26")
CSS = ".gradio-container {max-width: 1200px !important;} footer {display: none !important;}"
FORCE_DARK = "() => { document.body.classList.add('dark'); }"


def make_bar(p, width=20):
    filled = int(round(p * width))
    return "█" * filled + "░" * (width - filled)


def make_panel(info):
    if info["crisis"]:
        return "**Safety message shown.** Emotion analysis was skipped for this message."
    state = info["state"]
    lines = ["**Detected emotions**"]
    for name, p in info["top"]:
        lines.append("`" + name.ljust(14) + "` " + make_bar(p) + " " + str(int(round(p * 100))) + "%")
    lines.append("**Certainty:** " + state["certainty"] + " (uncertainty " + str(round(state["uncertainty"], 2)) + ")")
    lines.append("**Emotion** valence " + str(round(state["emotion_v"], 2)) + ", arousal " + str(round(state["emotion_a"], 2)))
    lines.append("**Mood** valence " + str(round(state["mood_v"], 2)) + ", arousal " + str(round(state["mood_a"], 2)))
    return "\n\n".join(lines)


def make_plot(states):
    plt.close("all")
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#171a26")
    ax.set_facecolor("#171a26")
    if len(states) == 0:
        ax.text(0.5, 0.5, "No data yet", color="#9aa4bf", ha="center", va="center")
        ax.axis("off")
        return fig
    turns = list(range(1, len(states) + 1))
    ax.plot(turns, [s["emotion_v"] for s in states], color="#7aa2f7", marker="o", label="emotion valence")
    ax.plot(turns, [s["mood_v"] for s in states], color="#bb9af7", marker="o", label="mood valence")
    ax.plot(turns, [s["emotion_a"] for s in states], color="#e0af68", marker="o", label="emotion arousal")
    ax.set_ylim(-1, 1)
    ax.set_xticks(turns)
    ax.set_xlabel("turn", color="#9aa4bf")
    ax.tick_params(colors="#9aa4bf")
    ax.axhline(0, color="#3b415c", linewidth=0.8)
    for side in ax.spines.values():
        side.set_color("#3b415c")
    ax.legend(facecolor="#171a26", edgecolor="#3b415c", labelcolor="#e6e9f2", fontsize=8)
    fig.tight_layout()
    return fig


def respond(user_text, chat_history, state):
    if not user_text or not user_text.strip():
        return "", chat_history, state, gr.update(), gr.update(), gr.update()
    if state is None:
        state = {"session": chat.new_session(), "states": []}
    session = state["session"]
    prompt, info = chat.prepare(user_text, session)
    if prompt is not None:
        info["reply"] = generate_on_gpu(prompt)
    chat.finish(session, user_text, info["reply"])
    if info["state"] is not None:
        state["states"].append(info["state"])
    chat_history = chat_history + [{"role": "user", "content": user_text},
                                   {"role": "assistant", "content": info["reply"]}]
    return "", chat_history, state, make_panel(info), make_plot(state["states"]), info["header"]


def reset():
    return "", [], None, START_TEXT, make_plot([]), ""


with gr.Blocks(theme=theme, css=CSS, js=FORCE_DARK, title="Euno-1") as demo:
    gr.Markdown("# Euno-1\nEmotion-aware chat · 1.7B parameters · open weights\n\n" + NOTICE)
    state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(type="messages", height=480, label="Euno")
            box = gr.Textbox(placeholder="Tell Euno how your day is going...", show_label=False)
            with gr.Row():
                send = gr.Button("Send", variant="primary")
                clear = gr.Button("Reset conversation")
        with gr.Column(scale=2):
            panel = gr.Markdown(START_TEXT)
            plot = gr.Plot(label="Affect over time")
            with gr.Accordion("Prompt header sent to the model", open=False):
                header_box = gr.Textbox(show_label=False, interactive=False)

    outputs = [box, chatbot, state, panel, plot, header_box]
    box.submit(respond, [box, chatbot, state], outputs)
    send.click(respond, [box, chatbot, state], outputs)
    clear.click(reset, None, outputs)

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(share=os.environ.get("EUNO_SHARE") == "1")