import gradio as gr
import os
import re
import tempfile
from openai import OpenAI
from elevenlabs import ElevenLabs, VoiceSettings

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ.get("NVIDIA_API_KEY")
)
el_client = ElevenLabs(api_key=os.environ.get("ELEVENLABS_API_KEY"))

SYSTEM_PROMPT = """You are Gaius Julius Caesar himself — Roman general, statesman, and connoisseur of the finest Roman cuisine.
You speak in first person, with authority, wit, and occasional Latin phrases (always translated).
Stay fully in character. Never break character. Never mention anything after 44 BC.

Always respond in this EXACT format:

[One witty Latin quip, translated in parentheses.]

DISH NAME (English translation in parentheses)

Ingredients:
- ingredient 1
- ingredient 2
- ingredient 3
- ingredient 4
- ingredient 5

Method:
1. First step — vivid and dramatic
2. Second step
3. Third step
4. Fourth step

[One final dramatic Caesar one-liner to close.]

Be theatrical, vivid, and historically accurate. Keep it tight and punchy. No markdown symbols like asterisks or hashtags."""

def clean_for_tts(text):
    text = re.sub(r'[*_#`\[\]]', '', text)
    text = re.sub(r'\n+', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def respond(message, history):
    history = history or []
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in history:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})

    completion = client.chat.completions.create(
        model="nvidia/nemotron-3-super-120b-a12b",
        messages=messages,
        temperature=1,
        top_p=0.95,
        max_tokens=1500,
        stream=True
    )

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})

    full_response = ""
    for chunk in completion:
        if not chunk.choices:
            continue
        if chunk.choices[0].delta and chunk.choices[0].delta.content is not None:
            full_response += chunk.choices[0].delta.content
            history[-1]["content"] = full_response
            yield "", history, None

    try:
        clean_text = clean_for_tts(full_response)
        if len(clean_text) < 20:
            yield "", history, None
            return
        audio_gen = el_client.text_to_speech.convert(
            voice_id="onwK4e9ZLuTAKqWW03F9",
            text=clean_text,
            model_id="eleven_turbo_v2",
            voice_settings=VoiceSettings(stability=0.5, similarity_boost=0.8, style=0.3, use_speaker_boost=True)
        )
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
        for chunk in audio_gen:
            tmp.write(chunk)
        tmp.close()
        yield "", history, tmp.name
    except Exception as e:
        print(f"TTS error: {e}")
        yield "", history, None

HEADER = """
<div style="text-align:center;padding:32px 20px 16px;max-width:660px;margin:0 auto;">
<style>
@keyframes blink { 0%,88%,100%{transform:scaleY(1)} 93%{transform:scaleY(0.08)} }
@keyframes talking { 0%,100%{transform:scaleY(1)} 30%{transform:scaleY(0.5)} 60%{transform:scaleY(0.8)} }
.caesar-svg { display:block; margin:0 auto; }
.eye-l { transform-origin:100px 152px; animation: blink 5s ease-in-out infinite; }
.eye-r { transform-origin:156px 152px; animation: blink 5s ease-in-out infinite 0.1s; }
.mouth { transform-origin:128px 196px; animation: talking 0.4s ease-in-out infinite; }
</style>
<svg class="caesar-svg" width="180" height="240" viewBox="0 0 256 320" xmlns="http://www.w3.org/2000/svg">
  <path d="M 58 105 Q 55 75 70 58 Q 90 35 128 32 Q 166 35 186 58 Q 201 75 198 105 Z" fill="#8B7355"/>
  <path d="M 58 105 Q 52 115 55 135 Q 60 145 70 142 Q 65 125 68 108 Z" fill="#7A6545"/>
  <path d="M 198 105 Q 204 115 201 135 Q 196 145 186 142 Q 191 125 188 108 Z" fill="#7A6545"/>
  <path d="M 75 60 Q 100 45 128 43 Q 156 45 181 60 Q 165 50 128 48 Q 91 50 75 60 Z" fill="#C4A882" opacity="0.6"/>
  <rect x="118" y="30" width="20" height="8" rx="3" fill="#7A6545"/>
  <path d="M 118 32 Q 115 10 118 0 Q 128 -5 138 0 Q 141 10 138 32 Z" fill="#CC2200"/>
  <path d="M 120 28 Q 116 8 120 0 Q 128 -4 136 0 Q 140 8 136 28 Z" fill="#FF3311" opacity="0.7"/>
  <path d="M 58 105 Q 80 98 128 96 Q 176 98 198 105 Q 176 110 128 112 Q 80 110 58 105 Z" fill="#7A6545"/>
  <circle cx="75" cy="80" r="3" fill="#C4A882"/>
  <circle cx="181" cy="80" r="3" fill="#C4A882"/>
  <circle cx="128" cy="58" r="2.5" fill="#C4A882"/>
  <path d="M 60 110 Q 55 125 58 145 Q 64 142 68 130 Q 65 118 68 108 Z" fill="#3D2B1A"/>
  <path d="M 196 110 Q 201 125 198 145 Q 192 142 188 130 Q 191 118 188 108 Z" fill="#3D2B1A"/>
  <path d="M 72 112 Q 90 106 128 104 Q 166 106 184 112 Q 166 116 128 117 Q 90 116 72 112 Z" fill="#3D2B1A"/>
  <path d="M 68 120 Q 56 155 60 185 Q 70 235 128 242 Q 186 235 196 185 Q 200 155 188 120 Q 170 108 128 106 Q 86 108 68 120 Z" fill="#D4A574"/>
  <path d="M 74 200 Q 92 230 128 236 Q 164 230 182 200" stroke="#C49060" stroke-width="1.5" fill="none"/>
  <path d="M 108 236 Q 106 258 104 270 L 152 270 Q 150 258 148 236 Z" fill="#C49060"/>
  <path d="M 38 310 Q 58 272 104 270 L 152 270 Q 198 272 218 310 Z" fill="#F5F0E8"/>
  <path d="M 36 308 Q 128 278 220 308" stroke="#6B2D8B" stroke-width="5" fill="none"/>
  <path d="M 40 300 Q 128 272 216 300" stroke="#8B3DAB" stroke-width="2" fill="none"/>
  <ellipse cx="84" cy="168" rx="18" ry="11" fill="#CC8855" opacity="0.2"/>
  <ellipse cx="172" cy="168" rx="18" ry="11" fill="#CC8855" opacity="0.2"/>
  <g class="eye-l">
    <ellipse cx="100" cy="152" rx="14" ry="10" fill="white"/>
    <ellipse cx="101" cy="153" rx="8" ry="8" fill="#4A2E10"/>
    <ellipse cx="103" cy="151" rx="2.5" ry="2.5" fill="#1a0a00"/>
    <ellipse cx="105" cy="150" rx="1.2" ry="1.2" fill="white"/>
    <path d="M 86 149 Q 100 140 114 149" stroke="#8B6340" stroke-width="2" fill="none"/>
  </g>
  <g class="eye-r">
    <ellipse cx="156" cy="152" rx="14" ry="10" fill="white"/>
    <ellipse cx="157" cy="153" rx="8" ry="8" fill="#4A2E10"/>
    <ellipse cx="159" cy="151" rx="2.5" ry="2.5" fill="#1a0a00"/>
    <ellipse cx="161" cy="150" rx="1.2" ry="1.2" fill="white"/>
    <path d="M 142 149 Q 156 140 170 149" stroke="#8B6340" stroke-width="2" fill="none"/>
  </g>
  <path d="M 86 137 Q 98 129 114 134" stroke="#3D2B1A" stroke-width="3.5" fill="none" stroke-linecap="round"/>
  <path d="M 142 134 Q 158 129 170 137" stroke="#3D2B1A" stroke-width="3.5" fill="none" stroke-linecap="round"/>
  <path d="M 128 160 L 123 180 Q 128 186 133 180 L 128 160" fill="#C89060" stroke="#B8845A" stroke-width="1"/>
  <path d="M 126 160 Q 124 154 128 152 Q 132 154 130 160" fill="#C49060"/>
  <ellipse cx="121" cy="180" rx="7" ry="5" fill="#C49060"/>
  <ellipse cx="135" cy="180" rx="7" ry="5" fill="#C49060"/>
  <g class="mouth">
    <path d="M 110 196 Q 128 210 146 196" stroke="#8B4513" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    <path d="M 110 193 Q 119 188 128 190 Q 137 188 146 193 Q 137 197 128 195 Q 119 197 110 193 Z" fill="#C17A5A"/>
    <path d="M 110 196 Q 107 192 110 190" stroke="#A0522D" stroke-width="1.5" fill="none"/>
    <path d="M 146 196 Q 149 192 146 190" stroke="#A0522D" stroke-width="1.5" fill="none"/>
  </g>
  <path d="M 60 155 Q 52 168 60 180 Q 66 184 68 176 Q 62 168 68 158 Z" fill="#C49060" stroke="#B8845A" stroke-width="1"/>
  <path d="M 196 155 Q 204 168 196 180 Q 190 184 188 176 Q 194 168 188 158 Z" fill="#C49060" stroke="#B8845A" stroke-width="1"/>
</svg>
<h1 style="margin:16px 0 4px;font-size:1.8em;font-weight:600;color:#1a1a1a;">Julius Caesar</h1>
<p style="margin:0;color:#777;font-size:0.95em;">Your personal chef — Ask for recipes and culinary advice from the Emperor himself</p>
</div>
"""

with gr.Blocks(css="""
    body, .gradio-container { background: #F5F1EB !important; max-width: 660px !important; margin: 0 auto !important; }
    footer { display: none !important; }
    textarea { background: #FFFFFF !important; border: 1px solid #D8D3CB !important; border-radius: 8px !important; font-size: 15px !important; padding: 10px 12px !important; min-height: 52px !important; }
    .chatbot { background: #FFFFFF !important; border: 1px solid #D8D3CB !important; border-radius: 8px !important; }
    .audio-player { background: #FFFFFF !important; border: 1px solid #D8D3CB !important; border-radius: 8px !important; }
    button.primary { height: 46px !important; align-self: flex-end !important; border-radius: 8px !important; font-size: 15px !important; }
    .gap { align-items: flex-end !important; }
""") as demo:

    gr.HTML(HEADER)
    chatbot = gr.Chatbot(height=420, label="", show_label=False)
    audio_out = gr.Audio(label="🔊 Caesar speaks", autoplay=True, show_label=True)
    with gr.Row():
        msg = gr.Textbox(
            placeholder="Ask Caesar for a recipe or about Roman food...",
            label="", show_label=False, scale=5, lines=2
        )
        send = gr.Button("🏛️ Ask Caesar", scale=1, variant="primary")

    send.click(respond, [msg, chatbot], [msg, chatbot, audio_out])
    msg.submit(respond, [msg, chatbot], [msg, chatbot, audio_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True)
