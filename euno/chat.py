import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from euno.config import *
from euno.hub import get_model_dir
from euno.emotion import EmotionClassifier
from euno.affect import AffectCore, make_header
from euno.safety import check_crisis, CRISIS_MESSAGE

class Session:
    """One conversation: its own affect state and message history."""
    def __init__(self, label_names):
        self.core = AffectCore(label_names)
        self.history = []

class EunoChat:
    def __init__(self, use_lora=True, device=None, base_name=None, classifier=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = classifier or EmotionClassifier(get_model_dir(EMOTION_DIR, EMOTION_REPO))
        base_name = base_name or CHAT_BASE
        self.tokenizer = AutoTokenizer.from_pretrained(base_name)
        model = AutoModelForCausalLM.from_pretrained(base_name).float()
        if use_lora:
            adapter_dir = get_model_dir(CHAT_DIR, CHAT_REPO)
            model = PeftModel.from_pretrained(model, adapter_dir, torch_device="cpu").merge_and_unload()
        self.model = model.to(self.device).eval()

    def new_session(self):
        return Session(self.classifier.label_names)

    def prepare(self, user_text, session, use_header=True):
        if check_crisis(user_text):
            info = {"crisis": True, "top": [], "header": "", "state": None, "reply": CRISIS_MESSAGE}
            return None, info
        probs = self.classifier.predict([user_text])[0]
        state = session.core.update(probs)
        top = self.classifier.top_emotions(probs)
        header = make_header([name for name, p in top], state["blend_v"],
                             state["blend_a"], state["certainty"])
        system_text = SYSTEM_PROMPT
        if use_header:
            system_text = SYSTEM_PROMPT + AFFECT_INSTRUCTIONS + "\n" + header
        messages = [{"role": "system", "content": system_text}]
        messages += session.history[-MAX_HISTORY:]
        messages.append({"role": "user", "content": user_text})
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        info = {"crisis": False, "top": top, "header": header, "state": state, "reply": ""}
        return prompt, info

    def generate_from_prompt(self, prompt, max_new_tokens=120):
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        pad_id = (self.tokenizer.pad_token_id
                  if self.tokenizer.pad_token_id is not None
                  else self.tokenizer.eos_token_id)
        with torch.no_grad():
            output = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7,
                top_p=0.9, repetition_penalty=1.08, pad_token_id=pad_id)
        new_tokens = output[0][enc["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def finish(self, session, user_text, reply):
        session.history.append({"role": "user", "content": user_text})
        session.history.append({"role": "assistant", "content": reply})

    def reply(self, user_text, session, use_header=True, max_new_tokens=120):
        prompt, info = self.prepare(user_text, session, use_header)
        if prompt is not None:
            info["reply"] = self.generate_from_prompt(prompt, max_new_tokens)
        self.finish(session, user_text, info["reply"])
        return info

if __name__ == "__main__":
    chat = EunoChat()
    session = chat.new_session()
    print("euno-1 ready. Type 'quit' to exit.")
    while True:
        user_text = input("you> ")
        if user_text.strip().lower() == "quit":
            break
        result = chat.reply(user_text, session)
        print("euno>", result["reply"])
        if result["state"] is not None:
            print(" [", result["header"], "]")