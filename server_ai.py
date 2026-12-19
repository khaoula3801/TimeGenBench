"""Server-only LLM configuration and conservative quota guards."""
import os
import time
import threading
from collections import deque
import streamlit as st
from copilot import CopilotError, DEFAULT_MODELS, provider_complete as request_completion

def setting(name, default=""):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

def server_config():
    provider = str(setting("AI_PROVIDER", "Groq")).strip().title()
    if provider not in DEFAULT_MODELS:
        return "Groq", "", DEFAULT_MODELS["Groq"]
    key = str(setting("GROQ_API_KEY" if provider=="Groq" else "GEMINI_API_KEY", "")).strip()
    if key.startswith(("gsk_...", "YOUR_", "COLLE_", "REMPLACER_")):
        key=""
    return provider, key, str(setting("AI_MODEL", DEFAULT_MODELS[provider])).strip() or DEFAULT_MODELS[provider]

def limit(name, default, low, high):
    try:
        return max(low,min(high,int(setting(name,default))))
    except (ValueError,TypeError):
        return default

@st.cache_resource
def quota_state():
    return threading.Lock(), deque()

def provider_complete(provider,key,model,messages,max_tokens=1800):
    if not key:
        raise CopilotError("Copilot non configuré. Contactez l’administrateur.")
    count=st.session_state.get("ai_server_calls",0)
    if count >= limit("AI_SESSION_LIMIT",20,1,100):
        raise CopilotError("Limite de requêtes de cette session atteinte.")
    lock, calls=quota_state()
    now=time.monotonic()
    with lock:
        while calls and now-calls[0]>=60:
            calls.popleft()
        if len(calls)>=limit("AI_REQUESTS_PER_MINUTE",12,1,60):
            raise CopilotError("Service occupé. Réessayez dans une minute.")
        calls.append(now)
    st.session_state.ai_server_calls=count+1
    return request_completion(provider,key,model,messages,max_tokens=max_tokens)
