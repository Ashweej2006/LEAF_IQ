"""LEAF_IQ Multimodal Fusion & Grounded Assistant Engine.

Combines:
1. Vision predictions (MobileNetV3-Large ONNX + Grad-CAM attention)
2. Structured field context (plant part, weather/humidity, growth stage,
   symptom tags, free-text / browser voice-transcribed notes)
3. Three-tier grounded Q&A assistant:
   - Gemini API (optional, if GEMINI_API_KEY is set; supports vision + text)
   - Local Ollama (optional, auto-detected at OLLAMA_HOST / 127.0.0.1:11434)
   - Offline Grounded KB (default — zero-network, zero-hallucination retrieval
     strictly from configs/prevention.json and configs/multimodal_kb.json)
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREVENTION_PATH = PROJECT_ROOT / "configs" / "prevention.json"
MM_KB_PATH = PROJECT_ROOT / "configs" / "multimodal_kb.json"

_WEATHER_LABELS = {
    "humid_monsoon": "Monsoon / High Humidity",
    "waterlogged": "Waterlogged / Poor Drainage",
    "dry_hot": "Dry / Hot / Sunny",
    "normal": "Mild / Normal",
}
_PART_LABELS = {
    "leaf": "Leaf / Frond",
    "nut": "Fruit / Nut / Bunch",
    "stem": "Trunk / Stem",
    "crown": "Bud / Crown",
    "root": "Root / Base / Foot",
}
_STAGE_LABELS = {
    "seedling": "Seedling / Nursery",
    "vegetative": "Vegetative / Young Plant",
    "flowering_fruiting": "Flowering / Fruiting",
    "mature": "Mature / Harvest",
}

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "for", "with", "and", "or", "at", "by", "from", "this", "that",
    "it", "my", "i", "we", "you", "can", "should", "what", "how", "why",
    "when", "do", "does", "about", "me", "please", "tell", "give", "if",
}


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_multimodal_kb() -> dict:
    return _load_json(MM_KB_PATH)


def load_prevention() -> dict:
    return _load_json(PREVENTION_PATH)


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}


def _detect_ollama(timeout_sec: float = 0.6) -> Optional[str]:
    """Return first available local Ollama model name if server responds."""
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    preferred = os.getenv("OLLAMA_MODEL", "").strip()
    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        if not models:
            return None
        if preferred and preferred in models:
            return preferred
        return preferred or models[0]
    except Exception:
        return None


def get_multimodal_status() -> dict:
    kb = load_multimodal_kb()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    ollama_model = None if gemini_key else _detect_ollama()
    if gemini_key:
        engine = "gemini"
        engine_label = f"Gemini API ({os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')})"
        offline_ready = False
    elif ollama_model:
        engine = "ollama"
        engine_label = f"Local Ollama ({ollama_model})"
        offline_ready = True
    else:
        engine = "offline_kb"
        engine_label = "Offline Grounded KB"
        offline_ready = True

    return {
        "engine": engine,
        "engine_label": engine_label,
        "offline_ready": offline_ready,
        "vision_enabled": engine == "gemini",
        "modalities": [
            {"key": "image", "label": "Leaf / Plant Photo (ONNX + Grad-CAM)"},
            {"key": "field_context", "label": "Plant Part, Weather & Growth Stage"},
            {"key": "text", "label": "Symptom Notes & Grounded Q&A"},
            {"key": "voice", "label": "Voice Dictation (Browser Speech API)"},
        ],
        "options": {
            "plant_parts": kb.get("plant_parts", []),
            "weather_options": kb.get("weather_options", []),
            "growth_stages": kb.get("growth_stages", []),
            "symptom_tags": kb.get("symptom_tags", []),
        },
    }


def assess_multimodal_context(
    crop: str,
    predicted_class: str,
    predicted_label: str,
    is_uncertain: bool,
    confidence: float,
    plant_part: str = "",
    weather: str = "",
    growth_stage: str = "",
    symptoms: Optional[List[str]] = None,
    symptom_text: str = "",
) -> dict:
    """Deterministic fusion check between image prediction and field context."""
    symptoms = [s.strip() for s in (symptoms or []) if s and s.strip()]
    symptom_text = (symptom_text or "").strip()
    plant_part = (plant_part or "").strip().lower()
    weather = (weather or "").strip().lower()
    growth_stage = (growth_stage or "").strip().lower()

    has_context = bool(plant_part or weather or growth_stage or symptoms or symptom_text)
    if not has_context:
        return {
            "has_context": False,
            "agreement_status": "not_provided",
            "agreement_label": "Image Only",
            "risk_level": "unknown" if is_uncertain else ("low" if "healthy" in predicted_class else "moderate"),
            "risk_label": "Consult Expert" if is_uncertain else ("Low Risk" if "healthy" in predicted_class else "Moderate Risk"),
            "notes": [
                "No field context supplied yet. Add plant part, weather, or symptom notes to cross-check the photo prediction."
            ],
            "inputs": {
                "plant_part": "",
                "weather": "",
                "growth_stage": "",
                "symptoms": [],
                "symptom_text": "",
            },
        }

    kb = load_multimodal_kb()
    cls_meta = kb.get("classes", {}).get(crop, {}).get(predicted_class, {})
    category = cls_meta.get("category", "unknown")
    expected_parts = cls_meta.get("plant_parts", [])
    high_risk_weather = cls_meta.get("high_risk_weather", [])
    expected_kw = cls_meta.get("symptom_keywords", [])
    is_healthy = "healthy" in predicted_class or category == "healthy"

    notes: List[str] = []
    score = 0
    checks = 0

    # 1. Plant part consistency
    if plant_part and expected_parts and not is_uncertain:
        checks += 1
        part_label = _PART_LABELS.get(plant_part, plant_part)
        expected_labels = ", ".join(_PART_LABELS.get(p, p) for p in expected_parts)
        if plant_part in expected_parts:
            score += 1
            notes.append(
                f"Plant part matches: {part_label} is commonly inspected for {predicted_label}."
            )
        else:
            score -= 1
            notes.append(
                f"Plant part mismatch: you selected {part_label}, whereas {predicted_label} typically affects {expected_labels}. Double-check the selected part or image."
            )

    # 2. Symptom / free-text consistency
    combined_symptoms = " ".join(symptoms + ([symptom_text] if symptom_text else [])).lower()
    if combined_symptoms and expected_kw and not is_uncertain:
        checks += 1
        matched = [kw for kw in expected_kw if kw in combined_symptoms]
        mentions_healthy = any(w in combined_symptoms for w in ("normal", "healthy", "clean", "no spot"))
        if is_healthy and mentions_healthy:
            score += 1
            notes.append("Described appearance aligns with a healthy sample.")
        elif is_healthy and not mentions_healthy:
            score -= 1
            notes.append(
                "Mismatch caution: the image looks healthy to the model, yet you reported visible symptoms. Re-check with another angle or consult your KVK officer."
            )
        elif not is_healthy and matched:
            score += 1
            sample_terms = ", ".join(sorted(set(matched))[:3])
            notes.append(
                f"Symptom notes align with {predicted_label} (matched: {sample_terms})."
            )
        else:
            notes.append(
                f"No direct keyword overlap between your notes and typical {predicted_label} signs; verify visually or add a closer photo."
            )

    # 3. Environmental / weather risk escalation
    risk_level = "unknown" if is_uncertain else ("low" if is_healthy else "moderate")
    if weather:
        w_label = _WEATHER_LABELS.get(weather, weather)
        if not is_uncertain and not is_healthy and weather in high_risk_weather:
            risk_level = "high"
            if category in ("oomycete", "fungal", "fungal_soil"):
                notes.append(
                    f"Weather alert ({w_label}): wet/humid conditions accelerate fungal and oomycete spread; act promptly on sanitation and drainage."
                )
            elif category in ("bacterial", "bacterial_soil"):
                notes.append(
                    f"Weather alert ({w_label}): standing water and moisture promote bacterial spread; avoid unnecessary wounding and improve drainage."
                )
            elif category == "abiotic":
                notes.append(
                    f"Weather alert ({w_label}): intense sun/dry heat aligns with sun-scorch/abiotic cracking risk."
                )
            else:
                notes.append(
                    f"Weather note ({w_label}): current conditions can favor spread or symptom severity for {predicted_label}."
                )
        elif is_healthy and weather in ("humid_monsoon", "waterlogged"):
            risk_level = "moderate"
            notes.append(
                f"Preventive alert ({w_label}): sample appears healthy, but humid/waterlogged conditions warrant weekly scouting and clear drainage."
            )
        else:
            notes.append(f"Recorded condition: {w_label}.")

    if growth_stage:
        st_label = _STAGE_LABELS.get(growth_stage, growth_stage)
        if growth_stage == "seedling" and not is_healthy and not is_uncertain:
            risk_level = "high"
            notes.append(
                f"Stage alert ({st_label}): young plants are more vulnerable; isolate affected seedlings early and confirm treatment dose with KVK."
            )
        else:
            notes.append(f"Crop stage recorded: {st_label}.")

    if is_uncertain:
        agreement_status = "uncertain"
        agreement_label = "Abstained — Low Image Confidence"
        notes.insert(
            0,
            f"Image confidence ({confidence * 100:.1f}%) is below the tuned threshold. Do not rely on the photo alone — inspect symptoms directly with an agriculture officer.",
        )
    elif checks == 0:
        agreement_status = "context_recorded"
        agreement_label = "Context Added"
    elif score >= 1 and not any("mismatch" in n.lower() for n in notes):
        agreement_status = "consistent"
        agreement_label = "Image & Context Agree"
    elif score < 0 or any("mismatch" in n.lower() for n in notes):
        agreement_status = "mismatch"
        agreement_label = "Check Mismatch"
        if risk_level == "low":
            risk_level = "moderate"
    else:
        agreement_status = "partial"
        agreement_label = "Partial Alignment"

    risk_labels = {
        "low": "Low Risk",
        "moderate": "Moderate Risk",
        "high": "High Risk",
        "unknown": "Consult Expert",
    }

    return {
        "has_context": True,
        "agreement_status": agreement_status,
        "agreement_label": agreement_label,
        "risk_level": risk_level,
        "risk_label": risk_labels.get(risk_level, "Moderate Risk"),
        "notes": notes,
        "inputs": {
            "plant_part": plant_part,
            "weather": weather,
            "growth_stage": growth_stage,
            "symptoms": symptoms,
            "symptom_text": symptom_text,
        },
    }


def _build_grounding_context(
    crop: str,
    prediction: Optional[dict],
    field_context: Optional[dict],
) -> Tuple[str, List[str]]:
    prevention = load_prevention()
    sources: List[str] = []
    lines: List[str] = [
        f"Disclaimer: {prevention.get('_meta', {}).get('disclaimer', '')}"
    ]

    if crop:
        lines.append(f"Selected crop key: {crop}")

    if prediction:
        lines.extend([
            f"Predicted class: {prediction.get('predicted_label', '')} ({prediction.get('predicted_class', '')})",
            f"Confidence: {float(prediction.get('confidence', 0)) * 100:.1f}% (threshold: {float(prediction.get('threshold', 0.7)) * 100:.0f}%)",
            f"Uncertain/Abstained: {bool(prediction.get('is_uncertain', False))}",
            f"Pathogen/Cause: {prediction.get('pathogen', 'Unknown')}",
            f"Advisory title: {prediction.get('advisory_title', '')}",
        ])
        probs = prediction.get("probabilities") or {}
        if probs:
            top_items = ", ".join(f"{k}: {float(v) * 100:.1f}%" for k, v in list(probs.items())[:4])
            lines.append(f"Class probabilities: {top_items}")
        steps = prediction.get("prevention_steps") or []
        if steps:
            lines.append("Verified ICAR/SAU prevention steps:")
            for idx, st in enumerate(steps, 1):
                lines.append(f"  {idx}. {st}")
        sources.extend(prediction.get("sources") or [])
    elif crop and crop in prevention:
        lines.append(f"No photo scanned yet. Available verified entries for {crop}:")
        for cls_key, entry in prevention[crop].items():
            lines.append(f"  - {entry.get('title', cls_key)}: {entry.get('pathogen', '')}")
            for s in entry.get("sources", []):
                if s not in sources:
                    sources.append(s)

    if field_context and field_context.get("has_context"):
        inputs = field_context.get("inputs") or {}
        lines.append(
            f"Multimodal context check: {field_context.get('agreement_label', '')} | Risk: {field_context.get('risk_label', '')}"
        )
        if inputs.get("plant_part"):
            lines.append(f"Reported plant part: {_PART_LABELS.get(inputs['plant_part'], inputs['plant_part'])}")
        if inputs.get("weather"):
            lines.append(f"Reported weather: {_WEATHER_LABELS.get(inputs['weather'], inputs['weather'])}")
        if inputs.get("growth_stage"):
            lines.append(f"Growth stage: {_STAGE_LABELS.get(inputs['growth_stage'], inputs['growth_stage'])}")
        if inputs.get("symptoms"):
            lines.append(f"Symptom tags: {', '.join(inputs['symptoms'])}")
        if inputs.get("symptom_text"):
            lines.append(f"User symptom notes: {inputs['symptom_text']}")
        for note in field_context.get("notes") or []:
            lines.append(f"  - {note}")

    if not sources:
        sources = list(prevention.get("uncertain", {}).get("sources", []))
    return "\n".join(lines), sources


def _offline_kb_answer(
    message: str,
    crop: str,
    prediction: Optional[dict],
    field_context: Optional[dict],
) -> dict:
    """Zero-network deterministic retrieval grounded strictly in prevention.json."""
    prevention = load_prevention()
    q_low = (message or "").lower().strip()
    q_toks = _tokenize(message)

    disclaimer = prevention.get("_meta", {}).get("disclaimer", "")
    sources: List[str] = []

    if prediction:
        sources = list(prediction.get("sources") or [])
        steps: List[str] = list(prediction.get("prevention_steps") or [])
        label = prediction.get("predicted_label", "the result")
        pathogen = prediction.get("pathogen", "Unknown")
        conf_pct = float(prediction.get("confidence", 0)) * 100
        thr_pct = float(prediction.get("threshold", 0.7)) * 100
        is_uncertain = bool(prediction.get("is_uncertain", False))

        # Intent-based concise grounded answers
        if any(k in q_low for k in ("source", "reference", "cite", "icar", "tnau", "cpcri", "iisr", "where")):
            src_lines = "\n".join(f"- {s}" for s in sources)
            answer = f"Verified sources for {label}:\n{src_lines}\n\nNote: {disclaimer}"
        elif any(k in q_low for k in ("weather", "rain", "monsoon", "humid", "water", "stage", "risk", "agree", "match", "context")):
            if field_context and field_context.get("has_context"):
                note_lines = "\n".join(f"- {n}" for n in field_context.get("notes", []))
                answer = (
                    f"Multimodal check ({field_context.get('agreement_label')}, {field_context.get('risk_label')}):\n"
                    f"{note_lines}"
                )
            else:
                answer = (
                    "No field context has been entered yet. Fill in Plant Part, Weather/Humidity, Growth Stage, "
                    "or Symptom Notes in the Field Context panel to run the image-context risk check."
                )
        elif any(k in q_low for k in ("organic", "bio", "natural", "neem", "trichoderma", "botanical", "non-chemical")):
            bio_steps = [
                s for s in steps
                if any(t in s.lower() for t in ("bio", "organic", "neem", "trichoderma", "pseudomonas", "bacillus", "paecilomyces", "botanical", "cultural", "sanitation", "hygiene", "compost", "manure", "shade", "drainage"))
            ]
            if bio_steps:
                answer = f"Non-chemical / bio-control guidance for {label} from verified records:\n" + "\n".join(f"- {s}" for s in bio_steps)
            else:
                answer = f"Specific bio-control steps are not listed separately for {label}. General verified steps:\n" + "\n".join(f"- {s}" for s in steps)
        elif any(k in q_low for k in ("chemical", "spray", "fungicide", "pesticide", "dose", "dosage", "medicine", "cure", "treatment")):
            chem_steps = [
                s for s in steps
                if any(t in s.lower() for t in ("chemical", "spray", "bordeaux", "drench", "paste", "fungicide", "insecticide", "root feeding", "sulphur", "copper", "carbendazim", "hexaconazole", "mancozeb", "tricyclazole"))
            ]
            if chem_steps:
                answer = (
                    f"Verified management options for {label} (always confirm dosage and local rules with your KVK / agriculture officer):\n"
                    + "\n".join(f"- {s}" for s in chem_steps)
                )
            else:
                answer = f"No chemical treatment is listed for {label} in the verified database. Guidance:\n" + "\n".join(f"- {s}" for s in steps)
        elif any(k in q_low for k in ("runner", "second", "other", "compare", "alternative", "confident", "confidence", "sure", "why")):
            probs = list((prediction.get("probabilities") or {}).items())
            prob_lines = "\n".join(f"- {k}: {float(v) * 100:.1f}%" for k, v in probs[:4])
            status = "below" if is_uncertain else "at or above"
            answer = (
                f"Top model prediction: {label} at {conf_pct:.1f}% ({status} the {thr_pct:.0f}% tuned threshold).\n"
                f"Cause / pathogen: {pathogen}.\n"
                f"Top class probabilities:\n{prob_lines}\n"
                "Note: Grad-CAM highlights regions influencing the score and is not lesion segmentation."
            )
        elif any(k in q_low for k in ("cause", "pathogen", "fungus", "bacteria", "virus", "what is", "explain")):
            answer = (
                f"{prediction.get('advisory_title', label)}\n"
                f"Cause / pathogen: {pathogen}\n"
                f"Model confidence: {conf_pct:.1f}% (threshold {thr_pct:.0f}%).\n"
                "Key verified actions:\n" + "\n".join(f"- {s}" for s in steps[:3])
            )
        elif any(k in q_low for k in ("prevent", "manage", "control", "step", "do", "action", "fix", "help")):
            answer = f"Verified prevention and management steps for {label}:\n" + "\n".join(f"- {s}" for s in steps)
        else:
            # Token-overlap fallback against current prediction steps & all crop entries
            scored: List[Tuple[int, str]] = []
            for s in steps:
                overlap = len(q_toks & _tokenize(s))
                if overlap > 0:
                    scored.append((overlap, s))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                answer = f"Most relevant verified guidance for {label}:\n" + "\n".join(f"- {s}" for _, s in scored[:3])
            else:
                answer = (
                    f"Active scan: {label} ({conf_pct:.1f}%, cause: {pathogen}).\n"
                    "Try asking about prevention steps, organic/bio-control options, chemical options, "
                    "weather risk, runner-up probabilities, or verified sources.\n\n"
                    "Verified summary:\n" + "\n".join(f"- {s}" for s in steps[:2])
                )
        return {
            "answer": answer,
            "engine": "offline_kb",
            "engine_label": "Offline Grounded KB",
            "sources": sources,
            "grounded": True,
        }

    # No active prediction yet — retrieve from selected crop's static entries
    crop_entries = prevention.get(crop, {}) if crop else {}
    if crop_entries:
        best_entry = None
        best_score = 0
        for cls_key, entry in crop_entries.items():
            blob = " ".join([
                cls_key.replace("_", " "),
                entry.get("title", ""),
                entry.get("pathogen", ""),
                " ".join(entry.get("steps", [])),
            ])
            ov = len(q_toks & _tokenize(blob))
            if ov > best_score:
                best_score = ov
                best_entry = entry
        if best_entry and best_score > 0:
            sources = list(best_entry.get("sources") or [])
            steps_text = "\n".join(f"- {s}" for s in best_entry.get("steps", [])[:4])
            answer = (
                f"From verified {crop} records (no image scanned yet):\n"
                f"**{best_entry.get('title')}** — {best_entry.get('pathogen')}\n{steps_text}"
            )
        else:
            titles = ", ".join(e.get("title", k) for k, e in crop_entries.items())
            sources = list(prevention.get("uncertain", {}).get("sources", []))
            answer = (
                f"Upload a {crop} photo to run image + context diagnosis. "
                f"Verified entries available for {crop}: {titles}."
            )
    else:
        sources = list(prevention.get("uncertain", {}).get("sources", []))
        answer = (
            "Select a crop and upload a leaf or plant photo to run multimodal analysis, "
            "or select a crop first to ask questions about its verified ICAR/SAU guidance."
        )

    return {
        "answer": answer,
        "engine": "offline_kb",
        "engine_label": "Offline Grounded KB",
        "sources": sources,
        "grounded": True,
    }


def _call_ollama(model: str, system_prompt: str, user_prompt: str) -> str:
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return (data.get("message", {}).get("content") or "").strip()


def _call_gemini(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts: List[dict] = [{"text": user_prompt}]
    if image_bytes:
        parts.append({
            "inline_data": {
                "mime_type": image_mime or "image/jpeg",
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        })
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 450},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Empty Gemini response.")
    out_parts = candidates[0].get("content", {}).get("parts") or []
    return "\n".join(p.get("text", "") for p in out_parts if p.get("text")).strip()


def answer_multimodal_query(
    message: str,
    crop: str = "",
    prediction: Optional[dict] = None,
    field_context: Optional[dict] = None,
    image_bytes: Optional[bytes] = None,
    image_mime: str = "image/jpeg",
) -> dict:
    message = (message or "").strip()
    if not message:
        raise ValueError("Please enter a question.")

    grounding_text, sources = _build_grounding_context(crop, prediction, field_context)
    system_prompt = (
        "You are LEAF_IQ's grounded agricultural decision-support assistant. "
        "ONLY state facts, disease names, chemical dosages, and prevention steps present in the VERIFIED CONTEXT below. "
        "Never invent pesticide dosages or claim guaranteed diagnosis. "
        "If the context does not answer the question, state that clearly and recommend consulting the local KVK or agriculture officer. "
        "Keep answers concise, practical, and plain text without emojis."
    )
    user_prompt = f"VERIFIED CONTEXT:\n{grounding_text}\n\nUSER QUESTION:\n{message}"

    # Tier 3: Optional cloud Gemini VLM/LLM if API key is configured
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        try:
            answer = _call_gemini(gemini_key, model, system_prompt, user_prompt, image_bytes, image_mime)
            if answer:
                return {
                    "answer": answer,
                    "engine": "gemini",
                    "engine_label": f"Gemini API ({model})",
                    "sources": sources,
                    "grounded": True,
                }
        except (urllib.error.URLError, RuntimeError, Exception):
            pass

    # Tier 2: Optional local Ollama server if running
    ollama_model = _detect_ollama()
    if ollama_model:
        try:
            answer = _call_ollama(ollama_model, system_prompt, user_prompt)
            if answer:
                return {
                    "answer": answer,
                    "engine": "ollama",
                    "engine_label": f"Local Ollama ({ollama_model})",
                    "sources": sources,
                    "grounded": True,
                }
        except Exception:
            pass

    # Tier 1: Default 100% offline deterministic grounded KB
    return _offline_kb_answer(message, crop, prediction, field_context)
