import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Layers,
  MessageSquare,
  Mic,
  MicOff,
  Send,
  Sparkles,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type {
  ChatMessage,
  MultimodalAssessment,
  MultimodalContextInput,
  MultimodalStatus,
  PredictionResult,
} from "@/types";

/* Minimal SpeechRecognition type shim for browsers that support Web Speech API */
interface SpeechRecognitionInstance {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstance;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

const VOICE_LANGS = [
  { code: "en-IN", label: "EN" },
  { code: "kn-IN", label: "KN" },
  { code: "hi-IN", label: "HI" },
];

const QUICK_PROMPTS = [
  "How do I prevent this?",
  "Any organic or bio-control option?",
  "Explain weather and context risk",
  "Compare top probabilities",
  "Show verified sources",
];

function useVoiceDictation(onTranscript: (text: string) => void) {
  const [supported] = useState(() => getSpeechRecognitionCtor() !== null);
  const [listening, setListening] = useState(false);
  const [lang, setLang] = useState("en-IN");
  const recRef = useRef<SpeechRecognitionInstance | null>(null);

  useEffect(() => {
    return () => {
      try {
        recRef.current?.stop();
      } catch {
        // ignore stop errors on unmount
      }
    };
  }, []);

  const toggle = () => {
    if (listening) {
      recRef.current?.stop();
      setListening(false);
      return;
    }
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) return;
    try {
      const rec = new Ctor();
      rec.lang = lang;
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      rec.onresult = (event) => {
        const transcript = event.results?.[0]?.[0]?.transcript?.trim();
        if (transcript) onTranscript(transcript);
      };
      rec.onerror = () => setListening(false);
      rec.onend = () => setListening(false);
      recRef.current = rec;
      setListening(true);
      rec.start();
    } catch {
      setListening(false);
    }
  };

  return { supported, listening, lang, setLang, toggle };
}

/* ---------------- Step 02: Field Context Bar ---------------- */
interface FieldContextBarProps {
  status: MultimodalStatus | null;
  context: MultimodalContextInput;
  onChange: (next: MultimodalContextInput) => void;
  onClear: () => void;
}

export function FieldContextBar({ status, context, onChange, onClear }: FieldContextBarProps) {
  const [expanded, setExpanded] = useState(true);
  const voice = useVoiceDictation((text) => {
    onChange({
      ...context,
      symptom_text: context.symptom_text ? `${context.symptom_text} ${text}` : text,
    });
  });

  const options = status?.options;
  const activeCount =
    (context.plant_part ? 1 : 0) +
    (context.weather ? 1 : 0) +
    (context.growth_stage ? 1 : 0) +
    context.symptoms.length +
    (context.symptom_text.trim() ? 1 : 0);

  const toggleSymptom = (tag: string) => {
    const exists = context.symptoms.includes(tag);
    onChange({
      ...context,
      symptoms: exists
        ? context.symptoms.filter((s) => s !== tag)
        : [...context.symptoms, tag],
    });
  };

  return (
    <section className="rounded-2xl border border-[#262620] bg-[#141411] px-5 py-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="inline-flex items-center gap-2 text-left text-[11px] font-semibold uppercase tracking-[0.12em] text-[#E1E0CC]/65 hover:text-[#E1E0CC]"
        >
          <Layers className="h-3.5 w-3.5 text-[#84AD82]" />
          Step 02 — Field Context &amp; Symptoms (Optional Multimodal Input)
          {activeCount > 0 && (
            <span className="rounded-full bg-[#84AD82]/15 px-2 py-0.5 text-[10px] font-semibold text-[#84AD82] tabular-nums">
              {activeCount} active
            </span>
          )}
          {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
        </button>

        <div className="flex items-center gap-2">
          {status && (
            <span className="text-[10px] uppercase tracking-[0.08em] text-[#E1E0CC]/45">
              Image + Context + Text{voice.supported ? " + Voice" : ""}
            </span>
          )}
          {activeCount > 0 && (
            <button
              type="button"
              onClick={onClear}
              className="text-[11px] text-[#E1E0CC]/55 underline-offset-2 hover:text-[#E1E0CC] hover:underline"
            >
              Clear context
            </button>
          )}
        </div>
      </div>

      {expanded && options && (
        <div className="mt-3 space-y-3 border-t border-[#262620] pt-3">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="block">
              <span className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]/45">
                Affected Plant Part
              </span>
              <select
                value={context.plant_part}
                onChange={(e) => onChange({ ...context, plant_part: e.target.value })}
                className="w-full rounded-xl border border-[#2F2E27] bg-[#0E0E0C] px-3 py-2 text-xs text-[#E1E0CC] outline-none focus:border-[#E1E0CC]/60"
              >
                <option value="">Not specified</option>
                {options.plant_parts.map((opt) => (
                  <option key={opt.key} value={opt.key}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]/45">
                Weather / Humidity
              </span>
              <select
                value={context.weather}
                onChange={(e) => onChange({ ...context, weather: e.target.value })}
                className="w-full rounded-xl border border-[#2F2E27] bg-[#0E0E0C] px-3 py-2 text-xs text-[#E1E0CC] outline-none focus:border-[#E1E0CC]/60"
              >
                <option value="">Not specified</option>
                {options.weather_options.map((opt) => (
                  <option key={opt.key} value={opt.key}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]/45">
                Growth Stage
              </span>
              <select
                value={context.growth_stage}
                onChange={(e) => onChange({ ...context, growth_stage: e.target.value })}
                className="w-full rounded-xl border border-[#2F2E27] bg-[#0E0E0C] px-3 py-2 text-xs text-[#E1E0CC] outline-none focus:border-[#E1E0CC]/60"
              >
                <option value="">Not specified</option>
                {options.growth_stages.map((opt) => (
                  <option key={opt.key} value={opt.key}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div>
            <span className="mb-1.5 block text-[10px] font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]/45">
              Observed Symptoms (Multi-Select)
            </span>
            <div className="flex flex-wrap gap-1.5">
              {options.symptom_tags.map((tag) => {
                const selected = context.symptoms.includes(tag);
                return (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => toggleSymptom(tag)}
                    className={cn(
                      "rounded-full border px-3 py-1 text-[11px] transition-colors",
                      selected
                        ? "border-[#E1E0CC] bg-[#E1E0CC] font-medium text-black"
                        : "border-[#2F2E27] bg-[#0E0E0C] text-[#E1E0CC]/70 hover:border-[#E1E0CC]/50 hover:text-[#E1E0CC]"
                    )}
                  >
                    {tag}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <div className="mb-1 flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-[0.1em] text-[#E1E0CC]/45">
                Symptom Notes (Text or Voice Dictation)
              </span>
              {voice.supported && (
                <div className="flex items-center gap-1">
                  {VOICE_LANGS.map((vl) => (
                    <button
                      key={vl.code}
                      type="button"
                      onClick={() => voice.setLang(vl.code)}
                      className={cn(
                        "rounded px-1.5 py-0.5 text-[10px] font-medium",
                        voice.lang === vl.code
                          ? "bg-[#E1E0CC] text-black"
                          : "bg-[#0E0E0C] text-[#E1E0CC]/55 hover:text-[#E1E0CC]"
                      )}
                    >
                      {vl.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={context.symptom_text}
                onChange={(e) => onChange({ ...context, symptom_text: e.target.value })}
                placeholder="Example: Yellowing started after heavy rain on lower leaves..."
                className="flex-1 rounded-xl border border-[#2F2E27] bg-[#0E0E0C] px-3 py-2 text-xs text-[#E1E0CC] placeholder:text-[#E1E0CC]/35 outline-none focus:border-[#E1E0CC]/60"
              />
              {voice.supported && (
                <button
                  type="button"
                  onClick={voice.toggle}
                  title={voice.listening ? "Stop voice dictation" : "Dictate symptom notes"}
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition-colors",
                    voice.listening
                      ? "border-[#D96B52] bg-[#D96B52]/20 text-[#F3B7A8]"
                      : "border-[#2F2E27] bg-[#0E0E0C] text-[#E1E0CC]/80 hover:border-[#E1E0CC]/60"
                  )}
                >
                  {voice.listening ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                  {voice.listening ? "Stop" : "Speak"}
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

/* ---------------- Multimodal Fusion Check Badge/Card ---------------- */
export function MultimodalCheckCard({ assessment }: { assessment?: MultimodalAssessment }) {
  if (!assessment) return null;

  const isMismatch = assessment.agreement_status === "mismatch";
  const isUncertain = assessment.agreement_status === "uncertain";
  const isAgree = assessment.agreement_status === "consistent";

  const riskColor =
    assessment.risk_level === "high"
      ? "#D96B52"
      : assessment.risk_level === "low"
      ? "#84AD82"
      : "#D9A441";

  const agreeColor = isMismatch
    ? "#D96B52"
    : isUncertain
    ? "#D9A441"
    : isAgree
    ? "#84AD82"
    : "#9A9988";

  return (
    <div className="mt-3 rounded-xl border border-[#262620] bg-[#0B0B09] px-4 py-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]/75">
          {isMismatch || isUncertain ? (
            <AlertTriangle className="h-3.5 w-3.5" style={{ color: agreeColor }} />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5" style={{ color: agreeColor }} />
          )}
          Multimodal Context Check
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className="rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.05em]"
            style={{ color: agreeColor, backgroundColor: `${agreeColor}22` }}
          >
            {assessment.agreement_label}
          </span>
          <span
            className="rounded-full px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-[0.05em]"
            style={{ color: riskColor, backgroundColor: `${riskColor}22` }}
          >
            {assessment.risk_label}
          </span>
        </div>
      </div>
      <ul className="mt-2 space-y-1 text-xs leading-relaxed text-[#E1E0CC]/70">
        {assessment.notes.map((note, idx) => (
          <li key={idx}>- {note}</li>
        ))}
      </ul>
    </div>
  );
}

/* ---------------- Grounded Multimodal Q&A Assistant ---------------- */
interface MultimodalAssistantCardProps {
  status: MultimodalStatus | null;
  cropKey: string;
  selectedFile: File | null;
  result: PredictionResult | null;
  fieldContext: MultimodalContextInput;
}

export function MultimodalAssistantCard({
  status,
  cropKey,
  selectedFile,
  result,
  fieldContext,
}: MultimodalAssistantCardProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const voice = useVoiceDictation((text) => {
    setDraft((prev) => (prev ? `${prev} ${text}` : text));
  });

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  const sendQuestion = async (rawQuestion: string) => {
    const q = rawQuestion.trim();
    if (!q || sending) return;
    setChatError(null);
    const now = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, role: "user", content: q, timestamp: now },
    ]);
    setDraft("");
    setSending(true);

    try {
      const fd = new FormData();
      fd.append("message", q);
      fd.append("crop", cropKey || result?.crop || "");
      if (result) {
        fd.append("prediction_json", JSON.stringify(result));
      }
      const assessmentPayload: MultimodalAssessment =
        result?.multimodal ?? {
          has_context: Boolean(
            fieldContext.plant_part ||
              fieldContext.weather ||
              fieldContext.growth_stage ||
              fieldContext.symptoms.length ||
              fieldContext.symptom_text.trim()
          ),
          agreement_status: "not_provided",
          agreement_label: "Pending Scan",
          risk_level: "unknown",
          risk_label: "Pending Scan",
          notes: [],
          inputs: fieldContext,
        };
      fd.append("field_context_json", JSON.stringify(assessmentPayload));
      if (selectedFile && status?.vision_enabled) {
        fd.append("file", selectedFile);
      }

      const resp = await fetch("/api/chat", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Assistant request failed.");

      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: data.answer,
          engineLabel: data.engine_label,
          sources: data.sources || [],
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        },
      ]);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Could not reach assistant.");
    } finally {
      setSending(false);
    }
  };

  return (
    <section className="rounded-2xl border border-[#262620] bg-[#141411] p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#262620] pb-3">
        <div className="inline-flex items-center gap-2">
          <MessageSquare className="h-4 w-4 text-[#84AD82]" />
          <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-[#E1E0CC]">
            Multimodal Grounded Assistant
          </h3>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 rounded-full border border-[#35342C] bg-[#0E0E0C] px-2.5 py-0.5 text-[10px] font-medium text-[#84AD82]">
            <Sparkles className="h-3 w-3" />
            {status?.engine_label || "Offline Grounded KB"}
          </span>
          <span className="text-[10px] text-[#E1E0CC]/45">
            Grounded strictly in ICAR / SAU verified data
          </span>
        </div>
      </div>

      {/* Quick Prompts */}
      <div className="mb-3 flex flex-wrap gap-1.5">
        {QUICK_PROMPTS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            disabled={sending}
            onClick={() => void sendQuestion(prompt)}
            className="rounded-full border border-[#2F2E27] bg-[#0E0E0C] px-3 py-1 text-[11px] text-[#E1E0CC]/75 transition-colors hover:border-[#E1E0CC]/60 hover:text-[#E1E0CC] disabled:opacity-40"
          >
            {prompt}
          </button>
        ))}
      </div>

      {/* Message Thread */}
      <div className="max-h-72 space-y-2.5 overflow-y-auto rounded-xl border border-[#262620] bg-[#0B0B09] p-3">
        {messages.length === 0 ? (
          <div className="py-6 text-center text-xs text-[#E1E0CC]/45">
            Ask a follow-up question by text or voice about the active scan, weather risk, organic
            bio-control, or verified ICAR sources.
          </div>
        ) : (
          messages.map((m) => (
            <div
              key={m.id}
              className={cn(
                "rounded-xl px-3.5 py-2.5 text-xs leading-relaxed",
                m.role === "user"
                  ? "ml-auto max-w-[85%] bg-[#E1E0CC] text-black"
                  : "mr-auto max-w-[92%] border border-[#262620] bg-[#141411] text-[#E1E0CC]/85"
              )}
            >
              <div className="mb-1 flex items-center justify-between gap-3 text-[10px] opacity-65">
                <span className="font-semibold uppercase tracking-[0.06em]">
                  {m.role === "user" ? "You" : m.engineLabel || "LEAF_IQ"}
                </span>
                <span className="tabular-nums">{m.timestamp}</span>
              </div>
              <div className="whitespace-pre-line">{m.content}</div>
              {m.role === "assistant" && m.sources && m.sources.length > 0 && (
                <div className="mt-2 border-t border-[#262620] pt-1.5 text-[10px] text-[#E1E0CC]/50">
                  Sources: {m.sources.join(" | ")}
                </div>
              )}
            </div>
          ))
        )}
        {sending && (
          <div className="mr-auto max-w-[60%] rounded-xl border border-[#262620] bg-[#141411] px-3.5 py-2 text-xs text-[#E1E0CC]/55">
            Retrieving verified guidance...
          </div>
        )}
        <div ref={endRef} />
      </div>

      {chatError && (
        <div className="mt-2 rounded-lg border border-[#D96B52]/40 bg-[#D96B52]/10 px-3 py-1.5 text-[11px] text-[#F3B7A8]">
          {chatError}
        </div>
      )}

      {/* Input Row */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void sendQuestion(draft);
        }}
        className="mt-3 flex flex-wrap gap-2"
      >
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Ask about prevention, organic options, weather risk, or runner-up classes..."
          className="min-w-[220px] flex-1 rounded-full border border-[#2F2E27] bg-[#0E0E0C] px-4 py-2 text-xs text-[#E1E0CC] placeholder:text-[#E1E0CC]/35 outline-none focus:border-[#E1E0CC]/60"
        />
        {voice.supported && (
          <button
            type="button"
            onClick={voice.toggle}
            title={voice.listening ? "Stop voice input" : "Ask by voice"}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full border px-3.5 py-2 text-xs font-medium transition-colors",
              voice.listening
                ? "border-[#D96B52] bg-[#D96B52]/20 text-[#F3B7A8]"
                : "border-[#2F2E27] bg-[#0E0E0C] text-[#E1E0CC]/80 hover:border-[#E1E0CC]/60"
            )}
          >
            {voice.listening ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
            {voice.listening ? "Listening" : "Voice"}
          </button>
        )}
        <button
          type="submit"
          disabled={!draft.trim() || sending}
          className="inline-flex items-center gap-1.5 rounded-full bg-[#E1E0CC] px-4 py-2 text-xs font-semibold text-black transition-colors hover:bg-[#ecebd9] disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
          Ask
        </button>
      </form>
    </section>
  );
}
